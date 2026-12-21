import json
import os
from pathlib import Path
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


def diarizer(root):
    seg, emb = root / "seg.onnx", root / "titan.onnx"
    if not (seg.exists() or emb.exists()):
        return None
    if not (seg.is_file() and emb.is_file()):
        raise ValueError("speaker separation needs both seg.onnx and titan.onnx")

    import onnxruntime as ort
    from faster_whisper.feature_extractor import FeatureExtractor
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    sessions = [ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
                for path in (seg, emb)]
    return (*sessions, FeatureExtractor.get_mel_filters(16000, 512, 80))


def embedding(audio, model, bank):
    import numpy as np
    x = np.r_[audio[0], audio[1:] - .97 * audio[:-1]]
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, 200), 400)[::160]
    power = abs(np.fft.rfft(frames * np.hanning(400), n=512)) ** 2
    mel = np.log(1e-9 + bank @ power.T)
    mel = (mel - mel.mean(1, keepdims=True)) / (mel.std(1, keepdims=True) + 1e-5)
    vector = model.run(["embs"], dict(audio_signal=mel.astype("f")[None],
                       length=np.array([mel.shape[1]], dtype=np.int64)))[0].flatten()
    return vector / max(np.linalg.norm(vector), 1e-9)


def turns_for(audio, segmenter, encoder, bank):
    # Pyannote's speaker indices are local to each 10-second window. Align
    # them against running voice centroids before voting every 10 ms.
    import numpy as np
    from types import SimpleNamespace
    votes = np.zeros((len(audio) // 160 + 1, 3))
    centers = np.zeros((2, 192))
    for start in range(0, len(audio), 32000):
        clip = audio[start:start + 160000]
        window = np.pad(clip, (0, 160000 - len(clip)))
        labels = segmenter.run(None, {segmenter.get_inputs()[0].name: window[None, None]})[0][0].argmax(1)
        mask = np.repeat(labels, 270)[:len(clip)]
        frames = start // 160 + (np.arange(len(labels)) * 270 + 495) // 160
        overlap = frames[labels >= 4]
        np.add.at(votes[:, 2], overlap[overlap < len(votes)], 1)
        local = []
        for k in (1, 2, 3):
            speech = clip[:len(mask)][mask == k]
            if len(speech) >= 5500:
                local.append((k, embedding(speech, encoder, bank)))
        norms = np.linalg.norm(centers, axis=1)
        unit = centers / np.maximum(norms[:, None], 1e-9)
        if len(local) == 2:
            diff = (local[0][1] - local[1][1]) @ (unit[0] - unit[1])
            order = [0, 1] if diff >= 0 else [1, 0]
        else:
            order = [int(np.argmax(unit @ z)) for _, z in local]
        for (k, vector), speaker in zip(local, order):
            centers[speaker] += vector
            times = frames[labels == k]
            np.add.at(votes[:, speaker], times[times < len(votes)], 1)
    smooth = np.stack([np.convolve(np.pad(col, 5), np.ones(11), "valid") for col in votes.T])
    # Ambiguous frames and simultaneous speech do not pick a speaker by index.
    ids = np.where(smooth.max(0) > .5 * smooth.sum(0), smooth.argmax(0), -1)
    bounds = np.r_[0, np.where(np.diff(ids) != 0)[0] + 1, len(ids)]
    return [SimpleNamespace(start=a/100, end=b/100, speaker=int(ids[a]))
            for a, b in zip(bounds, bounds[1:]) if ids[a] in (0, 1) and b-a >= 7]


def load():
    root = Path(os.environ["TANGOSPEECH_MODEL"]).resolve(strict=True)
    path = root / "whisper-large-v3"
    for name in ("config.json", "model.bin", "preprocessor_config.json", "tokenizer.json", "vocabulary.json"):
        if not (path / name).is_file():
            raise ValueError("missing local CTranslate2 model file: whisper-large-v3/" + name)

    # The inference worker uses CTranslate2 only. Avoid optional PyTorch imports.
    sys.modules["torch"] = None
    # Avoid excessive address-space reservations on memory-limited CPU hosts.
    os.environ.setdefault("CT2_USE_MKL", "0")
    import ctranslate2 as ct
    import faster_whisper as fw
    gpu = ct.get_cuda_device_count() > 0
    device, precision = ("cuda", "float16") if gpu else ("cpu", "int8")
    try:
        model = fw.WhisperModel(str(path), device=device, compute_type=precision,
                                local_files_only=True, cpu_threads=4)
    except MemoryError as exc:
        raise MemoryError("insufficient memory to load Whisper; use a pre-quantized INT8 model on CPU") from exc
    name = f"whisper-large-v3/faster-whisper-{fw.__version__}/ct2-{ct.__version__}/{device}-{precision}"
    speakers = diarizer(root)
    return model, speakers, name + ("/two-speakers/word-v1" if speakers else "")


def speaker_for(part, turns):
    # Require a majority of the observed speech and reject nearly tied overlap.
    scores = [0., 0.]
    for turn in turns:
        if turn.start >= part.end:
            break
        overlap = min(turn.end, part.end) - max(turn.start, part.start)
        if overlap > 0 and turn.speaker in (0, 1):
            scores[turn.speaker] += overlap
    best = max(scores)
    if not best or best < .6 * sum(scores) or best < .15 * (part.end - part.start):
        return "unknown"
    return ("speaker_A", "speaker_B")[scores.index(best)]


def split_part(part, turns):
    words = part.words or []
    # Never drop text when the aligner omits words.
    if not turns or "".join(w.word for w in words).strip() != part.text.strip():
        return [dict(start_ms=round(part.start * 1000), end_ms=round(part.end * 1000),
                     text=part.text.strip(), speaker="unknown")]
    groups = []
    for word in words:
        label = speaker_for(word, turns)
        if groups and groups[-1]["speaker"] == label:
            groups[-1]["text"] += word.word
            groups[-1]["end_ms"] = round(word.end * 1000)
        else:
            groups.append(dict(start_ms=round(word.start * 1000), end_ms=round(word.end * 1000),
                               text=word.word, speaker=label))
    for item in groups:
        item["text"] = item["text"].strip()
    return [item for item in groups if item["text"]]


def process(path, model, speakers, name):
    from faster_whisper.audio import decode_audio
    # Use a real file object to prevent treating a filename as a network URL.
    with open(path, "rb") as src:
        audio = decode_audio(src, sampling_rate=16000)
    parts, _ = model.transcribe(audio, language="ko", beam_size=5, vad_filter=True,
                                word_timestamps=speakers is not None)
    parts = [part for part in parts if part.text.strip()]
    turns = turns_for(audio, *speakers) if speakers and parts else []
    items = []
    offset = 0
    for part in parts:
        while offset < len(turns) and turns[offset].end <= part.start:
            offset += 1
        end = offset
        while end < len(turns) and turns[end].start < part.end:
            end += 1
        items.extend(split_part(part, turns[offset:end]))
    return dict(segments=items, model=name)


if __name__ == "__main__":
    state = None
    for line in sys.stdin.buffer:
        try:
            state = state or load()
            result = process(json.loads(line), *state)
        except Exception as exc:
            result = dict(error=f"{type(exc).__name__}: {str(exc)[:400]}")
        print(json.dumps(result, allow_nan=False), flush=True)
