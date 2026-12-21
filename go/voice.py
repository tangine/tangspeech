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

    import sherpa_onnx as s
    config = s.OfflineSpeakerDiarizationConfig(
        segmentation=s.OfflineSpeakerSegmentationModelConfig(
            pyannote=s.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(seg))),
        embedding=s.SpeakerEmbeddingExtractorConfig(model=str(emb)),
        clustering=s.FastClusteringConfig(num_clusters=2),
    )
    if not config.validate():
        raise ValueError("invalid speaker model configuration")
    return s.OfflineSpeakerDiarization(config)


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
    return model, speakers, name + ("/two-speakers" if speakers else "")


def speaker_for(part, turns):
    longest = 0
    speaker = "unknown"
    for turn in turns:
        if turn.start >= part.end:
            break
        overlap = min(turn.end, part.end) - max(turn.start, part.start)
        if overlap > longest:
            longest = overlap
            speaker = "speaker_" + chr(65 + turn.speaker)
    return speaker


def process(path, model, speakers, name):
    from faster_whisper.audio import decode_audio
    # Use a real file object to prevent treating a filename as a network URL.
    with open(path, "rb") as src:
        audio = decode_audio(src, sampling_rate=16000)
    parts, _ = model.transcribe(audio, language="ko", beam_size=5, vad_filter=True)
    parts = [part for part in parts if part.text.strip()]
    turns = speakers.process(audio).sort_by_start_time() if speakers and parts else []
    items = []
    for part in parts:
        items.append(dict(start_ms=round(part.start * 1000), end_ms=round(part.end * 1000),
                          text=part.text.strip(), speaker=speaker_for(part, turns)))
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
