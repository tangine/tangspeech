# tangospeech

Local Korean speech transcription for TANGO and Go. The embedded Python worker reads recordings from disk, returns UTF-8 utterances with millisecond offsets, and keeps the model loaded across calls. Audio and transcripts are not sent to an external API.

## Prepare the workstation

Use Go 1.27.5+, 64-bit Python 3.12 and a dedicated virtual environment. From the repository root in Windows PowerShell:

```powershell
py -3.12 -m venv "$HOME\tangospeech-env"
$env:TANGOSPEECH_PYTHON = "$HOME\tangospeech-env\Scripts\python.exe"
& $env:TANGOSPEECH_PYTHON -m pip install -r requirements.txt
$env:TANGOSPEECH_MODEL = "D:\Models\speech"
```

On Linux use the environment's `bin/python` and export the same two variables. Without an explicit interpreter the worker starts `python` on Windows or `python3` elsewhere. Keep the interpreter, its environment and the model directory under trusted local control.

Download the [CTranslate2 conversion of Whisper large-v3](https://huggingface.co/Systran/faster-whisper-large-v3/tree/main) separately. Copy the actual files, including the weights, into the directory below. A Transformers checkpoint containing only safetensors cannot be loaded directly. The worker does not fetch missing files.

```text
D:\Models\speech\
  whisper-large-v3\
    config.json
    model.bin
    preprocessor_config.json
    tokenizer.json
    vocabulary.json
  seg.onnx       (optional)
  titan.onnx     (optional)
```

For two-speaker calls, install both optional files. Use `model.onnx` from the [sherpa-onnx pyannote segmentation archive](https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2) as `seg.onnx`, and a [sherpa-onnx compatible TitaNet-S speaker embedding model](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models) as `titan.onnx`. Both files need sherpa-onnx metadata. Check model terms before use or redistribution.

To reduce CPU address-space usage, the worker defaults to `CT2_USE_MKL=0`. On memory-limited CPUs, use a [pre-quantized INT8 conversion](https://huggingface.co/ellisd/faster-whisper-large-v3-int8/tree/main) in the same directory layout. Converting full weights at startup can exceed a process memory limit even when the final model fits. Review the provenance of third-party weights before installing.

## Go

From this checkout, run `cd go`, then `go test ./...`. For an application importing the package, reuse one worker per queue:

```go
import speech "github.com/toulminhq/tangospeech/go"

func transcribe(path string) ([]speech.Segment, string, error) {
    w := speech.NewTranscriber()
    defer w.Close()
    return w.Transcribe(path)
}
```

Move construction and cleanup outside the loop when transcribing multiple recordings. Each call returns segments, the engine identifier, and an error. The TANGO registry `speech.Funcs` exposes `Transcribe` with input `path` and outputs `segments` and `model`. The standalone action starts a new worker per invocation.

## Operational limits

- M4A, MP3 and WAV are decoded with PyAV. The worker buffers one recording at a time. The timeout is two hours per request. Loss of a worker causes an error; the next request starts a fresh worker.
- The worker selects FP16 on CUDA and INT8 on CPU. CUDA requires compatible CTranslate2, cuBLAS and cuDNN installations. To force CPU, set `CUDA_VISIBLE_DEVICES=-1` before launch.
- The language is Korean. Whisper voice activity detection can skip quiet speech. Silence can produce an empty result.
- With diarization, the longest overlapping speaker turn determines the segment label. `speaker_A` and `speaker_B` are local to the recording. Without a match, the speaker is `unknown`. Names, commitments, numbers and overlapping speech need review against the original audio.

## Contributors

[Park Jun Woo](https://github.com/park-jun-woo) leads design and development. [OpenAI Codex](https://github.com/codex) contributed to implementation and documentation.

## License

[MIT](LICENSE) · [Dependency notices](NOTICE)
