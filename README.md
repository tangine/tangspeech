# tangspeech

[![version](https://img.shields.io/badge/version-v1.0.2-blue)](https://github.com/tangine/tangspeech/releases)

TANGDOWN와 Go에서 한국어 녹음을 로컬로 전사합니다. 내장 Python 워커가 디스크에서 녹음을 읽고 밀리초 단위 시점과 UTF-8 발화를 반환합니다. 호출 사이에도 모델을 메모리에 유지하며 음성과 전사문을 외부 API로 보내지 않습니다.

## 작업 환경 준비

Go 1.27.5 이상, 64비트 Python 3.12와 전용 가상 환경이 필요합니다. Windows PowerShell에서 저장소 루트로 이동해 실행합니다.

```powershell
py -3.12 -m venv "$HOME\tangspeech-env"
$env:TANGSPEECH_PYTHON = "$HOME\tangspeech-env\Scripts\python.exe"
& $env:TANGSPEECH_PYTHON -m pip install -r requirements.txt
$env:TANGSPEECH_MODEL = "D:\Models\speech"
```

Linux에서는 가상 환경의 `bin/python`을 사용하고 같은 환경 변수 두 개를 설정합니다. 인터프리터를 지정하지 않으면 Windows는 `python`, 나머지는 `python3`을 실행합니다. 인터프리터와 실행 환경, 모델 디렉터리는 신뢰할 수 있는 로컬 환경에서 관리하세요.

[Whisper large-v3의 CTranslate2 변환본](https://huggingface.co/Systran/faster-whisper-large-v3/tree/main)을 별도로 받아 가중치를 포함한 실제 파일을 다음 디렉터리에 복사합니다. safetensors만 있는 Transformers 체크포인트는 직접 불러올 수 없습니다. 워커는 누락된 파일을 내려받지 않습니다.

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

두 사람의 통화에서 화자를 구분하려면 두 선택 파일을 함께 설치합니다. [sherpa-onnx pyannote 분할 압축 파일](https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2)의 `model.onnx`를 `seg.onnx`로, [sherpa-onnx 호환 TitaNet-S 화자 임베딩 모델](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models)을 `titan.onnx`로 저장합니다. 16kHz 7개 클래스의 pyannote 모델과 192차원 `embs` 출력의 80빈 TitaNet-S 모델을 씁니다. 워커는 ONNX Runtime으로 두 파일을 읽습니다. 하나만 있으면 오류가 발생합니다. 사용·재배포 전 모델 이용 조건을 확인하세요.

CPU 주소 공간을 줄이기 위해 기본값은 `CT2_USE_MKL=0`입니다. 메모리가 부족한 CPU 환경에서는 같은 디렉터리 구조에 [미리 양자화한 INT8 모델](https://huggingface.co/ellisd/faster-whisper-large-v3-int8/tree/main)을 설치하세요. 최종 모델이 메모리에 들어가더라도 시작 시 전체 가중치를 변환하다가 메모리 한도를 넘을 수 있습니다. 외부 가중치의 출처를 먼저 확인하세요.

## Go

저장소에서 `cd go` 다음에 `go test ./...`을 실행합니다. 앱에서는 대기열마다 워커 하나를 재사용합니다.

```go
import speech "github.com/tangine/tangspeech/go/pkg/speech"

func transcribe(path string) ([]speech.Segment, string, error) {
    w := speech.NewTranscriber()
    defer w.Close()
    return w.Transcribe(path)
}
```

여러 녹음을 전사할 때는 생성과 정리를 반복문 밖에서 처리합니다. 각 호출은 구간, 엔진 식별자, 오류를 반환합니다. TANGDOWN의 `speech.Funcs`에 등록된 `Transcribe`는 `path`를 받아 `segments`와 `model`을 반환합니다. 단독 동작은 호출마다 워커를 새로 시작합니다.

## 운영 시 제약

- PyAV로 M4A, MP3, WAV를 디코딩합니다. 녹음 하나씩 버퍼에 올립니다. 요청당 제한 시간은 2시간입니다. 워커가 종료되면 오류를 반환하고 다음 요청에서 새 워커를 시작합니다.
- CUDA는 FP16, CPU는 INT8을 사용합니다. CUDA를 쓰려면 호환되는 CTranslate2, cuBLAS, cuDNN이 필요합니다. CPU로 고정하려면 실행 전 `CUDA_VISIBLE_DEVICES=-1`을 설정합니다.
- 한국어 전용입니다. Whisper의 음성 활동 감지가 작은 목소리를 건너뛸 수 있습니다. 무음에서는 결과가 비어 있을 수 있습니다.
- 2인 모드는 2초 간격으로 10초 구간을 분석합니다. TitaNet-S로 구간 간 화자를 맞추고 10ms 단위로 발화 영역에 투표합니다. 화자가 바뀌면 단어 시각에 맞춰 Whisper 구간을 나눕니다. 화자 구간은 단어의 15% 이상, 일치한 음성의 60% 이상을 덮어야 합니다. 이는 겹침 비율의 기준이며 모호한 단어는 `unknown`으로 둡니다. `speaker_A`와 `speaker_B`는 해당 녹음에서만 유효합니다. 이름, 약속, 숫자, 겹친 발화는 원음으로 확인하세요.

## 기여자

[박준우](https://github.com/park-jun-woo)가 설계와 개발을 이끌고 [OpenAI Codex](https://github.com/codex)가 구현과 문서 작성에 참여했습니다.

## 라이선스

[MIT](LICENSE) · [의존성 고지](NOTICE)
