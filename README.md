# 🛠️ GPT-2 LoRA Fine-tuning 트러블슈팅 가이드

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-PEFT-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

> **Windows 환경**에서 GPT-2 기반 LoRA 모델을 학습·추론할 때 발생하는 **bitsandbytes / CUDA / 모델 로딩 오류**를 해결하는 과정을 정리한 기술 문서입니다.

---

## 📋 문서 개요

| 항목 | 내용 |
|------|------|
| **작성 배경** | PIMS 팀 프로젝트 진행 중 발생한 오류 해결 과정 기록 |
| **환경** | Windows 10/11 · Python 3.x · PyTorch (CUDA) · PEFT · Bitsandbytes |
| **대상 모델** | GPT-2 기반 LoRA (PEFT) 모델 |
| **핵심 키워드** | LoRA, PEFT, Bitsandbytes, CUDA, Safetensors |

---

## 🎯 해결한 문제들

### 문제 요약

| # | 오류 유형 | 원인 | 해결 상태 |
|---|----------|------|----------|
| 1 | Bitsandbytes & CUDA 오류 | Windows 호환성 문제 | ✅ 해결 |
| 2 | LoRA 가중치 로딩 오류 | .safetensors ↔ .bin 포맷 불일치 | ✅ 해결 |
| 3 | 모델 출력 이상 (한국어 → 반복문자) | LoRA 미적용 상태 | ✅ 해결 |

---

## 🚨 오류 1: Bitsandbytes & CUDA 오류

### 발생 오류 메시지

```
argument of type 'WindowsPath' is not iterable
CUDA SETUP: WARNING! libcuda.so not found!
```

### 원인 분석

```mermaid
graph LR
    A[bitsandbytes] --> B[Linux 최적화]
    B --> C[Windows에서 경로 처리 충돌]
    D[pip 기본 설치] --> E[Linux용 .so 파일 탐색]
    E --> F[Windows에서 오류 발생]
    G[PyTorch CPU 버전] --> H[CUDA 연동 불가]
```

- **bitsandbytes**는 원래 Linux 최적화 → Windows에서 경로 처리 충돌
- pip 기본 설치는 Linux용 `.so` 파일을 찾으면서 오류 발생
- **PyTorch가 CPU 버전**인 경우 CUDA 연동 불가 → bnb 오류

### ✅ 해결 방법

#### Step 1: 기존 충돌 패키지 제거

```bash
pip uninstall torch torchvision torchaudio bitsandbytes -y
```

#### Step 2: CUDA 지원 PyTorch 설치 (cu121)

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

#### Step 3: Windows 지원 Bitsandbytes 설치

```bash
pip install bitsandbytes>=0.48.2
```

> 💡 필요한 경우 Windows용 커스텀 wheel 사용 가능

---

## 🚨 오류 2: LoRA 가중치 로딩 오류

### 발생 오류 메시지

```
Can't find weights for ...\lora_finetuned
Please check that the file adapter_model.bin is present.
```

### 원인 분석

| 원인 | 설명 |
|------|------|
| 포맷 불일치 | 모델이 `.safetensors`로 저장됨 → 코드는 `.bin`을 찾음 |
| 라이브러리 미설치 | `safetensors` 라이브러리가 없음 |
| 결과 | LoRA 가중치 로딩 실패 |

### ✅ 해결 방법

#### 방법 1: safetensors 직접 사용 (권장)

```bash
# 라이브러리 설치
pip install safetensors
```

```python
# 코드 수정
from peft import PeftModel

model = PeftModel.from_pretrained(
    base_model,
    "./lora_finetuned",
    use_safetensors=True  # 이 옵션 추가
)
```

#### 방법 2: .safetensors → .bin 변환

```python
from safetensors.torch import load_file
import torch

# safetensors 파일 로드
state_dict = load_file("adapter_model.safetensors")

# bin 파일로 저장
torch.save(state_dict, "adapter_model.bin")
```

---

## 🚨 오류 3: 모델 출력 이상 (한국어 → 반복문자)

### 증상

- 한국어 입력 시 `"에에에..."`, `"다다다..."` 등 반복 문자 출력
- 의미 없는 토큰 생성

### 원인 분석

```
GPT-2 기본 베이스 (영문) 모델
       ↓
   LoRA 미적용 상태
       ↓
  한국어 억지 생성 시도
       ↓
    반복 문자 출력
```

- LoRA 가중치가 정상적으로 로드되지 않음
- bitsandbytes / safetensors 오류로 LoRA 미적용 상태
- GPT-2 기본 모델이 한국어를 처리하려다 실패

### ✅ 해결

위 **오류 1, 2를 모두 해결**한 후 LoRA가 정상 적용되면 한국어 출력이 정상화됩니다.

---

## ✅ 최종 체크리스트

```
☑️ PyTorch가 CUDA 버전으로 설치됨
☑️ bitsandbytes가 Windows 호환 버전 (>=0.48.2)
☑️ safetensors 라이브러리 설치됨
☑️ 저장된 모델 파일 형태 (.bin / .safetensors) 일치
☑️ PeftModel 로딩 시 use_safetensors=True 옵션 설정
☑️ CUDA 드라이버 / GPU 정상 인식
```

---

## 📘 유용한 명령어

### CUDA 버전 확인

```bash
nvidia-smi
```

### PyTorch CUDA 확인

```python
import torch

print(f"CUDA Version: {torch.version.cuda}")
print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"GPU Name: {torch.cuda.get_device_name(0)}")
```

### 예상 출력

```
CUDA Version: 12.1
CUDA Available: True
GPU Name: NVIDIA GeForce RTX 3060
```

---

## 🔗 관련 프로젝트

- [PIMS-Multi-Model-LifeONE](https://github.com/jjkkhh123/PIMS-Multi-Model-LifeONE-) - 이 문서가 작성된 팀 프로젝트

---

## 📚 참고 자료

- [Hugging Face PEFT Documentation](https://huggingface.co/docs/peft)
- [LoRA 논문](https://arxiv.org/abs/2106.09685)
- [Bitsandbytes GitHub](https://github.com/TimDettmers/bitsandbytes)
- [Safetensors Documentation](https://huggingface.co/docs/safetensors)

---

## 📄 라이선스

MIT License - 본 문서의 내용은 자유롭게 복사·수정하여 사용할 수 있습니다.

---

## 👤 작성자

**이진수** | [GitHub](https://github.com/jjkkhh123) | [Portfolio](https://jjkkhh123.github.io/profile/)

> 💬 동일한 오류로 어려움을 겪는 분들께 도움이 되기를 바랍니다.
