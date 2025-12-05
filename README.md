# 🛠️ GPT-2 LoRA 모델 문제 해결 과정

Windows 환경에서 GPT-2 기반 LoRA 모델을 학습·추론할 때 발생하는
**bitsandbytes / CUDA / 모델 로딩 오류**를 해결하는 방법을 정리한
문서입니다.

> **환경:** Windows 10/11 · Python 3.x · PyTorch(CUDA) · PEFT ·
> Bitsandbytes\
> **대상 모델:** GPT-2 기반 LoRA(PEFT) 모델

------------------------------------------------------------------------

## 🚨 1. Bitsandbytes & CUDA 오류

### 🔴 발생 오류 예시

    argument of type 'WindowsPath' is not iterable
    CUDA SETUP: WARNING! libcuda.so not found!

### 🔍 원인 분석

-   **bitsandbytes는 원래 Linux 최적화** → Windows에서 경로 처리 충돌\
-   pip 기본 설치는 Linux용 `.so` 파일 찾으면서 오류\
-   **PyTorch가 CPU 버전**인 경우 CUDA 연동 불가 → bnb 오류 발생

### ✅ 해결 방법

### 1) 기존 충돌 패키지 제거

``` bash
pip uninstall torch torchvision torchaudio bitsandbytes -y
```

### 2) CUDA 지원 PyTorch 설치 (cu121)

``` bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 3) Windows 지원 Bitsandbytes 설치

``` bash
pip install bitsandbytes>=0.48.2
```

※ 필요한 경우 Windows용 커스텀 wheel 사용 가능

------------------------------------------------------------------------

## 🚨 2. LoRA 가중치 로딩 오류

### 🔴 오류 메시지

    Can't find weights for ...\lora_finetuned
    Please check that the file adapter_model.bin is present.

### 🔍 원인 분석

-   모델이 `.safetensors`로 저장됨 → 실행 코드는 `.bin`을 찾고 있음\
-   `safetensors` 라이브러리가 없음\
-   포맷 불일치로 LoRA 불러오기 실패

### ✅ 해결 방법

### ✔ 방법 1: safetensors 사용 (권장)

#### 라이브러리 설치

``` bash
pip install safetensors
```

#### 코드 수정

``` python
from peft import PeftModel

model = PeftModel.from_pretrained(
    base_model,
    "./lora_finetuned",
    use_safetensors=True
)
```

------------------------------------------------------------------------

### ✔ 방법 2: .safetensors → .bin 변환

``` python
from safetensors.torch import load_file
import torch

state_dict = load_file("adapter_model.safetensors")
torch.save(state_dict, "adapter_model.bin")
```

------------------------------------------------------------------------

## 🚨 3. 모델 출력이 이상함 (한국어 → "에에에...", 반복문자)

### 🔍 원인

-   LoRA가 정상적으로 로드되지 않음\
-   GPT-2 기본 베이스(영문) 모델이 한국어를 억지로 생성하면서 발생\
-   bitsandbytes / safetensors 오류로 LoRA 미적용 상태

### ✅ 해결

위 문제들 해결 후 LoRA가 정상 적용되면 한국어 출력이 정상화됩니다.

------------------------------------------------------------------------

## 📌 최종 체크리스트

-   ✔ PyTorch가 CUDA 버전으로 설치됨\
-   ✔ bitsandbytes가 Windows 호환 버전\
-   ✔ `pip install safetensors` 적용됨\
-   ✔ 저장된 모델 파일 형태(.bin / .safetensors) 일치\
-   ✔ PeftModel 로딩 시 `use_safetensors=True` 옵션 설정\
-   ✔ CUDA 드라이버 / GPU 정상 인식 (`nvidia-smi`)

------------------------------------------------------------------------

## 📘 참고 명령어

### CUDA 버전 확인

    nvidia-smi

### PyTorch CUDA 확인

``` python
import torch
print(torch.version.cuda)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
```

------------------------------------------------------------------------

## 🙌 License

본 문서의 내용은 자유롭게 복사·수정하여 사용할 수 있습니다.
