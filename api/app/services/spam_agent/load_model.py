"""EXAONE 모델 로드 모듈 (4-bit 양자화 지원)."""

import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def load_exaone_model_4bit(
    model_path: Path,
    device: str = "cuda",
    trust_remote_code: bool = True,
) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """EXAONE 모델을 4-bit 양자화로 로드합니다.

    Args:
        model_path: 모델 경로
        device: 실행 장치 (cuda 또는 cpu)
        trust_remote_code: 원격 코드 신뢰 여부

    Returns:
        (model, tokenizer) 튜플

    Raises:
        RuntimeError: CUDA가 없거나 bitsandbytes가 설치되지 않은 경우
    """
    print("=" * 60)
    print("EXAONE 모델 로드 (4-bit 양자화)")
    print("=" * 60)

    # CUDA 사용 가능 여부 확인
    cuda_available = torch.cuda.is_available()
    print(f"\n[INFO] CUDA 사용 가능: {cuda_available}")

    if not cuda_available:
        raise RuntimeError(
            "4-bit 양자화는 CUDA가 필요합니다. CPU에서는 사용할 수 없습니다."
        )

    if device == "cpu":
        raise RuntimeError(
            "4-bit 양자화는 GPU에서만 작동합니다. device='cuda'로 설정하세요."
        )

    # GPU 정보 출력
    print(f"[INFO] GPU 디바이스: {torch.cuda.get_device_name(0)}")
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"[INFO] GPU 메모리: {gpu_memory:.2f} GB")

    # bitsandbytes 확인
    try:
        import bitsandbytes as bnb
        print(f"[OK] bitsandbytes 버전: {bnb.__version__}")
    except ImportError:
        raise RuntimeError(
            "bitsandbytes가 설치되지 않았습니다. "
            "pip install bitsandbytes로 설치하세요."
        )

    # 모델 경로 확인
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"모델 경로를 찾을 수 없습니다: {model_path}")

    print(f"\n[INFO] 모델 경로: {model_path}")

    # 4-bit 양자화 설정
    print("\n[INFO] 4-bit 양자화 설정 중...")
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",  # NormalFloat4
    )
    print("[OK] 양자화 설정 완료")
    print("  - load_in_4bit: True")
    print("  - compute_dtype: bfloat16")
    print("  - use_double_quant: True")
    print("  - quant_type: nf4")

    # 토크나이저 로드
    print("\n[INFO] 토크나이저 로딩 중...")
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        trust_remote_code=trust_remote_code,
        use_fast=True,
    )

    # Pad token 설정
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
        print("[INFO] Pad token을 EOS token으로 설정")

    print(f"[OK] 토크나이저 로드 완료")
    print(f"  - Vocab size: {tokenizer.vocab_size:,}")
    print(f"  - Model max length: {tokenizer.model_max_length:,}")

    # 모델 로드
    print("\n[INFO] 모델 로딩 중 (4-bit 양자화)...")
    print("  이 작업은 몇 분 정도 소요될 수 있습니다...")

    try:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_path),
            quantization_config=quantization_config,
            trust_remote_code=trust_remote_code,
            device_map="auto",  # 자동으로 GPU에 배치
            low_cpu_mem_usage=True,
        )
        print("[OK] 모델 로드 완료")
    except Exception as e:
        print(f"[ERROR] 모델 로드 실패: {e}")
        raise

    # 모델 정보 출력
    print("\n" + "=" * 60)
    print("모델 로드 정보")
    print("=" * 60)

    # 양자화 상태 확인
    if hasattr(model, "is_loaded_in_4bit") and model.is_loaded_in_4bit:
        print("[OK] 4-bit 양자화 적용됨")
    else:
        print("[WARNING] 4-bit 양자화가 적용되지 않았습니다")

    # 모델 파라미터 수 추정
    try:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n[INFO] 모델 파라미터:")
        print(f"  - 총 파라미터: {total_params:,}")
        print(f"  - 학습 가능 파라미터: {trainable_params:,}")
    except Exception:
        pass

    # GPU 메모리 사용량 확인
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(0) / 1024**3
        reserved = torch.cuda.memory_reserved(0) / 1024**3
        print(f"\n[INFO] GPU 메모리 사용량:")
        print(f"  - 할당됨: {allocated:.2f} GB")
        print(f"  - 예약됨: {reserved:.2f} GB")
        print(f"  - 사용 가능: {gpu_memory - reserved:.2f} GB")

    # 모델 디바이스 확인
    if hasattr(model, "hf_device_map"):
        print(f"\n[INFO] 모델 디바이스 맵:")
        for layer, device in model.hf_device_map.items():
            print(f"  - {layer}: {device}")
    else:
        try:
            first_param = next(model.parameters())
            print(f"\n[INFO] 모델 디바이스: {first_param.device}")
        except Exception:
            pass

    print("=" * 60)
    print("[OK] 모델 로드 완료!")
    print("=" * 60)

    return model, tokenizer


def test_model_generation(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt: str = "안녕하세요",
    max_new_tokens: int = 50,
) -> str:
    """모델 생성 테스트를 수행합니다.

    Args:
        model: 로드된 모델
        tokenizer: 토크나이저
        prompt: 테스트 프롬프트
        max_new_tokens: 최대 생성 토큰 수

    Returns:
        생성된 텍스트
    """
    print("\n" + "=" * 60)
    print("모델 생성 테스트")
    print("=" * 60)
    print(f"[INFO] 프롬프트: {prompt}")

    # 토크나이징
    inputs = tokenizer(prompt, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda") for k, v in inputs.items()}

    # 생성
    print("[INFO] 텍스트 생성 중...")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
        )

    # 디코딩
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    response = generated_text[len(prompt):].strip()

    print(f"[OK] 생성 완료")
    print(f"[RESULT] {response}")
    print("=" * 60)

    return response


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="EXAONE 모델 로드 (4-bit 양자화)")
    parser.add_argument(
        "--model_path",
        type=str,
        default="model_weights",
        help="모델 경로",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="실행 장치",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="모델 생성 테스트 수행",
    )
    parser.add_argument(
        "--test_prompt",
        type=str,
        default="안녕하세요",
        help="테스트 프롬프트",
    )

    args = parser.parse_args()

    # 경로 설정
    script_dir = Path(__file__).parent.parent.parent.parent
    model_path = Path(args.model_path)
    if not model_path.is_absolute():
        model_path = (script_dir / model_path).resolve()

    if not model_path.exists():
        print(f"[ERROR] 모델 경로를 찾을 수 없습니다: {model_path}")
        sys.exit(1)

    try:
        # 모델 로드
        model, tokenizer = load_exaone_model_4bit(
            model_path=model_path,
            device=args.device,
            trust_remote_code=True,
        )

        # 테스트 수행
        if args.test:
            test_model_generation(
                model=model,
                tokenizer=tokenizer,
                prompt=args.test_prompt,
            )

    except Exception as e:
        print(f"\n[ERROR] 오류 발생: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

