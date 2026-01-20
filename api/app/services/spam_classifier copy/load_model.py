"""한국어 모델 로드 모듈 (FP16 풀 파인튜닝 지원, LoRA 어댑터 지원)."""

import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer, AutoModelForSequenceClassification

# PEFT (LoRA) 지원
try:
    from peft import PeftModel
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False
    PeftModel = None


def load_korean_model_fp16(
    model_path: Path,
    device: str = "cuda",
    trust_remote_code: bool = False,
    adapter_path: Optional[Path] = None,
) -> tuple[torch.nn.Module, AutoTokenizer]:
    """한국어 모델을 FP16으로 로드합니다 (양자화 없이 풀 파인튜닝용, LoRA 어댑터 지원).

    Args:
        model_path: 기본 모델 경로
        device: 실행 장치 (cuda 또는 cpu)
        trust_remote_code: 원격 코드 신뢰 여부
        adapter_path: LoRA 어댑터 경로 (None이면 기본 모델만 사용)

    Returns:
        (model, tokenizer) 튜플

    Raises:
        RuntimeError: CUDA가 없는 경우 (CPU는 지원하지만 권장하지 않음)
    """
    print("=" * 60)
    print("한국어 모델 로드 (FP16 - 풀 파인튜닝)")
    print("=" * 60)

    # CUDA 사용 가능 여부 확인
    cuda_available = torch.cuda.is_available()
    print(f"\n[INFO] CUDA 사용 가능: {cuda_available}")

    if not cuda_available and device == "cuda":
        raise RuntimeError(
            "CUDA가 필요합니다. CPU 모드는 권장하지 않습니다."
        )

    if cuda_available:
        # GPU 정보 출력
        print(f"[INFO] GPU 디바이스: {torch.cuda.get_device_name(0)}")
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"[INFO] GPU 메모리: {gpu_memory:.2f} GB")

    # 모델 경로 확인
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"모델 경로를 찾을 수 없습니다: {model_path}")

    print(f"\n[INFO] 모델 경로: {model_path}")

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

    # 모델 로드 (FP16, 양자화 없음, Classification head 포함)
    print("\n[INFO] 모델 로딩 중 (FP16, Classification head 포함)...")
    print("  모델이 작아서 빠르게 로드됩니다...")

    try:
        # ELECTRA 모델을 Sequence Classification용으로 로드 시도
        # 없으면 기본 모델에 classification head 추가
        try:
            model = AutoModelForSequenceClassification.from_pretrained(
                str(model_path),
                trust_remote_code=trust_remote_code,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32,
                device_map="auto" if device == "cuda" else None,
                low_cpu_mem_usage=True,
                num_labels=2,  # BLOCK/ALLOW 2개 클래스
            )
            print("[OK] Sequence Classification 모델 로드 완료")
        except Exception:
            # 기본 모델 로드 후 classification head 추가
            print("[INFO] 기본 모델 로드 후 classification head 추가...")
            base_model = AutoModel.from_pretrained(
                str(model_path),
                trust_remote_code=trust_remote_code,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32,
                device_map="auto" if device == "cuda" else None,
                low_cpu_mem_usage=True,
            )

            # Classification head 추가 (FP32로 유지하여 gradient scaling 문제 방지)
            class ElectraForSpamClassification(nn.Module):
                def __init__(self, base_model, num_labels=2):
                    super().__init__()
                    self.electra = base_model
                    # Classification head는 FP32로 유지
                    self.dropout = nn.Dropout(0.1)
                    self.classifier = nn.Linear(base_model.config.hidden_size, num_labels)
                    # Classifier를 FP32로 명시적으로 설정
                    self.classifier = self.classifier.float()

                    # Classification head 초기화 (Xavier uniform)
                    nn.init.xavier_uniform_(self.classifier.weight)
                    nn.init.zeros_(self.classifier.bias)

                def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
                    # labels는 Trainer에서 처리하므로 여기서는 무시
                    outputs = self.electra(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
                    pooled_output = outputs.last_hidden_state[:, 0]  # [CLS] token
                    # Classification head로 가기 전에 FP32로 변환
                    pooled_output = pooled_output.float()
                    pooled_output = self.dropout(pooled_output)
                    logits = self.classifier(pooled_output)

                    # Loss는 Trainer의 compute_loss에서 계산하므로 None 반환
                    from transformers.modeling_outputs import SequenceClassifierOutput
                    return SequenceClassifierOutput(
                        loss=None,  # Trainer에서 계산
                        logits=logits,
                        hidden_states=outputs.hidden_states,
                        attentions=outputs.attentions,
                    )

            model = ElectraForSpamClassification(base_model, num_labels=2)
            if device == "cuda":
                model = model.cuda()
            print("[OK] Classification head 추가 완료 (FP32)")

        # LoRA 어댑터 로드
        if adapter_path and PEFT_AVAILABLE:
            adapter_path_obj = Path(adapter_path)
            if adapter_path_obj.exists():
                try:
                    print(f"\n[INFO] KoELECTRA LoRA 어댑터 로드 중: {adapter_path_obj}")
                    model = PeftModel.from_pretrained(model, str(adapter_path_obj))
                    print("[OK] LoRA 어댑터 로드 완료")
                except Exception as e:
                    print(f"[WARNING] LoRA 어댑터 로드 실패: {e}")
                    print("[INFO] 기본 모델만 사용합니다.")
            else:
                print(f"[WARNING] LoRA 어댑터 경로를 찾을 수 없습니다: {adapter_path_obj}")
        elif adapter_path and not PEFT_AVAILABLE:
            print("[WARNING] PEFT가 설치되지 않아 LoRA 어댑터를 사용할 수 없습니다.")

        if device == "cpu":
            model = model.to("cpu")

        print("[OK] 모델 로드 완료")
    except Exception as e:
        print(f"[ERROR] 모델 로드 실패: {e}")
        raise

    # 모델 정보 출력
    print("\n" + "=" * 60)
    print("모델 로드 정보")
    print("=" * 60)

    # 모델 파라미터 수 추정
    try:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n[INFO] 모델 파라미터:")
        print(f"  - 총 파라미터: {total_params:,}")
        print(f"  - 학습 가능 파라미터: {trainable_params:,}")

        # LoRA 어댑터 사용 여부 확인
        if adapter_path and PEFT_AVAILABLE:
            adapter_path_obj = Path(adapter_path)
            if adapter_path_obj.exists():
                try:
                    if isinstance(model, PeftModel) or hasattr(model, "peft_config"):
                        print(f"  - 모델 타입: LoRA 어댑터 적용됨 ✓")
                    else:
                        print(f"  - 모델 타입: 기본 모델")
                except Exception:
                    print(f"  - 모델 타입: 기본 모델")
        else:
            print(f"  - 모델 타입: 기본 모델 (풀 파인튜닝)")

        print(f"  - 데이터 타입: {next(model.parameters()).dtype}")
    except Exception:
        pass

    # GPU 메모리 사용량 확인
    if torch.cuda.is_available() and device == "cuda":
        allocated = torch.cuda.memory_allocated(0) / 1024**3
        reserved = torch.cuda.memory_reserved(0) / 1024**3
        print(f"\n[INFO] GPU 메모리 사용량:")
        print(f"  - 할당됨: {allocated:.2f} GB")
        print(f"  - 예약됨: {reserved:.2f} GB")
        print(f"  - 사용 가능: {gpu_memory - reserved:.2f} GB")
        print(f"  - 예상 학습 메모리: ~200-300 MB (배치 크기 4 기준)")

    # 모델 디바이스 확인
    if hasattr(model, "hf_device_map"):
        print(f"\n[INFO] 모델 디바이스 맵:")
        for layer, dev in model.hf_device_map.items():
            print(f"  - {layer}: {dev}")
    else:
        try:
            first_param = next(model.parameters())
            print(f"\n[INFO] 모델 디바이스: {first_param.device}")
        except Exception:
            pass

    print("=" * 60)
    print("[OK] 모델 로드 완료! (FP16, 풀 파인튜닝 준비됨)")
    print("=" * 60)

    return model, tokenizer


def test_model_forward(
    model: AutoModel,
    tokenizer: AutoTokenizer,
    prompt: str = "안녕하세요",
) -> torch.Tensor:
    """모델 forward 테스트를 수행합니다.

    Args:
        model: 로드된 모델
        tokenizer: 토크나이저
        prompt: 테스트 프롬프트

    Returns:
        모델 출력 텐서
    """
    print("\n" + "=" * 60)
    print("모델 Forward 테스트")
    print("=" * 60)
    print(f"[INFO] 프롬프트: {prompt}")

    # 토크나이징
    inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True)
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda") for k, v in inputs.items()}

    # Forward pass
    print("[INFO] Forward pass 중...")
    with torch.no_grad():
        outputs = model(**inputs)

    print(f"[OK] Forward pass 완료")
    print(f"[RESULT] 출력 shape: {outputs.last_hidden_state.shape}")
    print("=" * 60)

    return outputs.last_hidden_state


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="한국어 모델 로드 (FP16 풀 파인튜닝)")
    parser.add_argument(
        "--model_path",
        type=str,
        default="model_weights/ko",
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
        model, tokenizer = load_korean_model_fp16(
            model_path=model_path,
            device=args.device,
            trust_remote_code=False,
        )

        # 테스트 수행
        if args.test:
            test_model_forward(
                model=model,
                tokenizer=tokenizer,
                prompt=args.test_prompt,
            )

    except Exception as e:
        print(f"\n[ERROR] 오류 발생: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

