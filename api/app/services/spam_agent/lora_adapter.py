"""LoRA 어댑터 파인튜닝 모듈.

PEFT/LoRA를 사용한 파라미터 효율적 파인튜닝을 수행합니다.
"""

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoProcessor,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    TrainingArguments,
)

# trust_remote_code를 전역으로 설정 (SFTTrainer 내부 호출에서도 사용되도록)
os.environ["TRUST_REMOTE_CODE"] = "true"

try:
    from trl import SFTTrainer
except ImportError:
    print("[ERROR] trl 라이브러리가 설치되지 않았습니다.")
    print("  설치 방법: pip install trl")
    sys.exit(1)

from .load_model import load_exaone_model_4bit


def load_sft_dataset(jsonl_path: Path) -> List[Dict[str, Any]]:
    """SFT 데이터셋을 로드합니다.

    Args:
        jsonl_path: JSONL 파일 경로

    Returns:
        데이터 리스트 (각 항목은 {"text": "..."} 형식)
    """
    data = []
    print(f"[INFO] 데이터셋 로딩: {jsonl_path}")

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)

                # 원본 데이터에서 text 필드 추출
                if "text" in item:
                    # 이미 포맷된 텍스트가 있는 경우
                    data.append({"text": item["text"]})
                elif "original" in item:
                    # original에서 재구성
                    original = item["original"]
                    instruction = original.get("instruction", "")
                    input_data = original.get("input", {})
                    output_data = original.get("output", {})

                    # 입력 텍스트 구성
                    input_text = f"제목: {input_data.get('subject', '')}\n"
                    if input_data.get("attachments"):
                        attachments_str = ", ".join(input_data["attachments"])
                        input_text += f"첨부파일: {attachments_str}\n"
                    input_text += f"수신시간: {input_data.get('received_at', '')}"

                    # 출력 텍스트 구성 (JSON 형식)
                    output_text = json.dumps(output_data, ensure_ascii=False)

                    # EXAONE Instruct 형식으로 프롬프트 구성
                    prompt = (
                        f"<|im_start|>system\n{instruction}<|im_end|>\n"
                        f"<|im_start|>user\n{input_text}<|im_end|>\n"
                        f"<|im_start|>assistant\n{output_text}<|im_end|>"
                    )
                    data.append({"text": prompt})
                else:
                    # 직접 instruction, input, output이 있는 경우
                    instruction = item.get("instruction", "")
                    input_data = item.get("input", {})
                    output_data = item.get("output", {})

                    if instruction and input_data and output_data:
                        input_text = f"제목: {input_data.get('subject', '')}\n"
                        if input_data.get("attachments"):
                            attachments_str = ", ".join(input_data["attachments"])
                            input_text += f"첨부파일: {attachments_str}\n"
                        input_text += f"수신시간: {input_data.get('received_at', '')}"

                        output_text = json.dumps(output_data, ensure_ascii=False)

                        prompt = (
                            f"<|im_start|>system\n{instruction}<|im_end|>\n"
                            f"<|im_start|>user\n{input_text}<|im_end|>\n"
                            f"<|im_start|>assistant\n{output_text}<|im_end|>"
                        )
                        data.append({"text": prompt})

            except json.JSONDecodeError as e:
                if line_num <= 5:  # 처음 5개만 경고 출력
                    print(f"[WARNING] 라인 {line_num} JSON 파싱 오류: {e}")
                continue

    print(f"[OK] {len(data):,}개 샘플 로드 완료")
    return data


def setup_lora_config(
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: Optional[List[str]] = None,
    bias: str = "none",
) -> LoraConfig:
    """LoRA 설정을 생성합니다.

    Args:
        r: LoRA rank
        lora_alpha: LoRA alpha
        lora_dropout: LoRA dropout
        target_modules: 타겟 모듈 리스트 (None이면 자동 설정)
        bias: bias 설정

    Returns:
        LoRA 설정 객체
    """
    if target_modules is None:
        # EXAONE 모델의 기본 타겟 모듈
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]

    lora_config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=lora_dropout,
        bias=bias,
        task_type=TaskType.CAUSAL_LM,
    )

    return lora_config


def train_lora_adapter(
    model_path: Path,
    train_dataset_path: Path,
    val_dataset_path: Optional[Path] = None,
    output_dir: Path = Path("outputs/lora_adapter"),
    *,
    # LoRA 하이퍼파라미터
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: Optional[List[str]] = None,
    # 학습 하이퍼파라미터
    learning_rate: float = 2e-4,
    batch_size: int = 4,
    gradient_accumulation_steps: int = 4,
    num_epochs: int = 3,
    warmup_steps: int = 100,
    max_seq_length: int = 2048,
    # 기타 설정
    save_steps: int = 500,
    eval_steps: int = 500,
    logging_steps: int = 50,
    save_total_limit: int = 3,
    load_best_model_at_end: bool = True,
) -> None:
    """LoRA 어댑터를 학습합니다.

    Args:
        model_path: 모델 경로
        train_dataset_path: 학습 데이터셋 경로
        val_dataset_path: 검증 데이터셋 경로 (선택사항)
        output_dir: 출력 디렉토리
        lora_r: LoRA rank
        lora_alpha: LoRA alpha
        lora_dropout: LoRA dropout
        target_modules: 타겟 모듈 리스트
        learning_rate: 학습률
        batch_size: 배치 크기
        gradient_accumulation_steps: 그래디언트 누적 스텝
        num_epochs: 에폭 수
        warmup_steps: 워밍업 스텝
        max_seq_length: 최대 시퀀스 길이
        save_steps: 저장 스텝 간격
        eval_steps: 평가 스텝 간격
        logging_steps: 로깅 스텝 간격
        save_total_limit: 저장할 체크포인트 수 제한
        load_best_model_at_end: 학습 종료 시 최적 모델 로드 여부
    """
    print("=" * 60)
    print("LoRA 어댑터 파인튜닝 시작")
    print("=" * 60)

    # 1. 모델 및 토크나이저 로드
    print("\n[1/5] 모델 및 토크나이저 로딩 중...")
    # trust_remote_code를 환경 변수로 설정 (SFTTrainer 내부 호출에서도 사용되도록)
    import os
    os.environ["TRUST_REMOTE_CODE"] = "true"

    model, tokenizer = load_exaone_model_4bit(
        model_path=model_path,
        device="cuda",
        trust_remote_code=True,
    )

    # 모델 config에 trust_remote_code 명시적으로 설정
    # SFTTrainer가 내부적으로 AutoProcessor를 호출할 때 필요
    if hasattr(model, "config"):
        model.config.trust_remote_code = True
        # 모델 이름도 설정 (SFTTrainer가 내부적으로 사용)
        if not hasattr(model.config, "_name_or_path"):
            model.config._name_or_path = str(model_path)

    # 2. LoRA 설정
    print("\n[2/5] LoRA 설정 중...")
    lora_config = setup_lora_config(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
    )
    print(f"[OK] LoRA 설정 완료:")
    print(f"  - r (rank): {lora_r}")
    print(f"  - alpha: {lora_alpha}")
    print(f"  - dropout: {lora_dropout}")
    print(f"  - target_modules: {lora_config.target_modules}")

    # 모델을 양자화 모델에 맞게 준비
    print("\n[INFO] 모델을 양자화 학습에 맞게 준비 중...")
    model = prepare_model_for_kbit_training(model)

    # LoRA 적용
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 3. 데이터셋 로드 및 토크나이징
    print("\n[3/5] 데이터셋 로딩 및 토크나이징 중...")
    train_data = load_sft_dataset(train_dataset_path)
    print(f"[OK] 학습 데이터: {len(train_data):,}개 샘플")

    # 데이터셋 토크나이징 함수
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=max_seq_length,
            padding=False,
        )

    train_dataset = Dataset.from_list(train_data)
    train_dataset = train_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=train_dataset.column_names,
    )
    print(f"[OK] 학습 데이터셋 토크나이징 완료")

    eval_dataset = None
    if val_dataset_path and val_dataset_path.exists():
        val_data = load_sft_dataset(val_dataset_path)
        print(f"[OK] 검증 데이터: {len(val_data):,}개 샘플")
        eval_dataset = Dataset.from_list(val_data)
        eval_dataset = eval_dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=eval_dataset.column_names,
        )
        print(f"[OK] 검증 데이터셋 토크나이징 완료")

    # 4. 학습 인자 설정
    print("\n[4/5] 학습 인자 설정 중...")
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        overwrite_output_dir=True,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size if eval_dataset else None,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
        logging_steps=logging_steps,
        save_steps=save_steps,
        eval_steps=eval_steps if eval_dataset else None,
        eval_strategy="steps" if eval_dataset else "no",
        save_strategy="steps",
        load_best_model_at_end=load_best_model_at_end if eval_dataset else False,
        metric_for_best_model="eval_loss" if eval_dataset else None,
        greater_is_better=False,
        fp16=False,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        dataloader_pin_memory=True,
        report_to="none",
        save_total_limit=save_total_limit,
        remove_unused_columns=False,
    )

    print(f"[OK] 학습 인자 설정 완료:")
    print(f"  - 학습률: {learning_rate}")
    print(f"  - 배치 크기: {batch_size}")
    print(f"  - 그래디언트 누적: {gradient_accumulation_steps}")
    print(f"  - 에폭: {num_epochs}")
    print(f"  - 최대 시퀀스 길이: {max_seq_length}")

    # 5. 데이터 콜레이터 설정
    print("\n[5/6] 데이터 콜레이터 설정 중...")
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # Causal LM이므로 MLM 사용 안 함
    )
    print("[OK] 데이터 콜레이터 설정 완료")

    # 6. SFTTrainer 설정 및 학습 실행
    print("\n[6/6] SFTTrainer 설정 중...")
    # 최신 trl 버전에서는 데이터셋이 이미 토크나이징되어 있어야 합니다
    # max_seq_length, packing 등의 파라미터가 제거되었을 수 있습니다
    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "data_collator": data_collator,
    }

    # eval_dataset이 있으면 추가
    if eval_dataset:
        trainer_kwargs["eval_dataset"] = eval_dataset

    # trust_remote_code를 모델 config에 명시적으로 설정
    # SFTTrainer가 내부적으로 AutoProcessor를 호출할 때 필요
    if hasattr(model, "config"):
        model.config.trust_remote_code = True
        # 모델 경로를 config에 저장 (SFTTrainer 내부에서 사용)
        if not hasattr(model.config, "_name_or_path") or not model.config._name_or_path:
            model.config._name_or_path = str(model_path)

    # SFTTrainer가 내부적으로 AutoProcessor를 호출할 때 trust_remote_code를 전달하도록 패치
    # trl의 SFTTrainer는 내부적으로 get_config_model_id를 사용하여 모델 경로를 가져옴
    original_processor_from_pretrained = AutoProcessor.from_pretrained
    original_config_from_pretrained = AutoConfig.from_pretrained

    def patched_processor_from_pretrained(*args, **kwargs):
        kwargs["trust_remote_code"] = True
        return original_processor_from_pretrained(*args, **kwargs)

    def patched_config_from_pretrained(*args, **kwargs):
        kwargs["trust_remote_code"] = True
        return original_config_from_pretrained(*args, **kwargs)

    # 패치 적용
    AutoProcessor.from_pretrained = patched_processor_from_pretrained
    AutoConfig.from_pretrained = patched_config_from_pretrained

    try:
        # 최신 trl 버전 호환성을 위해 점진적으로 파라미터 추가
        try:
            # 기본 파라미터로 시도
            trainer = SFTTrainer(**trainer_kwargs)
        except (TypeError, ValueError) as e:
            error_msg = str(e).lower()
            # trust_remote_code 관련 오류인 경우
            if "trust_remote_code" in error_msg:
                print(f"[WARNING] trust_remote_code 오류 발생, 재시도 중...")
                # 환경 변수 재설정
                os.environ["TRUST_REMOTE_CODE"] = "true"
                # 모델 config 재설정
                if hasattr(model, "config"):
                    model.config.trust_remote_code = True
                    model.config._name_or_path = str(model_path)
                # tokenizer도 추가 시도
                trainer_kwargs["tokenizer"] = tokenizer
                trainer = SFTTrainer(**trainer_kwargs)
            # tokenizer가 필요한 경우
            elif "tokenizer" in error_msg:
                trainer_kwargs["tokenizer"] = tokenizer
                try:
                    trainer = SFTTrainer(**trainer_kwargs)
                except (TypeError, ValueError):
                    # max_seq_length가 필요한 경우 (구버전)
                    trainer_kwargs["max_seq_length"] = max_seq_length
                    trainer = SFTTrainer(**trainer_kwargs)
            else:
                raise
    finally:
        # 패치 복원
        AutoProcessor.from_pretrained = original_processor_from_pretrained
        AutoConfig.from_pretrained = original_config_from_pretrained

    print("[OK] SFTTrainer 설정 완료")

    # 학습 실행
    print("\n" + "=" * 60)
    print("학습 시작")
    print("=" * 60)
    print(f"[INFO] 총 학습 스텝: {len(train_dataset) // (batch_size * gradient_accumulation_steps) * num_epochs:,}")
    print(f"[INFO] 예상 학습 시간: 약 {num_epochs * 10}분 (하드웨어에 따라 다름)")
    print("=" * 60 + "\n")

    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\n[WARNING] 사용자에 의해 학습이 중단되었습니다.")
        print("[INFO] 현재까지의 체크포인트를 저장합니다...")
    except Exception as e:
        print(f"\n[ERROR] 학습 중 오류 발생: {e}")
        raise

    # 최종 모델 저장
    print("\n" + "=" * 60)
    print("LoRA 어댑터 저장")
    print("=" * 60)
    final_output_dir = output_dir / "final"
    final_output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] 저장 위치: {final_output_dir}")
    trainer.save_model(str(final_output_dir))
    tokenizer.save_pretrained(str(final_output_dir))

    # LoRA 어댑터만 별도로 저장 (선택사항)
    adapter_output_dir = output_dir / "adapter"
    adapter_output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_output_dir))
    print(f"[INFO] 어댑터만 저장: {adapter_output_dir}")

    print(f"\n[OK] 학습 완료!")
    print(f"[OK] LoRA 어댑터 저장 위치:")
    print(f"  - 전체 모델: {final_output_dir}")
    print(f"  - 어댑터만: {adapter_output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="LoRA 어댑터 파인튜닝")
    parser.add_argument(
        "--model_path",
        type=str,
        default="model_weights",
        help="모델 경로",
    )
    parser.add_argument(
        "--train_dataset",
        type=str,
        required=True,
        help="학습 데이터셋 경로 (JSONL)",
    )
    parser.add_argument(
        "--val_dataset",
        type=str,
        default=None,
        help="검증 데이터셋 경로 (JSONL, 선택사항)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/lora_adapter",
        help="출력 디렉토리",
    )
    parser.add_argument(
        "--lora_r",
        type=int,
        default=16,
        help="LoRA rank",
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=32,
        help="LoRA alpha",
    )
    parser.add_argument(
        "--lora_dropout",
        type=float,
        default=0.05,
        help="LoRA dropout",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=2e-4,
        help="학습률",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="배치 크기",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=4,
        help="그래디언트 누적 스텝",
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=3,
        help="에폭 수",
    )
    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=2048,
        help="최대 시퀀스 길이",
    )

    args = parser.parse_args()

    # 경로 설정
    script_dir = Path(__file__).parent.parent.parent.parent
    model_path = Path(args.model_path)
    if not model_path.is_absolute():
        model_path = (script_dir / model_path).resolve()

    train_dataset_path = Path(args.train_dataset)
    if not train_dataset_path.is_absolute():
        train_dataset_path = (script_dir / train_dataset_path).resolve()

    val_dataset_path = None
    if args.val_dataset:
        val_dataset_path = Path(args.val_dataset)
        if not val_dataset_path.is_absolute():
            val_dataset_path = (script_dir / val_dataset_path).resolve()

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = (script_dir / output_dir).resolve()

    # 파일 존재 확인
    if not model_path.exists():
        print(f"[ERROR] 모델 경로를 찾을 수 없습니다: {model_path}")
        sys.exit(1)

    if not train_dataset_path.exists():
        print(f"[ERROR] 학습 데이터셋을 찾을 수 없습니다: {train_dataset_path}")
        sys.exit(1)

    # 학습 실행
    try:
        train_lora_adapter(
            model_path=model_path,
            train_dataset_path=train_dataset_path,
            val_dataset_path=val_dataset_path,
            output_dir=output_dir,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            learning_rate=args.learning_rate,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            num_epochs=args.num_epochs,
            max_seq_length=args.max_seq_length,
        )
    except Exception as e:
        print(f"\n[ERROR] 학습 중 오류 발생: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

