"""LoRA 파인튜닝 모듈.

FP16을 사용한 LoRA 어댑터 파인튜닝을 수행합니다.
"""

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from transformers import (
    AutoConfig,
    AutoProcessor,
    AutoTokenizer,
    TrainingArguments,
    DataCollatorWithPadding,
)

# trust_remote_code를 전역으로 설정
os.environ["TRUST_REMOTE_CODE"] = "false"

# 상대 import와 절대 import 모두 지원
try:
    from .load_model import load_korean_model_fp16
except ImportError:
    # 직접 실행 시 상대 import가 실패하면 절대 import 시도
    script_dir = Path(__file__).parent
    sys.path.insert(0, str(script_dir))
    from load_model import load_korean_model_fp16


def load_classification_dataset(jsonl_path: Path) -> List[Dict[str, Any]]:
    """Classification 데이터셋을 로드합니다 (텍스트 + 라벨).

    여러 데이터 형식을 지원합니다:
    1. mix 형식: instruct_text + dataset_info.category
    2. original 형식: original.input/output 구조
    3. 직접 형식: input/output 구조

    Args:
        jsonl_path: JSONL 파일 경로

    Returns:
        데이터 리스트 (각 항목은 {"text": "...", "label": 0 or 1} 형식)
        라벨: 0=BLOCK(스팸), 1=ALLOW(정상)
    """
    data = []
    print(f"[INFO] 데이터셋 로딩: {jsonl_path}")

    # 라벨 매핑: BLOCK=0, ALLOW=1
    label_map = {"BLOCK": 0, "ALLOW": 1}

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)

                # 입력 텍스트 추출
                input_text = ""
                label = None

                # 1. mix 형식: instruct_text + dataset_info.category
                if "instruct_text" in item and "dataset_info" in item:
                    input_text = item.get("instruct_text", "").strip()
                    category = item.get("dataset_info", {}).get("category")

                    # category가 있으면 사용, 없으면 labels에서 추출
                    if category is not None:
                        # category: 0 = 정상(ALLOW), 1 = 스팸(BLOCK)
                        label = 1 if category == 0 else 0
                    elif "labels" in item and item["labels"]:
                        # labels에서 level1_type 사용: 0 = 정상, 7 = 스팸
                        level1_type = item["labels"][0].get("level1_type")
                        if level1_type is not None:
                            label = 1 if level1_type == 0 else 0

                # 2. original 형식: original.input/output 구조
                elif "original" in item:
                    original = item["original"]
                    input_data = original.get("input", {})
                    output_data = original.get("output", {})

                    # 입력 텍스트 구성
                    input_text = f"제목: {input_data.get('subject', '')}\n"
                    if input_data.get("attachments"):
                        attachments_str = ", ".join(input_data["attachments"])
                        input_text += f"첨부파일: {attachments_str}\n"
                    input_text += f"수신시간: {input_data.get('received_at', '')}"

                    # 라벨 추출
                    action = output_data.get("action", "")
                    if action in label_map:
                        label = label_map[action]

                # 3. 직접 형식: input/output 구조
                else:
                    input_data = item.get("input", {})
                    output_data = item.get("output", {})

                    if input_data and output_data:
                        input_text = f"제목: {input_data.get('subject', '')}\n"
                        if input_data.get("attachments"):
                            attachments_str = ", ".join(input_data["attachments"])
                            input_text += f"첨부파일: {attachments_str}\n"
                        input_text += f"수신시간: {input_data.get('received_at', '')}"

                        # 라벨 추출
                        action = output_data.get("action", "")
                        if action in label_map:
                            label = label_map[action]

                # 라벨이 있는 경우만 추가
                if input_text and label is not None:
                    data.append({"text": input_text, "label": label})

            except json.JSONDecodeError as e:
                if line_num <= 5:  # 처음 5개만 경고 출력
                    print(f"[WARNING] 라인 {line_num} JSON 파싱 오류: {e}")
                continue

    print(f"[OK] {len(data):,}개 샘플 로드 완료")
    print(f"[INFO] 라벨 분포: BLOCK(스팸)={sum(1 for d in data if d['label']==0)}, ALLOW(정상)={sum(1 for d in data if d['label']==1)}")
    return data


def train_lora_model(
    model_path: Path,
    train_dataset_path: Path,
    val_dataset_path: Optional[Path] = None,
    output_dir: Path = Path("outputs/lora_adapter"),
    *,
    # LoRA 하이퍼파라미터
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.1,
    target_modules: Optional[List[str]] = None,
    # 학습 하이퍼파라미터
    learning_rate: float = 1e-4,  # LoRA는 더 작은 학습률
    batch_size: int = 16,  # LoRA는 메모리가 적어서 배치 크기 증가 가능
    gradient_accumulation_steps: int = 2,
    num_epochs: int = 3,
    warmup_steps: int = 100,
    max_seq_length: int = 512,  # ELECTRA 모델의 max_position_embeddings에 맞춤
    # 기타 설정
    save_steps: int = 500,
    eval_steps: int = 500,
    logging_steps: int = 50,
    save_total_limit: int = 3,
    load_best_model_at_end: bool = True,
) -> None:
    """LoRA 어댑터를 사용하여 모델을 파인튜닝합니다 (FP16).

    Args:
        model_path: 모델 경로
        train_dataset_path: 학습 데이터셋 경로
        val_dataset_path: 검증 데이터셋 경로 (선택사항)
        output_dir: 출력 디렉토리 (LoRA 어댑터 저장 위치)
        lora_r: LoRA rank (rank가 클수록 더 많은 파라미터)
        lora_alpha: LoRA alpha (scaling factor)
        lora_dropout: LoRA dropout 비율
        target_modules: LoRA를 적용할 모듈 리스트 (None이면 자동 감지)
        learning_rate: 학습률 (LoRA는 일반적으로 1e-4 정도)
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
    print("LoRA 파인튜닝 시작 (FP16)")
    print("=" * 60)

    # 1. 모델 및 토크나이저 로드
    print("\n[1/4] 모델 및 토크나이저 로딩 중...")
    import os
    os.environ["TRUST_REMOTE_CODE"] = "false"

    model, tokenizer = load_korean_model_fp16(
        model_path=model_path,
        device="cuda",
        trust_remote_code=False,
    )

    # 모델 config 설정
    if hasattr(model, "config"):
        model.config.trust_remote_code = False
        if not hasattr(model.config, "_name_or_path"):
            model.config._name_or_path = str(model_path)

    # LoRA 설정
    print("\n[1.5/4] LoRA 어댑터 설정 중...")

    # ELECTRA 모델의 경우 target_modules 자동 감지
    if target_modules is None:
        # ELECTRA 구조에 맞는 모듈 이름
        if hasattr(model, "electra"):
            # 커스텀 래퍼 모델인 경우
            target_modules = ["query", "key", "value", "dense"]
        elif hasattr(model, "base_model"):
            # AutoModelForSequenceClassification인 경우
            base_model = model.base_model
            if hasattr(base_model, "embeddings") or hasattr(base_model, "encoder"):
                target_modules = ["query", "key", "value", "dense"]
            else:
                target_modules = ["query", "key", "value", "dense"]
        else:
            # 기본 ELECTRA 구조
            target_modules = ["query", "key", "value", "dense"]

    print(f"[INFO] LoRA 설정:")
    print(f"  - Rank (r): {lora_r}")
    print(f"  - Alpha: {lora_alpha}")
    print(f"  - Dropout: {lora_dropout}")
    print(f"  - Target modules: {target_modules}")

    # LoRA Config 생성
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,  # Sequence Classification
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        bias="none",  # bias는 학습하지 않음
    )

    # LoRA 모델로 변환
    model = get_peft_model(model, lora_config)

    # Classification head는 항상 학습 가능하게 설정
    if hasattr(model, "classifier"):
        for param in model.classifier.parameters():
            param.requires_grad = True
    elif hasattr(model, "score"):  # 일부 모델에서는 score로 명명
        for param in model.score.parameters():
            param.requires_grad = True

    # 파라미터 정보 출력
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n[INFO] 학습 파라미터:")
    print(f"  - 총 파라미터: {total_params:,}")
    print(f"  - 학습 가능 파라미터 (LoRA + Classifier): {trainable_params:,}")
    print(f"  - 학습 비율: {100 * trainable_params / total_params:.2f}%")

    # LoRA 어댑터 정보 출력
    model.print_trainable_parameters()

    # 2. 데이터셋 로드 및 토크나이징
    print("\n[2/4] 데이터셋 로딩 및 토크나이징 중...")
    train_data = load_classification_dataset(train_dataset_path)
    print(f"[OK] 학습 데이터: {len(train_data):,}개 샘플")

    # 데이터셋 토크나이징 함수 (라벨 포함)
    def tokenize_function(examples):
        tokenized = tokenizer(
            examples["text"],
            truncation=True,
            max_length=max_seq_length,
            padding=False,
        )
        # 라벨 추가
        tokenized["labels"] = examples["label"]
        return tokenized

    train_dataset = Dataset.from_list(train_data)
    train_dataset = train_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["text"],  # label은 유지
    )
    print(f"[OK] 학습 데이터셋 토크나이징 완료")

    eval_dataset = None
    if val_dataset_path and val_dataset_path.exists():
        val_data = load_classification_dataset(val_dataset_path)
        print(f"[OK] 검증 데이터: {len(val_data):,}개 샘플")
        eval_dataset = Dataset.from_list(val_data)
        eval_dataset = eval_dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=["text"],  # label은 유지
        )
        print(f"[OK] 검증 데이터셋 토크나이징 완료")

    # 3. 학습 인자 설정
    print("\n[3/4] 학습 인자 설정 중...")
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
        fp16=True,  # FP16 활성화
        bf16=False,  # BF16 비활성화
        dataloader_pin_memory=True,
        report_to="none",
        save_total_limit=save_total_limit,
        remove_unused_columns=False,
        max_grad_norm=None,  # Gradient clipping 비활성화 (FP16 gradient scaling 문제 방지)
        fp16_full_eval=False,  # Evaluation은 FP32로
    )

    print(f"[OK] 학습 인자 설정 완료:")
    print(f"  - 학습률: {learning_rate}")
    print(f"  - 배치 크기: {batch_size}")
    print(f"  - 그래디언트 누적: {gradient_accumulation_steps}")
    print(f"  - 에폭: {num_epochs}")
    print(f"  - 최대 시퀀스 길이: {max_seq_length}")

    # 4. 데이터 콜레이터 설정
    print("\n[4/4] 데이터 콜레이터 설정 중...")

    # Classification을 위한 데이터 콜레이터 (labels 포함)
    data_collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        padding=True,
    )
    print("[OK] 데이터 콜레이터 설정 완료 (Classification용)")

    # 5. 커스텀 Trainer 설정 (ELECTRA 호환)
    print("\n[5/5] 커스텀 Trainer 설정 중...")

    from transformers import Trainer

    class ElectraTrainer(Trainer):
        """ELECTRA 모델용 커스텀 Trainer (Classification)"""

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            # labels 추출 (inputs에서 제거하여 모델에 전달되지 않도록)
            labels = inputs.get("labels")

            # labels를 inputs에서 제거 (ELECTRA 모델은 labels를 받지 않음)
            model_inputs = {k: v for k, v in inputs.items() if k != "labels"}

            # Forward pass (labels 없이)
            outputs = model(**model_inputs)

            # Loss 계산
            from torch.nn import CrossEntropyLoss
            loss_fct = CrossEntropyLoss()
            logits = outputs.logits

            if labels is not None:
                # labels를 long 타입으로 변환하고 올바른 디바이스로 이동
                if isinstance(labels, torch.Tensor):
                    labels = labels.long()
                else:
                    labels = torch.tensor(labels, dtype=torch.long)

                # labels를 logits과 같은 디바이스로 이동
                if labels.device != logits.device:
                    labels = labels.to(logits.device)

                # Loss 계산: logits shape은 [batch_size, num_labels]
                # labels shape은 [batch_size]
                loss = loss_fct(logits, labels)
            else:
                # labels가 없으면 에러 (학습 중에는 항상 있어야 함)
                raise ValueError("Labels are required for training but not found in inputs")

            return (loss, outputs) if return_outputs else loss

    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "data_collator": data_collator,
        "tokenizer": tokenizer,
    }

    # eval_dataset이 있으면 추가
    if eval_dataset:
        trainer_kwargs["eval_dataset"] = eval_dataset

    trainer = ElectraTrainer(**trainer_kwargs)
    print("[OK] 커스텀 Trainer 설정 완료 (ELECTRA 호환)")

    # 학습 실행
    print("\n" + "=" * 60)
    print("학습 시작")
    print("=" * 60)

    # 학습 스텝 계산
    total_samples = len(train_dataset)
    effective_batch_size = batch_size * gradient_accumulation_steps
    steps_per_epoch = (total_samples + effective_batch_size - 1) // effective_batch_size
    total_steps = steps_per_epoch * num_epochs

    # 예상 시간 계산 (RTX 3050 기준)
    # LoRA는 학습 파라미터가 적어서 더 빠름
    seconds_per_step = 0.1  # LoRA는 더 빠름
    estimated_seconds = total_steps * seconds_per_step
    estimated_minutes = estimated_seconds / 60
    estimated_hours = estimated_minutes / 60

    print(f"[INFO] 학습 데이터: {total_samples:,}개 샘플")
    print(f"[INFO] 배치 크기: {batch_size} (그래디언트 누적: {gradient_accumulation_steps})")
    print(f"[INFO] 유효 배치 크기: {effective_batch_size}")
    print(f"[INFO] 에폭당 스텝: {steps_per_epoch:,}")
    print(f"[INFO] 총 학습 스텝: {total_steps:,}")
    print(f"[INFO] 에폭 수: {num_epochs}")
    print(f"\n[INFO] 예상 학습 시간 (RTX 3050 기준):")
    if estimated_hours >= 1:
        print(f"  - 약 {estimated_hours:.1f}시간 ({estimated_minutes:.1f}분)")
    else:
        print(f"  - 약 {estimated_minutes:.1f}분")
    print(f"  - 배치당 약 {seconds_per_step*1000:.0f}ms 소요 예상")
    print("=" * 60 + "\n")

    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\n[WARNING] 사용자에 의해 학습이 중단되었습니다.")
        print("[INFO] 현재까지의 체크포인트를 저장합니다...")
    except Exception as e:
        print(f"\n[ERROR] 학습 중 오류 발생: {e}")
        raise

    # 최종 LoRA 어댑터 저장
    print("\n" + "=" * 60)
    print("LoRA 어댑터 저장")
    print("=" * 60)
    final_output_dir = output_dir / "final"
    final_output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] 저장 위치: {final_output_dir}")

    # LoRA 어댑터만 저장 (베이스 모델은 저장하지 않음)
    model.save_pretrained(str(final_output_dir))
    tokenizer.save_pretrained(str(final_output_dir))

    print(f"\n[OK] 학습 완료!")
    print(f"[OK] LoRA 어댑터 저장 위치: {final_output_dir}")
    print(f"[INFO] 어댑터 로드 방법:")
    print(f"  from peft import PeftModel")
    print(f"  model = PeftModel.from_pretrained(base_model, '{final_output_dir}')")
    print("=" * 60)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="LoRA 파인튜닝 (FP16)")
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="모델 경로 (기본값: 프로젝트 루트 기준 model_weights/ko)",
    )
    parser.add_argument(
        "--train_dataset",
        type=str,
        default=None,
        help="학습 데이터셋 경로 (JSONL, 기본값: 프로젝트 루트 기준 api/app/data/data/mix/mixed_email_dataset.jsonl)",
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
        help="출력 디렉토리 (LoRA 어댑터 저장 위치)",
    )
    parser.add_argument(
        "--lora_r",
        type=int,
        default=8,
        help="LoRA rank",
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=16,
        help="LoRA alpha",
    )
    parser.add_argument(
        "--lora_dropout",
        type=float,
        default=0.1,
        help="LoRA dropout",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="학습률 (LoRA는 일반적으로 1e-4)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="배치 크기 (LoRA는 메모리가 적어서 더 큰 배치 가능)",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=2,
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
        default=512,
        help="최대 시퀀스 길이 (ELECTRA 모델은 512)",
    )

    args = parser.parse_args()

    # 경로 설정 (프로젝트 루트를 찾음)
    # lora_adapter.py 위치: langchain/api/app/services/spam_classifier copy/
    script_dir = Path(__file__).parent.resolve()

    # langchain 폴더를 찾을 때까지 상위 디렉토리 탐색
    current = script_dir
    project_root = None
    max_depth = 10  # 최대 10단계까지 탐색
    for _ in range(max_depth):
        # langchain 디렉토리 확인 (api 폴더가 있는지로 확인)
        if (current / "api" / "model_weights").exists() or (current / "api" / "app").exists():
            project_root = current
            break
        if current.parent == current:  # 루트에 도달
            break
        current = current.parent

    if project_root is None:
        # 찾지 못한 경우 기본 경로 사용 (5단계 위로)
        project_root = script_dir.parent.parent.parent.parent.parent
        print(f"[WARNING] 프로젝트 루트를 자동으로 찾지 못했습니다. 기본값 사용: {project_root}")

    # 디버깅: 경로 확인
    print(f"[DEBUG] Script dir: {script_dir}")
    print(f"[DEBUG] Project root: {project_root}")

    # 모델 경로 설정
    if args.model_path:
        model_path = Path(args.model_path)
        if not model_path.is_absolute():
            model_path = (project_root / model_path).resolve()
    else:
        # 기본값: 프로젝트 루트 기준 api/model_weights/ko
        model_path = (project_root / "api" / "model_weights" / "ko").resolve()

    print(f"[DEBUG] Model path: {model_path}")

    # 학습 데이터셋 경로 설정
    if args.train_dataset:
        train_dataset_path = Path(args.train_dataset)
        if not train_dataset_path.is_absolute():
            train_dataset_path = (project_root / train_dataset_path).resolve()
    else:
        # 기본값: 프로젝트 루트 기준
        train_dataset_path = (project_root / "api" / "app" / "data" / "data" / "mix" / "mixed_email_dataset.jsonl").resolve()

    print(f"[DEBUG] Train dataset path: {train_dataset_path}")

    # 검증 데이터셋 경로 설정
    val_dataset_path = None
    if args.val_dataset:
        val_dataset_path = Path(args.val_dataset)
        if not val_dataset_path.is_absolute():
            val_dataset_path = (project_root / val_dataset_path).resolve()

    # 출력 디렉토리 설정
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = (project_root / output_dir).resolve()

    # 파일 존재 확인
    if not model_path.exists():
        print(f"[ERROR] 모델 경로를 찾을 수 없습니다: {model_path}")
        sys.exit(1)

    if not train_dataset_path.exists():
        print(f"[ERROR] 학습 데이터셋을 찾을 수 없습니다: {train_dataset_path}")
        sys.exit(1)

    # 학습 실행
    try:
        train_lora_model(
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

