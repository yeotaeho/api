"""학습된 스팸 분류 모델 테스트 모듈."""

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def load_test_dataset(jsonl_path: Path) -> List[Dict[str, any]]:
    """테스트 데이터셋을 로드합니다.

    Args:
        jsonl_path: JSONL 파일 경로

    Returns:
        데이터 리스트 (각 항목은 {"text": "...", "label": 0 or 1} 형식)
    """
    data = []
    print(f"[INFO] 테스트 데이터셋 로딩: {jsonl_path}")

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

                if "original" in item:
                    original = item["original"]
                    input_data = original.get("input", {})
                    output_data = original.get("output", {})

                    input_text = f"제목: {input_data.get('subject', '')}\n"
                    if input_data.get("attachments"):
                        attachments_str = ", ".join(input_data["attachments"])
                        input_text += f"첨부파일: {attachments_str}\n"
                    input_text += f"수신시간: {input_data.get('received_at', '')}"

                    action = output_data.get("action", "")
                    if action in label_map:
                        label = label_map[action]
                else:
                    input_data = item.get("input", {})
                    output_data = item.get("output", {})

                    if input_data and output_data:
                        input_text = f"제목: {input_data.get('subject', '')}\n"
                        if input_data.get("attachments"):
                            attachments_str = ", ".join(input_data["attachments"])
                            input_text += f"첨부파일: {attachments_str}\n"
                        input_text += f"수신시간: {input_data.get('received_at', '')}"

                        action = output_data.get("action", "")
                        if action in label_map:
                            label = label_map[action]

                if input_text and label is not None:
                    data.append({"text": input_text, "label": label})

            except json.JSONDecodeError:
                continue

    print(f"[OK] {len(data):,}개 샘플 로드 완료")
    print(f"[INFO] 라벨 분포: BLOCK={sum(1 for d in data if d['label']==0)}, ALLOW={sum(1 for d in data if d['label']==1)}")
    return data


def load_trained_model(model_path: Path, device: str = "cuda") -> Tuple[AutoModelForSequenceClassification, AutoTokenizer]:
    """학습된 모델을 로드합니다.

    Args:
        model_path: 모델 경로
        device: 실행 장치

    Returns:
        (model, tokenizer) 튜플
    """
    print("=" * 60)
    print("학습된 모델 로드")
    print("=" * 60)

    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"모델 경로를 찾을 수 없습니다: {model_path}")

    print(f"[INFO] 모델 경로: {model_path}")

    # 토크나이저 로드
    print("\n[INFO] 토크나이저 로딩 중...")
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    print("[OK] 토크나이저 로드 완료")

    # 모델 로드
    print("\n[INFO] 모델 로딩 중...")
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_path),
        torch_dtype=torch.float16 if device == "cuda" and torch.cuda.is_available() else torch.float32,
    )

    if device == "cuda" and torch.cuda.is_available():
        model = model.cuda()
        print("[OK] 모델을 GPU에 로드 완료")
    else:
        model = model.cpu()
        print("[OK] 모델을 CPU에 로드 완료")

    model.eval()  # 평가 모드
    print("[OK] 모델 로드 완료")
    print("=" * 60)

    return model, tokenizer


def debug_model_output(model, tokenizer, text: str, device: str = "cuda") -> None:
    """모델 출력 디버깅.

    Args:
        model: 학습된 모델
        tokenizer: 토크나이저
        text: 입력 텍스트
        device: 실행 장치
    """
    inputs = tokenizer(
        text,
        truncation=True,
        max_length=512,
        padding=True,
        return_tensors="pt",
    )
    if device == "cuda" and torch.cuda.is_available():
        inputs = {k: v.cuda() for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1)

    print("\n[DEBUG] 모델 출력:")
    print(f"  Logits shape: {logits.shape}")
    print(f"  Logits: {logits.cpu().numpy()}")
    print(f"  Probabilities: {probs.cpu().numpy()}")
    print(f"  Predicted label: {logits.argmax(dim=-1).item()}")
    print(f"  BLOCK prob: {probs[0][0].item():.6f}")
    print(f"  ALLOW prob: {probs[0][1].item():.6f}")


def predict(model, tokenizer, text: str, device: str = "cuda", debug: bool = False) -> Tuple[int, float, float]:
    """단일 텍스트에 대한 예측을 수행합니다.

    Args:
        model: 학습된 모델
        tokenizer: 토크나이저
        text: 입력 텍스트
        device: 실행 장치
        debug: 디버그 모드 (모델 출력 상세 정보 출력)

    Returns:
        (예측 라벨, BLOCK 확률, ALLOW 확률) 튜플
    """
    # 토크나이징
    inputs = tokenizer(
        text,
        truncation=True,
        max_length=512,
        padding=True,
        return_tensors="pt",
    )

    if device == "cuda" and torch.cuda.is_available():
        inputs = {k: v.cuda() for k, v in inputs.items()}

    # 예측
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1)

    # 디버그 모드
    if debug:
        print(f"\n[DEBUG] Logits: {logits.cpu().numpy()}")
        print(f"[DEBUG] Probabilities: {probs.cpu().numpy()}")

    # 결과 추출
    predicted_label = logits.argmax(dim=-1).item()
    block_prob = probs[0][0].item()
    allow_prob = probs[0][1].item()

    return predicted_label, block_prob, allow_prob


def evaluate_model(
    model,
    tokenizer,
    test_data: List[Dict[str, any]],
    device: str = "cuda",
    batch_size: int = 32,
    debug: bool = False,
) -> Dict[str, float]:
    """모델을 평가합니다.

    Args:
        model: 학습된 모델
        tokenizer: 토크나이저
        test_data: 테스트 데이터
        device: 실행 장치
        batch_size: 배치 크기

    Returns:
        평가 지표 딕셔너리
    """
    print("\n" + "=" * 60)
    print("모델 평가 시작")
    print("=" * 60)

    all_predictions = []
    all_labels = []

    # 배치 단위로 예측
    print(f"[INFO] 배치 크기: {batch_size}")
    print(f"[INFO] 총 {len(test_data)}개 샘플 평가 중...")

    for i in range(0, len(test_data), batch_size):
        batch = test_data[i:i + batch_size]
        texts = [item["text"] for item in batch]
        labels = [item["label"] for item in batch]

        # 토크나이징
        inputs = tokenizer(
            texts,
            truncation=True,
            max_length=512,
            padding=True,
            return_tensors="pt",
        )

        if device == "cuda" and torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}

        # 예측
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            predictions = logits.argmax(dim=-1).cpu().numpy()

        # 디버그: 첫 번째 배치의 상세 정보 출력
        if debug and i == 0:
            print(f"\n[DEBUG] 첫 번째 배치 예측:")
            print(f"  Logits shape: {logits.shape}")
            print(f"  Logits (처음 5개): {logits[:5].cpu().numpy()}")
            probs = torch.softmax(logits, dim=-1)
            print(f"  Probabilities (처음 5개): {probs[:5].cpu().numpy()}")
            print(f"  Predictions (처음 10개): {predictions[:10]}")
            print(f"  Labels (처음 10개): {labels[:10]}")

        all_predictions.extend(predictions.tolist())
        all_labels.extend(labels)

        if (i + batch_size) % (batch_size * 10) == 0:
            print(f"  진행: {min(i + batch_size, len(test_data))}/{len(test_data)} 샘플")

    print(f"[OK] 평가 완료: {len(all_predictions)}개 샘플")

    # 예측 분포 확인
    unique_predictions, counts = torch.unique(torch.tensor(all_predictions), return_counts=True)
    print(f"\n[INFO] 예측 분포:")
    for pred, count in zip(unique_predictions.tolist(), counts.tolist()):
        label_name = "BLOCK" if pred == 0 else "ALLOW"
        print(f"  {label_name} ({pred}): {count}개 ({count/len(all_predictions)*100:.2f}%)")

    # 평가 지표 계산
    accuracy = accuracy_score(all_labels, all_predictions)

    # Classification report
    # labels 파라미터를 명시적으로 지정하여 클래스 불일치 문제 해결
    target_names = ["BLOCK", "ALLOW"]
    labels_list = [0, 1]  # BLOCK=0, ALLOW=1

    report = classification_report(
        all_labels,
        all_predictions,
        labels=labels_list,
        target_names=target_names,
        output_dict=True,
        zero_division=0,  # 0으로 나누기 방지
    )

    # Confusion matrix (labels 명시)
    cm = confusion_matrix(all_labels, all_predictions, labels=[0, 1])

    # 결과 출력
    print("\n" + "=" * 60)
    print("평가 결과")
    print("=" * 60)
    print(f"\n[정확도 (Accuracy)]: {accuracy:.4f} ({accuracy*100:.2f}%)")

    print("\n[분류 리포트]")
    # BLOCK 클래스 리포트
    if 'BLOCK' in report:
        print(f"  BLOCK (0):")
        print(f"    Precision: {report['BLOCK']['precision']:.4f}")
        print(f"    Recall:    {report['BLOCK']['recall']:.4f}")
        print(f"    F1-Score:  {report['BLOCK']['f1-score']:.4f}")
        print(f"    Support:   {int(report['BLOCK']['support'])}")
    else:
        print(f"  BLOCK (0): 데이터에 없음")

    # ALLOW 클래스 리포트
    if 'ALLOW' in report:
        print(f"\n  ALLOW (1):")
        print(f"    Precision: {report['ALLOW']['precision']:.4f}")
        print(f"    Recall:    {report['ALLOW']['recall']:.4f}")
        print(f"    F1-Score:  {report['ALLOW']['f1-score']:.4f}")
        print(f"    Support:   {int(report['ALLOW']['support'])}")
    else:
        print(f"\n  ALLOW (1): 데이터에 없음")

    print(f"\n  Macro Avg:")
    print(f"    Precision: {report['macro avg']['precision']:.4f}")
    print(f"    Recall:    {report['macro avg']['recall']:.4f}")
    print(f"    F1-Score:  {report['macro avg']['f1-score']:.4f}")

    print(f"\n  Weighted Avg:")
    print(f"    Precision: {report['weighted avg']['precision']:.4f}")
    print(f"    Recall:    {report['weighted avg']['recall']:.4f}")
    print(f"    F1-Score:  {report['weighted avg']['f1-score']:.4f}")

    print("\n[혼동 행렬 (Confusion Matrix)]")
    print("        예측")
    print("      BLOCK  ALLOW")
    print(f"BLOCK  {cm[0][0]:5d}  {cm[0][1]:5d}")
    print(f"ALLOW  {cm[1][0]:5d}  {cm[1][1]:5d}")

    print("=" * 60)

    return {
        "accuracy": accuracy,
        "report": report,
        "confusion_matrix": cm.tolist(),
    }


def test_single_example(model, tokenizer, text: str, device: str = "cuda") -> None:
    """단일 예제를 테스트합니다.

    Args:
        model: 학습된 모델
        tokenizer: 토크나이저
        text: 입력 텍스트
        device: 실행 장치
    """
    print("\n" + "=" * 60)
    print("단일 예제 테스트")
    print("=" * 60)
    print(f"\n[입력 텍스트]")
    print(text)

    predicted_label, block_prob, allow_prob = predict(model, tokenizer, text, device)

    label_name = "BLOCK" if predicted_label == 0 else "ALLOW"
    print(f"\n[예측 결과]")
    print(f"  예측: {label_name} (라벨: {predicted_label})")
    print(f"  BLOCK 확률: {block_prob:.4f} ({block_prob*100:.2f}%)")
    print(f"  ALLOW 확률: {allow_prob:.4f} ({allow_prob*100:.2f}%)")
    print("=" * 60)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="학습된 스팸 분류 모델 테스트")
    parser.add_argument(
        "--model_path",
        type=str,
        default="outputs/full_finetune/final",
        help="학습된 모델 경로",
    )
    parser.add_argument(
        "--test_dataset",
        type=str,
        default="outputs/train_val_split/val.jsonl",
        help="테스트 데이터셋 경로",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="실행 장치",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="배치 크기",
    )
    parser.add_argument(
        "--single_test",
        type=str,
        default=None,
        help="단일 텍스트 테스트 (예: '제목: 광고 메일\\n수신시간: 2024-01-01 12:00:00')",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="디버그 모드 (상세 정보 출력)",
    )

    args = parser.parse_args()

    # 경로 설정
    script_dir = Path(__file__).parent.parent.parent.parent
    model_path = Path(args.model_path)
    if not model_path.is_absolute():
        model_path = (script_dir / model_path).resolve()

    test_dataset_path = Path(args.test_dataset)
    if not test_dataset_path.is_absolute():
        test_dataset_path = (script_dir / test_dataset_path).resolve()

    # 모델 로드
    try:
        model, tokenizer = load_trained_model(model_path, device=args.device)

        # 단일 테스트
        if args.single_test:
            if args.debug:
                debug_model_output(model, tokenizer, args.single_test, device=args.device)
            test_single_example(model, tokenizer, args.single_test, device=args.device)
        else:
            # 전체 데이터셋 평가
            if not test_dataset_path.exists():
                print(f"[ERROR] 테스트 데이터셋을 찾을 수 없습니다: {test_dataset_path}")
                sys.exit(1)

            test_data = load_test_dataset(test_dataset_path)
            if len(test_data) == 0:
                print("[ERROR] 테스트 데이터가 없습니다.")
                sys.exit(1)

            # 디버그: 첫 번째 샘플로 모델 출력 확인
            if args.debug:
                print("\n[DEBUG] 첫 번째 샘플로 모델 출력 확인:")
                debug_model_output(model, tokenizer, test_data[0]["text"], device=args.device)
                print(f"실제 라벨: {'BLOCK' if test_data[0]['label'] == 0 else 'ALLOW'} ({test_data[0]['label']})")

            results = evaluate_model(
                model,
                tokenizer,
                test_data,
                device=args.device,
                batch_size=args.batch_size,
                debug=args.debug,
            )

            print(f"\n[OK] 테스트 완료!")
            print(f"[OK] 최종 정확도: {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")

    except Exception as e:
        print(f"\n[ERROR] 테스트 중 오류 발생: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

