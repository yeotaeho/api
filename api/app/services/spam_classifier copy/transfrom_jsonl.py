"""Data Quality Validation, Tokenization Preparation, and Train/Validation Split Module.

SFT 데이터셋의 품질을 검증하고 정제한 후, 토크나이징 준비 및 Train/Validation 분할을 수행합니다.
"""

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from transformers import AutoTokenizer

from pydantic import BaseModel, ValidationError, field_validator


class SFTDataSchema(BaseModel):
    """SFT 데이터 스키마 검증 모델."""

    instruction: str
    input: Dict[str, Any]
    output: Dict[str, Any]

    @field_validator("instruction")
    @classmethod
    def validate_instruction(cls, v: str) -> str:
        """Instruction 필드 검증."""
        if not v or not v.strip():
            raise ValueError("instruction 필드는 비어있을 수 없습니다.")
        if len(v) > 1000:
            raise ValueError("instruction 필드가 너무 깁니다 (1000자 초과).")
        return v.strip()

    @field_validator("input")
    @classmethod
    def validate_input(cls, v: Dict[str, Any]) -> Dict[str, Any]:
        """Input 필드 검증."""
        if not isinstance(v, dict):
            raise ValueError("input 필드는 딕셔너리여야 합니다.")
        if "subject" not in v:
            raise ValueError("input 필드에 'subject' 키가 없습니다.")
        return v

    @field_validator("output")
    @classmethod
    def validate_output(cls, v: Dict[str, Any]) -> Dict[str, Any]:
        """Output 필드 검증."""
        if not isinstance(v, dict):
            raise ValueError("output 필드는 딕셔너리여야 합니다.")
        if "action" not in v:
            raise ValueError("output 필드에 'action' 키가 없습니다.")
        if v.get("action") not in ["BLOCK", "ALLOW"]:
            raise ValueError("output.action은 'BLOCK' 또는 'ALLOW'여야 합니다.")
        return v


@dataclass
class QualityMetrics:
    """데이터 품질 지표."""

    total_samples: int = 0
    valid_samples: int = 0
    invalid_samples: int = 0
    duplicate_samples: int = 0
    empty_subject: int = 0
    empty_output: int = 0
    invalid_action: int = 0
    low_confidence: int = 0
    too_long_subject: int = 0
    encoding_issues: int = 0
    too_long_sequences: int = 0
    validation_errors: List[str] = field(default_factory=list)

    def calculate_quality_score(self) -> float:
        """품질 점수를 계산합니다 (0-100)."""
        if self.total_samples == 0:
            return 0.0

        valid_ratio = self.valid_samples / self.total_samples
        duplicate_penalty = self.duplicate_samples / self.total_samples * 0.1
        quality_score = (valid_ratio - duplicate_penalty) * 100

        return max(0.0, min(100.0, quality_score))


class DataRefiner:
    """데이터 정제 클래스."""

    def __init__(self) -> None:
        """정제기 초기화."""
        # 제거할 특수 문자 패턴
        self.control_char_pattern = re.compile(r"[\x00-\x1f\x7f-\x9f]")
        # 연속된 공백 패턴
        self.multiple_space_pattern = re.compile(r"\s+")
        # 연속된 줄바꿈 패턴
        self.multiple_newline_pattern = re.compile(r"\n{3,}")

    def clean_text(self, text: str) -> str:
        """텍스트를 정제합니다.

        Args:
            text: 정제할 텍스트

        Returns:
            정제된 텍스트
        """
        if not text:
            return ""

        # 제어 문자 제거
        text = self.control_char_pattern.sub("", text)

        # 연속된 공백을 하나로
        text = self.multiple_space_pattern.sub(" ", text)

        # 연속된 줄바꿈을 두 개로 제한
        text = self.multiple_newline_pattern.sub("\n\n", text)

        # 앞뒤 공백 제거
        text = text.strip()

        return text

    def refine_subject(self, subject: str) -> str:
        """제목을 정제합니다.

        Args:
            subject: 정제할 제목

        Returns:
            정제된 제목
        """
        if not subject:
            return ""

        # 기본 텍스트 정제
        cleaned = self.clean_text(subject)

        # 연속된 특수문자 정리 (예: !!! -> !)
        cleaned = re.sub(r"([!?.]){2,}", r"\1", cleaned)

        return cleaned

    def refine_attachments(self, attachments: List[str]) -> List[str]:
        """첨부파일 목록을 정제합니다.

        Args:
            attachments: 첨부파일 목록

        Returns:
            정제된 첨부파일 목록
        """
        if not attachments:
            return []

        cleaned_attachments = []
        for attachment in attachments:
            cleaned = self.clean_text(attachment)
            if cleaned:
                cleaned_attachments.append(cleaned)

        return cleaned_attachments

    def refine_output(self, output: Dict[str, Any]) -> Dict[str, Any]:
        """Output을 정제합니다.

        Args:
            output: 정제할 output

        Returns:
            정제된 output
        """
        refined = output.copy()

        # Reason 정제
        if "reason" in refined and isinstance(refined["reason"], str):
            refined["reason"] = self.clean_text(refined["reason"])

        # Confidence 정제 (소수점 둘째 자리로 반올림)
        if "confidence" in refined:
            try:
                confidence = float(refined["confidence"])
                refined["confidence"] = round(max(0.0, min(1.0, confidence)), 2)
            except (ValueError, TypeError):
                refined["confidence"] = 0.9  # 기본값

        return refined

    def refine(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """전체 데이터를 정제합니다.

        Args:
            data: 정제할 데이터

        Returns:
            정제된 데이터
        """
        refined = data.copy()

        # Instruction 정제
        if "instruction" in refined:
            refined["instruction"] = self.clean_text(refined["instruction"])

        # Input 정제
        if "input" in refined and isinstance(refined["input"], dict):
            input_data = refined["input"].copy()

            # Subject 정제
            if "subject" in input_data:
                input_data["subject"] = self.refine_subject(input_data["subject"])

            # Attachments 정제
            if "attachments" in input_data and isinstance(input_data["attachments"], list):
                input_data["attachments"] = self.refine_attachments(input_data["attachments"])

            # Received_at 정제
            if "received_at" in input_data:
                input_data["received_at"] = self.clean_text(input_data["received_at"])

            refined["input"] = input_data

        # Output 정제
        if "output" in refined and isinstance(refined["output"], dict):
            refined["output"] = self.refine_output(refined["output"])

        return refined


class TokenizationPreparator:
    """토크나이징 준비 및 시퀀스 길이 관리 클래스."""

    def __init__(
        self,
        model_path: Path,
        max_sequence_length: int = 2048,
        trust_remote_code: bool = True,
    ) -> None:
        """토크나이징 준비기 초기화.

        Args:
            model_path: 모델 경로
            max_sequence_length: 최대 시퀀스 길이
            trust_remote_code: 원격 코드 신뢰 여부
        """
        self.model_path = model_path
        self.max_sequence_length = max_sequence_length
        self.tokenizer: Optional[AutoTokenizer] = None
        self.trust_remote_code = trust_remote_code

    def load_tokenizer(self) -> AutoTokenizer:
        """토크나이저를 로드합니다.

        Returns:
            토크나이저 인스턴스
        """
        if self.tokenizer is None:
            print(f"[INFO] 토크나이저 로딩: {self.model_path}")
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(self.model_path),
                trust_remote_code=self.trust_remote_code,
                use_fast=True,
            )

            # Pad token 설정
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

            print(f"[OK] 토크나이저 로드 완료 (vocab_size: {self.tokenizer.vocab_size})")
        return self.tokenizer

    def format_sft_prompt(self, example: Dict[str, Any]) -> str:
        """SFT 데이터를 모델 입력 형식으로 변환합니다.

        Args:
            example: SFT 데이터 예제

        Returns:
            포맷된 프롬프트 문자열
        """
        instruction = example.get("instruction", "")
        input_data = example.get("input", {})
        output_data = example.get("output", {})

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

        return prompt

    def tokenize_and_validate_length(
        self, text: str, return_length: bool = False
    ) -> Tuple[List[int], bool, int] | Tuple[List[int], bool]:
        """텍스트를 토크나이징하고 길이를 검증합니다.

        Args:
            text: 토크나이징할 텍스트
            return_length: 길이 반환 여부

        Returns:
            (토큰 ID 리스트, 유효성 여부) 또는 (토큰 ID 리스트, 유효성 여부, 길이)
        """
        if self.tokenizer is None:
            self.load_tokenizer()

        tokens = self.tokenizer.encode(text, add_special_tokens=True)
        length = len(tokens)
        is_valid = length <= self.max_sequence_length

        if return_length:
            return tokens, is_valid, length
        return tokens, is_valid

    def prepare_for_training(
        self, data: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], QualityMetrics]:
        """학습 준비를 수행합니다 (포맷팅 및 길이 검증).

        Args:
            data: 처리할 데이터 리스트

        Returns:
            (준비된 데이터 리스트, 품질 지표)
        """
        metrics = QualityMetrics()
        metrics.total_samples = len(data)

        prepared_data: List[Dict[str, Any]] = []
        seen_keys: set = set()

        print(f"[INFO] 학습 준비 중... (최대 시퀀스 길이: {self.max_sequence_length})")

        for idx, item in enumerate(data):
            # 스키마 검증
            try:
                SFTDataSchema(**item)
            except ValidationError:
                metrics.invalid_samples += 1
                continue

            # 프롬프트 포맷팅
            prompt = self.format_sft_prompt(item)

            # 토크나이징 및 길이 검증
            tokens, is_valid_length, length = self.tokenize_and_validate_length(prompt, return_length=True)

            if not is_valid_length:
                metrics.too_long_sequences += 1
                metrics.invalid_samples += 1
                if idx < 10:  # 처음 10개만 상세 로그
                    print(f"[WARNING] 샘플 {idx+1}: 시퀀스 길이 초과 ({length} > {self.max_sequence_length})")
                continue

            # 중복 체크
            subject = item.get("input", {}).get("subject", "")
            attachments = tuple(item.get("input", {}).get("attachments", []))
            key = (subject, attachments)

            if key in seen_keys:
                metrics.duplicate_samples += 1
                continue

            seen_keys.add(key)

            # 준비된 데이터 추가
            prepared_data.append({
                "text": prompt,
                "tokens": tokens,
                "token_length": length,
                "original": item,
            })

            metrics.valid_samples += 1

            # 진행 상황 출력
            if (idx + 1) % 1000 == 0:
                print(f"  처리 중... {idx+1:,}/{len(data):,} ({metrics.valid_samples:,}개 유효)")

        return prepared_data, metrics


class TrainValSplitter:
    """Train/Validation 분할 클래스."""

    def __init__(
        self,
        train_ratio: float = 0.9,
        random_seed: int = 42,
        stratify_by_action: bool = True,
    ) -> None:
        """분할기 초기화.

        Args:
            train_ratio: 학습 데이터 비율 (기본값: 0.9)
            random_seed: 랜덤 시드
            stratify_by_action: action 기준으로 계층화 분할 여부
        """
        self.train_ratio = train_ratio
        self.random_seed = random_seed
        self.stratify_by_action = stratify_by_action

    def split(
        self, data: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """데이터를 Train/Validation으로 분할합니다.

        Args:
            data: 분할할 데이터 리스트

        Returns:
            (train_data, val_data) 튜플
        """
        np.random.seed(self.random_seed)

        if self.stratify_by_action:
            # Action 기준으로 계층화 분할
            block_data = [d for d in data if d.get("original", {}).get("output", {}).get("action") == "BLOCK"]
            allow_data = [d for d in data if d.get("original", {}).get("output", {}).get("action") == "ALLOW"]

            print(f"[INFO] 계층화 분할:")
            print(f"  BLOCK: {len(block_data):,}개")
            print(f"  ALLOW: {len(allow_data):,}개")

            # 각 클래스별로 분할
            block_train_size = int(len(block_data) * self.train_ratio)
            allow_train_size = int(len(allow_data) * self.train_ratio)

            np.random.shuffle(block_data)
            np.random.shuffle(allow_data)

            train_data = block_data[:block_train_size] + allow_data[:allow_train_size]
            val_data = block_data[block_train_size:] + allow_data[allow_train_size:]

            np.random.shuffle(train_data)
            np.random.shuffle(val_data)
        else:
            # 단순 랜덤 분할
            np.random.shuffle(data)
            train_size = int(len(data) * self.train_ratio)
            train_data = data[:train_size]
            val_data = data[train_size:]

        print(f"[OK] 분할 완료:")
        print(f"  Train: {len(train_data):,}개 ({len(train_data)/len(data)*100:.2f}%)")
        print(f"  Validation: {len(val_data):,}개 ({len(val_data)/len(data)*100:.2f}%)")

        return train_data, val_data


def load_jsonl(jsonl_path: Path) -> List[Dict[str, Any]]:
    """JSONL 파일을 로드합니다.

    Args:
        jsonl_path: JSONL 파일 경로

    Returns:
        데이터 리스트
    """
    data = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                data.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"[WARNING] 라인 {line_num} JSON 파싱 오류: {e}")
                continue
    return data


def save_jsonl(data: List[Dict[str, Any]], output_path: Path, save_tokens: bool = False) -> None:
    """데이터를 JSONL 파일로 저장합니다.

    Args:
        data: 저장할 데이터 리스트
        output_path: 출력 파일 경로
        save_tokens: 토큰 정보 저장 여부
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for item in data:
            if save_tokens:
                # 토큰 정보 포함
                save_item = {
                    "text": item["text"],
                    "token_length": item["token_length"],
                    "original": item["original"],
                }
            else:
                # 원본 데이터만 저장
                save_item = item.get("original", item)

            f.write(json.dumps(save_item, ensure_ascii=False) + "\n")


def process_dataset(
    input_path: Path,
    model_path: Path,
    output_dir: Path,
    *,
    refine: bool = True,
    remove_duplicates: bool = True,
    max_sequence_length: int = 2048,
    train_ratio: float = 0.9,
    stratify_by_action: bool = True,
    random_seed: int = 42,
    save_tokens: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], QualityMetrics]:
    """전체 데이터셋 처리 파이프라인을 실행합니다.

    Args:
        input_path: 입력 JSONL 파일 경로
        model_path: 모델 경로 (토크나이저 로드용)
        output_dir: 출력 디렉토리
        refine: 정제 수행 여부
        remove_duplicates: 중복 제거 여부
        max_sequence_length: 최대 시퀀스 길이
        train_ratio: 학습 데이터 비율
        stratify_by_action: action 기준 계층화 분할 여부
        random_seed: 랜덤 시드
        save_tokens: 토큰 정보 저장 여부

    Returns:
        (train_data, val_data, metrics) 튜플
    """
    print("=" * 60)
    print("데이터 품질 검증 및 Train/Validation 분할")
    print("=" * 60)

    # 1. 데이터 로딩
    print(f"\n[INFO] 데이터셋 로딩: {input_path}")
    data = load_jsonl(input_path)
    print(f"[OK] {len(data):,}개 샘플 로드")

    # 2. 데이터 정제
    refiner = DataRefiner()
    if refine:
        print("\n[INFO] 데이터 정제 중...")
        data = [refiner.refine(item) for item in data]
        print(f"[OK] 정제 완료")

    # 3. 토크나이징 준비 및 시퀀스 길이 검증
    preparator = TokenizationPreparator(
        model_path=model_path,
        max_sequence_length=max_sequence_length,
        trust_remote_code=True,
    )
    prepared_data, metrics = preparator.prepare_for_training(data)

    # 4. Train/Validation 분할
    splitter = TrainValSplitter(
        train_ratio=train_ratio,
        random_seed=random_seed,
        stratify_by_action=stratify_by_action,
    )
    train_data, val_data = splitter.split(prepared_data)

    # 5. 저장
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.jsonl"
    val_path = output_dir / "val.jsonl"

    print(f"\n[INFO] 데이터 저장 중...")
    save_jsonl(train_data, train_path, save_tokens=save_tokens)
    save_jsonl(val_data, val_path, save_tokens=save_tokens)
    print(f"[OK] Train 데이터 저장: {train_path}")
    print(f"[OK] Validation 데이터 저장: {val_path}")

    # 6. 리포트 생성
    print("\n" + "=" * 60)
    print("처리 리포트")
    print("=" * 60)
    print(f"총 샘플 수: {metrics.total_samples:,}")
    print(f"유효한 샘플: {metrics.valid_samples:,} ({metrics.valid_samples/metrics.total_samples*100:.2f}%)")
    print(f"무효한 샘플: {metrics.invalid_samples:,} ({metrics.invalid_samples/metrics.total_samples*100:.2f}%)")
    print(f"중복 샘플: {metrics.duplicate_samples:,}")
    print(f"시퀀스 길이 초과: {metrics.too_long_sequences:,}")
    print(f"품질 점수: {metrics.calculate_quality_score():.2f}/100")
    print("=" * 60)

    return train_data, val_data, metrics


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="데이터 품질 검증, 토크나이징 준비 및 Train/Validation 분할")
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="입력 JSONL 파일 경로",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="model_weights",
        help="모델 경로 (토크나이저 로드용)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="app/data/data/spam_agent_processed",
        help="출력 디렉토리",
    )
    parser.add_argument(
        "--no-refine",
        action="store_true",
        help="정제를 수행하지 않음",
    )
    parser.add_argument(
        "--max-sequence-length",
        type=int,
        default=2048,
        help="최대 시퀀스 길이",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.9,
        help="학습 데이터 비율",
    )
    parser.add_argument(
        "--no-stratify",
        action="store_true",
        help="계층화 분할 비활성화",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="랜덤 시드",
    )
    parser.add_argument(
        "--save-tokens",
        action="store_true",
        help="토큰 정보 저장",
    )

    args = parser.parse_args()

    # 경로 설정
    script_dir = Path(__file__).parent.parent.parent.parent
    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = (script_dir / input_path).resolve()

    model_path = Path(args.model_path)
    if not model_path.is_absolute():
        model_path = (script_dir / model_path).resolve()

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = (script_dir / output_dir).resolve()

    # 한글 경로 인코딩 문제 해결
    if not input_path.exists():
        # 디렉토리에서 파일 찾기
        parent_dir = input_path.parent
        if parent_dir.exists():
            matching_files = list(parent_dir.glob("*.sft*.jsonl"))
            if len(matching_files) == 1:
                print(f"[INFO] 인코딩 문제로 인해 파일을 자동으로 찾았습니다: {matching_files[0].name}")
                input_path = matching_files[0]
            elif len(matching_files) > 1:
                # "한국우편사업진흥원" 포함 파일 찾기
                korean_files = [f for f in matching_files if "한국우편사업진흥원" in f.name or "refined" in f.name]
                if korean_files:
                    print(f"[INFO] 파일을 자동으로 찾았습니다: {korean_files[0].name}")
                    input_path = korean_files[0]

    if not input_path.exists():
        print(f"[ERROR] 파일을 찾을 수 없습니다: {input_path}")
        exit(1)

    if not model_path.exists():
        print(f"[ERROR] 모델 경로를 찾을 수 없습니다: {model_path}")
        exit(1)

    process_dataset(
        input_path=input_path,
        model_path=model_path,
        output_dir=output_dir,
        refine=not args.no_refine,
        remove_duplicates=True,
        max_sequence_length=args.max_sequence_length,
        train_ratio=args.train_ratio,
        stratify_by_action=not args.no_stratify,
        random_seed=args.random_seed,
        save_tokens=args.save_tokens,
    )

