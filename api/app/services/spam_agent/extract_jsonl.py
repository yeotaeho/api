"""CSV 파일을 JSONL 형식으로 변환하는 유틸리티 모듈."""

import csv
import json
from pathlib import Path
from typing import Any


def convert_csv_to_jsonl(
    csv_path: Path, jsonl_path: Path | None = None, encoding: str = "utf-8"
) -> Path:
    """CSV 파일을 JSONL 형식으로 변환합니다.

    Args:
        csv_path: 변환할 CSV 파일 경로
        jsonl_path: 출력할 JSONL 파일 경로 (None이면 자동 생성)
        encoding: 파일 인코딩 (기본값: utf-8)

    Returns:
        생성된 JSONL 파일 경로

    Raises:
        FileNotFoundError: CSV 파일이 존재하지 않을 때
        ValueError: CSV 파일이 비어있거나 잘못된 형식일 때
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV 파일을 찾을 수 없습니다: {csv_path}")

    # 출력 파일 경로 자동 생성
    if jsonl_path is None:
        jsonl_path = csv_path.with_suffix(".jsonl")

    print(f"📄 CSV 파일 읽기: {csv_path}")
    print(f"💾 JSONL 파일 저장: {jsonl_path}")

    row_count = 0
    with open(csv_path, "r", encoding=encoding, newline="") as csv_file:
        # CSV 리더 생성
        reader = csv.DictReader(csv_file)

        # JSONL 파일 쓰기
        with open(jsonl_path, "w", encoding=encoding) as jsonl_file:
            for row in reader:
                # 빈 값 제거 (선택사항)
                cleaned_row = {k: v for k, v in row.items() if v}

                # JSONL 형식으로 쓰기 (각 줄이 하나의 JSON 객체)
                jsonl_file.write(json.dumps(cleaned_row, ensure_ascii=False) + "\n")
                row_count += 1

                # 진행 상황 출력 (10,000줄마다)
                if row_count % 10000 == 0:
                    print(f"   처리 중... {row_count:,}줄")

    print(f"✅ 변환 완료: {row_count:,}줄 → {jsonl_path}")
    return jsonl_path


def convert_all_csv_in_directory(
    data_dir: Path, encoding: str = "utf-8"
) -> list[Path]:
    """지정된 디렉토리의 모든 CSV 파일을 JSONL로 변환합니다.

    Args:
        data_dir: CSV 파일이 있는 디렉토리 경로
        encoding: 파일 인코딩 (기본값: utf-8)

    Returns:
        생성된 JSONL 파일 경로 리스트
    """
    if not data_dir.exists():
        raise FileNotFoundError(f"디렉토리를 찾을 수 없습니다: {data_dir}")

    csv_files = list(data_dir.glob("*.csv"))
    if not csv_files:
        print(f"⚠️  CSV 파일을 찾을 수 없습니다: {data_dir}")
        return []

    jsonl_files = []
    for csv_file in csv_files:
        print(f"\n{'='*60}")
        try:
            jsonl_path = convert_csv_to_jsonl(csv_file, encoding=encoding)
            jsonl_files.append(jsonl_path)
        except Exception as e:
            print(f"❌ 변환 실패 ({csv_file.name}): {e}")

    return jsonl_files


if __name__ == "__main__":
    # 스크립트 실행 시 data 디렉토리의 모든 CSV 파일 변환
    script_dir = Path(__file__).parent.parent
    data_dir = script_dir / "data" / "data"

    print(f"📂 데이터 디렉토리: {data_dir}")
    print(f"🔄 CSV → JSONL 변환 시작...\n")

    try:
        jsonl_files = convert_all_csv_in_directory(data_dir)
        print(f"\n{'='*60}")
        print(f"✅ 총 {len(jsonl_files)}개 파일 변환 완료")
        for jsonl_file in jsonl_files:
            print(f"   - {jsonl_file.name}")
    except Exception as e:
        print(f"❌ 오류 발생: {e}")
        raise


