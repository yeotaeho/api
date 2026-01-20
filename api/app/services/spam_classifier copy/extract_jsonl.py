"""CSV 및 JSON 파일을 JSONL 형식으로 변환하는 유틸리티 모듈."""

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


def convert_json_to_jsonl(
    json_path: Path, jsonl_path: Path | None = None, encoding: str = "utf-8"
) -> Path:
    """JSON 파일을 JSONL 형식으로 변환합니다.

    JSON 파일의 'data' 배열에 있는 각 항목을 하나의 JSONL 라인으로 변환합니다.

    Args:
        json_path: 변환할 JSON 파일 경로
        jsonl_path: 출력할 JSONL 파일 경로 (None이면 자동 생성)
        encoding: 파일 인코딩 (기본값: utf-8)

    Returns:
        생성된 JSONL 파일 경로

    Raises:
        FileNotFoundError: JSON 파일이 존재하지 않을 때
        ValueError: JSON 파일이 비어있거나 잘못된 형식일 때
        KeyError: 'data' 키가 없을 때
    """
    if not json_path.exists():
        raise FileNotFoundError(f"JSON 파일을 찾을 수 없습니다: {json_path}")

    # 출력 파일 경로 자동 생성
    if jsonl_path is None:
        jsonl_path = json_path.with_suffix(".jsonl")

    print(f"📄 JSON 파일 읽기: {json_path}")

    with open(json_path, "r", encoding=encoding) as json_file:
        data = json.load(json_file)

    # 'data' 배열 확인
    if "data" not in data:
        raise ValueError(f"JSON 파일에 'data' 키가 없습니다: {json_path}")

    data_list = data["data"]
    if not isinstance(data_list, list):
        raise ValueError(f"'data'가 배열이 아닙니다: {json_path}")

    # JSONL 파일 쓰기
    row_count = 0
    with open(jsonl_path, "w", encoding=encoding) as jsonl_file:
        for item in data_list:
            # 각 항목을 JSONL 형식으로 쓰기
            jsonl_file.write(json.dumps(item, ensure_ascii=False) + "\n")
            row_count += 1

    print(f"✅ 변환 완료: {row_count:,}줄 → {jsonl_path}")
    return jsonl_path


def convert_all_json_in_directory(
    data_dir: Path, output_dir: Path | None = None, encoding: str = "utf-8"
) -> Path:
    """지정된 디렉토리의 모든 JSON 파일을 하나의 JSONL 파일로 변환합니다.

    Args:
        data_dir: JSON 파일이 있는 디렉토리 경로
        output_dir: 출력 JSONL 파일을 저장할 디렉토리 (None이면 data_dir 사용)
        encoding: 파일 인코딩 (기본값: utf-8)

    Returns:
        생성된 JSONL 파일 경로

    Raises:
        FileNotFoundError: 디렉토리가 존재하지 않을 때
    """
    if not data_dir.exists():
        raise FileNotFoundError(f"디렉토리를 찾을 수 없습니다: {data_dir}")

    json_files = sorted(data_dir.glob("*.json"))
    if not json_files:
        print(f"⚠️  JSON 파일을 찾을 수 없습니다: {data_dir}")
        raise ValueError(f"JSON 파일이 없습니다: {data_dir}")

    # 출력 디렉토리 설정
    if output_dir is None:
        output_dir = data_dir.parent

    # 출력 파일명: 디렉토리명.jsonl
    output_filename = f"{data_dir.name}.jsonl"
    jsonl_path = output_dir / output_filename

    print(f"📂 소스 디렉토리: {data_dir}")
    print(f"💾 출력 파일: {jsonl_path}")
    print(f"📊 총 {len(json_files)}개 JSON 파일 발견\n")

    total_rows = 0
    with open(jsonl_path, "w", encoding=encoding) as jsonl_file:
        for idx, json_file in enumerate(json_files, 1):
            try:
                with open(json_file, "r", encoding=encoding) as f:
                    data = json.load(f)

                if "data" not in data:
                    print(f"⚠️  'data' 키 없음: {json_file.name}")
                    continue

                data_list = data["data"]
                if not isinstance(data_list, list):
                    print(f"⚠️  'data'가 배열이 아님: {json_file.name}")
                    continue

                # 각 항목을 JSONL 파일에 추가
                for item in data_list:
                    jsonl_file.write(json.dumps(item, ensure_ascii=False) + "\n")
                    total_rows += 1

                # 진행 상황 출력 (10개 파일마다)
                if idx % 10 == 0:
                    print(f"   처리 중... {idx}/{len(json_files)} 파일, {total_rows:,}줄")

            except json.JSONDecodeError as e:
                print(f"❌ JSON 파싱 오류 ({json_file.name}): {e}")
            except Exception as e:
                print(f"❌ 처리 오류 ({json_file.name}): {e}")

    print(f"\n✅ 변환 완료: {total_rows:,}줄 → {jsonl_path}")
    return jsonl_path


def convert_training_and_validation(
    base_dir: Path, encoding: str = "utf-8"
) -> dict[str, Path]:
    """Training과 Validation label 폴더의 JSON 파일들을 JSONL로 변환합니다.

    Args:
        base_dir: data/data 디렉토리 경로
        encoding: 파일 인코딩 (기본값: utf-8)

    Returns:
        변환된 JSONL 파일 경로 딕셔너리 (키: 'training', 'validation')

    Raises:
        FileNotFoundError: 필요한 디렉토리가 존재하지 않을 때
    """
    training_dir = base_dir / "Training"
    validation_dir = base_dir / "Validation label"

    if not training_dir.exists():
        raise FileNotFoundError(f"Training 디렉토리를 찾을 수 없습니다: {training_dir}")
    if not validation_dir.exists():
        raise FileNotFoundError(
            f"Validation label 디렉토리를 찾을 수 없습니다: {validation_dir}"
        )

    results = {}

    print("=" * 60)
    print("🔄 Training 데이터 변환 시작...")
    print("=" * 60)
    training_jsonl = convert_all_json_in_directory(training_dir, encoding=encoding)
    results["training"] = training_jsonl

    print("\n" + "=" * 60)
    print("🔄 Validation 데이터 변환 시작...")
    print("=" * 60)
    validation_jsonl = convert_all_json_in_directory(
        validation_dir, encoding=encoding
    )
    results["validation"] = validation_jsonl

    return results


if __name__ == "__main__":
    # 스크립트 실행 시 Training과 Validation label의 JSON 파일을 JSONL로 변환
    script_dir = Path(__file__).parent.parent.parent
    data_dir = script_dir / "data" / "data"

    print(f"📂 데이터 디렉토리: {data_dir}\n")

    try:
        results = convert_training_and_validation(data_dir)
        print(f"\n{'='*60}")
        print("✅ 변환 완료 요약")
        print(f"{'='*60}")
        print(f"📄 Training JSONL: {results['training']}")
        print(f"📄 Validation JSONL: {results['validation']}")
    except Exception as e:
        print(f"❌ 오류 발생: {e}")
        raise


