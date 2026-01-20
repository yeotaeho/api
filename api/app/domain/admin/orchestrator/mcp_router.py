"""KoELECTRA 게이트웨이 서비스.

이메일을 스팸/정상으로 빠르게 판별하는 게이트웨이 역할.
판별 결과는 verdict_agent/graph.py의 LangGraph로 전달됩니다.
"""

from pathlib import Path
from typing import Any, Optional

import torch
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from api.app.core.config import settings
from api.app.services.verdict_agent.graph import (
    EmailAnalysisResponse,
    EmailInput,
    SpamClassificationResult,
    VerdictAgentState,
    get_graph,
    initialize_exaone,
)

# KoELECTRA 모델 로딩 (폴더명에 공백이 있어서 동적 import 사용)
import sys
import importlib.util

router_dir = Path(__file__).parent.resolve()
# 올바른 경로: api/app/services/spam_classifier copy/load_model.py
# router_dir: api/app/domain/admin/orchestrator
# router_dir.parent.parent.parent: api/app
api_root = router_dir.parent.parent.parent
load_model_path = api_root / "services" / "spam_classifier copy" / "load_model.py"

load_korean_model_fp16 = None
if load_model_path.exists():
    try:
        # sys.path에 모듈 디렉토리 추가
        module_dir = str(load_model_path.parent)
        if module_dir not in sys.path:
            sys.path.insert(0, module_dir)

        spec = importlib.util.spec_from_file_location("korean_load_model", load_model_path)
        if spec and spec.loader:
            load_model_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(load_model_module)
            load_korean_model_fp16 = getattr(load_model_module, "load_korean_model_fp16", None)
            if load_korean_model_fp16:
                print(f"[OK] KoELECTRA 모델 로딩 함수를 성공적으로 가져왔습니다.")
            else:
                print(f"[WARNING] load_korean_model_fp16 함수를 찾을 수 없습니다.")
        else:
            print(f"[WARNING] load_model 모듈 스펙을 생성할 수 없습니다: {load_model_path}")
    except Exception as e:
        import traceback
        print(f"[WARNING] KoELECTRA 모델 로딩 모듈 import 실패: {e}")
        print(f"[DEBUG] 상세 에러:\n{traceback.format_exc()}")
else:
    print(f"[WARNING] KoELECTRA 모델 로딩 모듈 경로를 찾을 수 없습니다: {load_model_path}")

router = APIRouter(prefix="/api/mcp", tags=["mcp"])


# ==================== KoELECTRA 게이트웨이 서비스 ====================

class KoELECTRAGateway:
    """KoELECTRA 게이트웨이 서비스.

    이메일을 스팸/정상으로 빠르게 판별하는 게이트웨이 역할.
    """

    def __init__(self, model_path: Optional[Path] = None, adapter_path: Optional[Path] = None, device: str = "cuda"):
        """KoELECTRA 게이트웨이 초기화.

        Args:
            model_path: KoELECTRA 기본 모델 경로 (None이면 기본 경로 사용)
            adapter_path: LoRA 어댑터 경로 (None이면 기본 모델만 사용)
            device: 실행 장치 (cuda 또는 cpu)
        """
        if load_korean_model_fp16 is None:
            raise ImportError("KoELECTRA 모델 로딩 함수를 사용할 수 없습니다.")

        self.device = device
        self.model = None
        self.tokenizer = None

        # 모델 경로 설정
        if model_path:
            self.model_path = Path(model_path).resolve()
        else:
            # 프로젝트 루트 찾기
            router_dir = Path(__file__).parent.resolve()
            # orchestrator -> admin -> domain -> app -> api -> langchain (5단계 위 = 프로젝트 루트)
            langchain_root = router_dir.parent.parent.parent.parent.parent

            # 기본 경로: api/model_weights/ko
            api_root = router_dir.parent.parent.parent.parent  # api 디렉토리
            default_path = (api_root / "model_weights" / "ko").resolve()

            # 기본 경로가 없으면 artifacts 폴더 확인
            if default_path.exists():
                self.model_path = default_path
            else:
                # artifacts/model_weights/ko 또는 artifacts/base_models/exaone-3.5-2.4b-instruct/ko 확인
                artifacts_ko_path = langchain_root / "artifacts" / "model_weights" / "ko"
                artifacts_exaone_ko_path = langchain_root / "artifacts" / "base_models" / "exaone-3.5-2.4b-instruct" / "ko"

                if artifacts_ko_path.exists():
                    self.model_path = artifacts_ko_path
                    print(f"[INFO] artifacts 폴더에서 KoELECTRA 모델 경로를 찾았습니다: {self.model_path}")
                elif artifacts_exaone_ko_path.exists():
                    self.model_path = artifacts_exaone_ko_path
                    print(f"[INFO] artifacts 폴더에서 KoELECTRA 모델 경로를 찾았습니다: {self.model_path}")
                else:
                    self.model_path = default_path

        # 어댑터 경로 설정 (KoELECTRA용: outputs/lora_adapter/final)
        if adapter_path:
            self.adapter_path = Path(adapter_path).resolve()
        else:
            # 기본 어댑터 경로 찾기
            router_dir = Path(__file__).parent.resolve()
            # orchestrator -> admin -> domain -> app -> api -> langchain (5단계 위 = 프로젝트 루트)
            langchain_root = router_dir.parent.parent.parent.parent.parent

            # 1순위: artifacts/lora_adapters/final/outputs_final
            artifacts_adapter_path = langchain_root / "artifacts" / "lora_adapters" / "final" / "outputs_final"

            # 2순위: outputs/lora_adapter/final (기존 경로)
            default_adapter_path = langchain_root / "outputs" / "lora_adapter" / "final"

            if artifacts_adapter_path.exists():
                self.adapter_path = artifacts_adapter_path
                print(f"[INFO] artifacts 폴더에서 KoELECTRA 어댑터 경로를 찾았습니다: {self.adapter_path}")
            else:
                self.adapter_path = default_adapter_path

        print(f"[DEBUG] KoELECTRA 모델 경로: {self.model_path}")
        if self.adapter_path and self.adapter_path.exists():
            print(f"[DEBUG] KoELECTRA LoRA 어댑터 경로: {self.adapter_path}")
        else:
            print(f"[DEBUG] LoRA 어댑터 경로를 찾을 수 없습니다: {self.adapter_path}")
            self.adapter_path = None
        self._load_model()

    def _load_model(self) -> None:
        """KoELECTRA 모델 로드."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"KoELECTRA 모델 경로를 찾을 수 없습니다: {self.model_path}")

        print(f"[INFO] KoELECTRA 게이트웨이 모델 로딩 중: {self.model_path}")
        self.model, self.tokenizer = load_korean_model_fp16(
            model_path=self.model_path,
            device=self.device,
            trust_remote_code=False,
            adapter_path=self.adapter_path,
        )
        self.model.eval()
        print("[OK] KoELECTRA 게이트웨이 모델 로드 완료")

    def classify_email(self, email: EmailInput) -> SpamClassificationResult:
        """이메일을 스팸/정상으로 분류.

        Args:
            email: 이메일 입력 데이터

        Returns:
            스팸 분류 결과
        """
        # 이메일 텍스트 구성
        text_parts = []
        if email.subject:
            text_parts.append(f"제목: {email.subject}")
        if email.body:
            text_parts.append(f"본문: {email.body[:500]}")  # 본문은 500자로 제한
        if email.attachments:
            text_parts.append(f"첨부파일: {', '.join(email.attachments)}")

        text = "\n".join(text_parts)

        # 토크나이징
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )

        if self.device == "cuda" and torch.cuda.is_available():
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            self.model = self.model.to(self.device)

        # 추론
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)

        # 결과 해석: [BLOCK(스팸), ALLOW(정상)]
        spam_prob = probs[0][0].item()  # BLOCK 확률
        allow_prob = probs[0][1].item()  # ALLOW 확률

        is_spam = spam_prob > 0.5
        confidence = max(spam_prob, allow_prob)

        reason = f"KoELECTRA 판별: 스팸 확률 {spam_prob:.2%}, 정상 확률 {allow_prob:.2%}"

        return SpamClassificationResult(
            is_spam=is_spam,
            confidence=confidence,
            reason=reason,
        )


# ==================== 전역 서비스 인스턴스 ====================

koelectra_gateway: Optional["KoELECTRAGateway"] = None


def initialize_services() -> None:
    """KoELECTRA 게이트웨이 초기화 (애플리케이션 시작 시 호출)."""
    global koelectra_gateway

    if koelectra_gateway is None:
        try:
            koelectra_gateway = KoELECTRAGateway(
                device="cuda" if torch.cuda.is_available() else "cpu"
            )
        except Exception as e:
            print(f"[WARNING] KoELECTRA 게이트웨이 초기화 실패: {e}")

    # EXAONE 에이전트 초기화
    initialize_exaone()


# ==================== FastAPI 라우터 ====================

@router.post("/analyze", response_model=EmailAnalysisResponse)
async def analyze_email(email: EmailInput) -> EmailAnalysisResponse:
    """이메일 스팸 분석 엔드포인트.

    KoELECTRA 게이트웨이를 통해 스팸 여부를 판별하고,
    필요시 EXAONE으로 라우팅하여 상세 분석을 수행합니다.

    Args:
        email: 이메일 입력 데이터

    Returns:
        이메일 분석 결과

    Raises:
        HTTPException: 서비스 초기화 실패 또는 분석 오류 시
    """
    # 서비스 초기화 확인
    from api.app.services.verdict_agent.graph import get_exaone_analyzer

    if koelectra_gateway is None or get_exaone_analyzer() is None:
        initialize_services()
        if koelectra_gateway is None or get_exaone_analyzer() is None:
            raise HTTPException(
                status_code=503,
                detail="스팸 분석 서비스가 초기화되지 않았습니다.",
            )

    try:
        # 1. KoELECTRA 게이트웨이로 스팸 판별
        if koelectra_gateway is None:
            raise HTTPException(
                status_code=503,
                detail="KoELECTRA 게이트웨이가 초기화되지 않았습니다.",
            )

        classification = koelectra_gateway.classify_email(email)

        # 2. LangGraph로 라우팅 및 EXAONE 분석
        graph = get_graph()
        initial_state: VerdictAgentState = {
            "email_input": email,
            "koelectra_result": classification,
            "exaone_analysis": None,
            "final_response": None,
            "route": None,
        }

        # 그래프 실행
        final_state = await graph.ainvoke(initial_state)

        # 응답 반환
        response = final_state.get("final_response")
        if response is None:
            raise HTTPException(status_code=500, detail="응답 생성에 실패했습니다.")

        return response

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"이메일 분석 중 오류 발생: {str(e)}")


@router.get("/health")
async def health_check() -> dict[str, Any]:
    """MCP 서비스 헬스체크.

    Returns:
        서비스 상태 정보
    """
    from api.app.services.verdict_agent.graph import get_exaone_analyzer

    return {
        "status": "healthy",
        "koelectra_loaded": koelectra_gateway is not None,
        "exaone_loaded": get_exaone_analyzer() is not None,
    }
