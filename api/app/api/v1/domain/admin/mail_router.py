from fastapi import APIRouter, HTTPException

from api.app.domain.admin.models.email_model import EmailRequest
from api.app.services.verdict_agent.graph import (
    EmailAnalysisResponse,
    EmailInput,
    get_exaone_analyzer,
    get_graph,
    initialize_exaone,
)

# KoELECTRA 게이트웨이 import
from api.app.routers.mcp_router import koelectra_gateway, initialize_services

mail_router = APIRouter(
    prefix="/api/v1/admin/mail",
    tags=["mail"],
)


def _convert_email_request_to_input(email: EmailRequest) -> EmailInput:
    """EmailRequest를 EmailInput으로 변환.

    Args:
        email: EmailRequest 인스턴스

    Returns:
        EmailInput 인스턴스
    """
    return EmailInput(
        subject=email.subject,
        body=email.body,
        sender=email.sender or (email.from_ if email.from_ else None),
        attachments=email.attachments or [],
        received_at=email.received_at,
    )


@mail_router.post("/send")
async def send_mail(email: EmailRequest) -> dict:
    """이메일 발송 엔드포인트.

    Args:
        email: 이메일 요청 데이터

    Returns:
        발송 결과

    Raises:
        HTTPException: 필수 필드 누락 또는 발송 실패 시
    """
    # 발송 시 필수 필드 확인
    if not email.to:
        raise HTTPException(
            status_code=400,
            detail="수신자 이메일 주소(to)는 필수입니다.",
        )

    # TODO: 실제 이메일 발송 로직 구현
    # 현재는 스텁 구현
    return {
        "status": "sent",
        "message": "이메일이 발송되었습니다.",
        "to": email.to,
        "subject": email.subject,
    }


@mail_router.post("/spam-filter", response_model=EmailAnalysisResponse)
async def spam_mail_filter(email: EmailRequest) -> EmailAnalysisResponse:
    """이메일 스팸 필터링 엔드포인트.

    KoELECTRA 게이트웨이를 통해 스팸 여부를 판별하고,
    필요시 EXAONE으로 라우팅하여 상세 분석을 수행합니다.

    Args:
        email: 이메일 요청 데이터

    Returns:
        이메일 분석 결과

    Raises:
        HTTPException: 서비스 초기화 실패 또는 분석 오류 시
    """
    # 서비스 초기화 확인
    if koelectra_gateway is None or get_exaone_analyzer() is None:
        initialize_services()
        if koelectra_gateway is None or get_exaone_analyzer() is None:
            raise HTTPException(
                status_code=503,
                detail="스팸 분석 서비스가 초기화되지 않았습니다.",
            )

    try:
        # EmailRequest를 EmailInput으로 변환
        email_input = _convert_email_request_to_input(email)

        # 1. KoELECTRA 게이트웨이로 스팸 판별
        if koelectra_gateway is None:
            raise HTTPException(
                status_code=503,
                detail="KoELECTRA 게이트웨이가 초기화되지 않았습니다.",
            )

        classification = koelectra_gateway.classify_email(email_input)

        # 2. LangGraph로 라우팅 및 EXAONE 분석
        graph = get_graph()
        from api.app.services.verdict_agent.graph import VerdictAgentState

        initial_state: VerdictAgentState = {
            "email_input": email_input,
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

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"이메일 분석 중 오류 발생: {str(e)}")
