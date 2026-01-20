"""스팸메일 판단 시스템 전용 실행 스크립트.

KoELECTRA 게이트웨이 + EXAONE 분석만 초기화하여 빠르게 실행합니다.
"""

import os
import sys
from pathlib import Path

# 현재 디렉토리를 Python 경로에 추가
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import uvicorn

from app.routers import mcp_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """스팸메일 판단 시스템 생명주기 관리."""
    print("🚀 스팸메일 판단 시스템 시작...")

    # MCP 라우터 서비스 초기화 (KoELECTRA + EXAONE)
    try:
        print("🔄 MCP 라우터 서비스 초기화 중...", flush=True)
        from app.routers.mcp_router import initialize_services
        from app.services.verdict_agent.graph import get_graph
        initialize_services()
        get_graph()  # 그래프 미리 컴파일
        print("✅ MCP 라우터 서비스 초기화 완료", flush=True)
    except Exception as e:
        print(f"⚠️ MCP 라우터 서비스 초기화 실패: {e}", flush=True)
        print("   스팸 분석 기능이 동작하지 않을 수 있습니다.", flush=True)

    yield

    # 종료 시
    print("👋 서버를 종료합니다...")


def create_spam_app() -> FastAPI:
    """스팸메일 판단 전용 FastAPI 애플리케이션."""
    app = FastAPI(
        title="스팸메일 판단 시스템",
        version="1.0.0",
        description="KoELECTRA 게이트웨이 + EXAONE 분석 API",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # CORS 미들웨어 설정
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # 개발용, 프로덕션에서는 제한 필요
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # MCP 라우터만 등록
    app.include_router(mcp_router)

    # 루트 엔드포인트
    @app.get("/", tags=["root"])
    def root():
        return {
            "message": "스팸메일 판단 시스템",
            "version": "1.0.0",
            "status": "running",
            "endpoints": {
                "analyze": "/api/mcp/analyze",
                "health": "/api/mcp/health",
                "docs": "/docs",
            },
        }

    return app


# 애플리케이션 인스턴스 (uvicorn reload를 위해 모듈 레벨에 필요)
app = create_spam_app()


if __name__ == "__main__":
    print("📧 스팸메일 판단 시스템")
    print("=" * 60)
    print("API 엔드포인트:")
    print("  - POST /api/mcp/analyze  : 이메일 스팸 분석")
    print("  - GET  /api/mcp/health   : 서비스 상태 확인")
    print("  - GET  /docs              : API 문서")
    print("=" * 60)
    print()

    # reload 모드를 사용하려면 import string 사용
    uvicorn.run(
        "run_spam:app",  # import string 형식으로 전달
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
