"""Admin 도메인 서비스 실행 모듈.

이 파일을 실행하면 admin 도메인의 모든 서비스가 시작됩니다.
"""

import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# 프로젝트 루트를 Python path에 추가
project_root = Path(__file__).parent.parent.parent.parent.resolve()
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from api.app.core.config import settings
from api.app.core.deps import (
    get_llm,
    get_vectorstore,
    reset_llm,
    reset_vectorstore,
    set_qlora_service,
    reset_qlora_service,
)
from api.app.services.rag import QLoRAService

# Admin 도메인 라우터 import
from api.app.domain.admin.orchestrator.chat import router as chat_router
from api.app.domain.admin.orchestrator.mcp_router import router as mcp_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """애플리케이션 생명주기 관리.

    시작 시 벡터스토어/LLM 초기화, 종료 시 정리.
    """
    # 시작 시
    print(f"🚀 Admin Domain Service v{settings.APP_VERSION} 시작...")
    print(f"📦 LLM Provider: {settings.LLM_PROVIDER}")

    # 설정 검증 (경로가 없으면 경고만 표시하고 계속 진행)
    try:
        settings.validate_config()
    except ValueError as e:
        # 로컬 모델 경로가 없으면 artifacts 폴더 확인
        if "로컬 모델 경로가 존재하지 않습니다" in str(e):
            current_dir = Path(__file__).parent.parent.parent.parent.parent.resolve()
            artifacts_path = current_dir / "artifacts" / "base_models" / "exaone-3.5-2.4b-instruct"

            if artifacts_path.exists():
                print(f"⚠️  기본 모델 경로가 없지만 artifacts 폴더에서 모델을 찾았습니다.")
                print(f"   경로: {artifacts_path}")
                # 환경변수로 경로 업데이트 (다음 초기화에 반영)
                import os
                os.environ["LOCAL_MODEL_PATH"] = str(artifacts_path)
            else:
                print(f"⚠️  {e}")
                print(f"⚠️  artifacts 폴더도 찾을 수 없습니다: {artifacts_path}")
                print("⚠️  로컬 모델 기능은 사용할 수 없지만 서버는 계속 실행됩니다.")
        else:
            print(f"⚠️  설정 검증 경고: {e}")
            print("⚠️  서버는 계속 실행되지만 일부 기능이 제한될 수 있습니다.")

    # 벡터스토어 초기화 (미리 로드)
    try:
        get_vectorstore()
        print("✅ 벡터스토어 초기화 완료")
    except Exception as e:
        print(f"⚠️  벡터스토어 초기화 실패: {e}")

    # LLM 초기화 (미리 로드)
    try:
        get_llm()
        print("✅ LLM 초기화 완료")
    except Exception as e:
        print(f"⚠️  LLM 초기화 실패: {e}")

    # QLoRA 서비스 초기화 (로컬 모델 사용 시에만)
    if settings.is_local_llm:
        # 모델 경로 재확인 (artifacts 폴더 포함)
        model_path = Path(settings.LOCAL_MODEL_PATH)
        if not model_path.exists():
            current_dir = Path(__file__).parent.parent.parent.parent.parent.resolve()
            artifacts_path = current_dir / "artifacts" / "base_models" / "exaone-3.5-2.4b-instruct"
            if artifacts_path.exists():
                model_path = artifacts_path
                print(f"ℹ️  artifacts 폴더의 모델 경로 사용: {model_path}")
            else:
                model_path = None

        if model_path and model_path.exists():
            try:
                print("🔄 QLoRA 서비스 초기화 중...", flush=True)
                qlora_service = QLoRAService(
                    model_path=str(model_path),
                    adapter_path=None,
                    device=settings.LOCAL_MODEL_DEVICE,
                )
                # 모델 로드 (출력이 나오도록)
                qlora_service._load_model()
                set_qlora_service(qlora_service)
                print("✅ QLoRA 서비스 초기화 완료", flush=True)
            except Exception as e:
                print(f"⚠️  QLoRA 서비스 초기화 실패: {e}", flush=True)
                print("   QLoRA 기능은 사용할 수 없습니다.", flush=True)
                set_qlora_service(None)
        else:
            print("⚠️  로컬 모델 경로를 찾을 수 없어 QLoRA 서비스를 건너뜁니다.", flush=True)
            set_qlora_service(None)
    else:
        print("ℹ️  QLoRA 서비스는 로컬 모델 사용 시에만 사용 가능합니다.", flush=True)
        set_qlora_service(None)

    # MCP 라우터 서비스 초기화 (KoELECTRA + EXAONE)
    try:
        print("🔄 MCP 라우터 서비스 초기화 중...", flush=True)
        from api.app.domain.admin.orchestrator.mcp_router import initialize_services
        from api.app.services.verdict_agent.graph import get_graph
        initialize_services()
        get_graph()  # 그래프 미리 컴파일
        print("✅ MCP 라우터 서비스 초기화 완료", flush=True)
    except Exception as e:
        print(f"⚠️  MCP 라우터 서비스 초기화 실패: {e}", flush=True)
        print("   MCP 기능은 사용할 수 없습니다.", flush=True)

    yield

    # 종료 시
    print("👋 Admin Domain Service를 종료합니다...")
    reset_qlora_service()
    reset_llm()
    reset_vectorstore()


def create_app() -> FastAPI:
    """Admin 도메인 FastAPI 애플리케이션 생성.

    Returns:
        구성된 FastAPI 인스턴스
    """
    app = FastAPI(
        title="Admin Domain Service",
        version=settings.APP_VERSION,
        description="Admin 도메인 전용 API 서버",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # CORS 미들웨어 설정
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Admin 도메인 라우터 등록
    app.include_router(chat_router)
    app.include_router(mcp_router)

    # 루트 엔드포인트
    @app.get("/", tags=["root"])
    def root():
        """루트 엔드포인트."""
        return {
            "message": "Admin Domain Service",
            "version": settings.APP_VERSION,
            "status": "running",
            "domain": "admin",
            "llm_provider": settings.LLM_PROVIDER,
            "docs": "/docs",
            "endpoints": {
                "chat": "/api/chat",
                "mcp": "/api/mcp",
            },
        }

    # Health check 엔드포인트
    @app.get("/health", tags=["health"])
    def health_check():
        """헬스체크 엔드포인트."""
        return {
            "status": "healthy",
            "domain": "admin",
            "services": {
                "chat": "active",
                "mcp": "active",
            },
        }

    return app


def main():
    """Admin 도메인 서비스 실행.

    uvicorn으로 서버를 시작합니다.
    """
    import uvicorn

    # reload 모드를 사용하려면 import string을 사용해야 함
    # 하지만 직접 실행 시에는 reload=False 또는 app 객체를 전달
    uvicorn.run(
        "api.app.domain.admin.main:create_app",
        factory=True,
        host="0.0.0.0",
        port=8000,
        reload=True,  # 개발 모드에서 자동 리로드
        log_level="info",
    )


if __name__ == "__main__":
    main()
