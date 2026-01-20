"""LangGraph 상태 관리 및 EXAONE 스팸 판독기.

KoELECTRA 게이트웨이 결과를 받아 EXAONE으로 라우팅하거나 직접 응답하는 LangGraph 정의.
"""

import os
from pathlib import Path
from typing import Any, Literal, Optional, TypedDict

from fastapi import HTTPException
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

# EXAONE 로컬 모델 로딩
try:
    import torch
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
        EXAONE_LOCAL_AVAILABLE = True
    except ImportError as e:
        print(f"[INFO] transformers import 실패: {e}")
        EXAONE_LOCAL_AVAILABLE = False
except ImportError:
    EXAONE_LOCAL_AVAILABLE = False

# LangChain HuggingFace Pipeline (로컬 모델용)
try:
    from langchain_huggingface import HuggingFacePipeline
    HUGGINGFACE_PIPELINE_AVAILABLE = True
except ImportError:
    try:
        from langchain_community.llms import HuggingFacePipeline
        HUGGINGFACE_PIPELINE_AVAILABLE = True
    except ImportError:
        HUGGINGFACE_PIPELINE_AVAILABLE = False

# EXAONE API 모델 초기화 (대체용)
try:
    from langchain.chat_models import init_chat_model
except ImportError:
    try:
        from langchain_v1.chat_models import init_chat_model
    except ImportError:
        init_chat_model = None

# Agent 관련 import (선택적)
try:
    from langchain.agents import create_openai_functions_agent, AgentExecutor
    from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
    AGENT_AVAILABLE = True
except ImportError:
    try:
        from langchain_v1.agents import create_openai_functions_agent, AgentExecutor
        from langchain_v1.prompts import ChatPromptTemplate, MessagesPlaceholder
        AGENT_AVAILABLE = True
    except ImportError:
        # Fallback: Agent 기능 없이 사용
        create_openai_functions_agent = None
        AgentExecutor = None
        ChatPromptTemplate = None
        MessagesPlaceholder = None
        AGENT_AVAILABLE = False


# ==================== 데이터 모델 ====================

class EmailInput(BaseModel):
    """이메일 입력 데이터 모델."""

    subject: str = Field(..., description="이메일 제목")
    body: Optional[str] = Field(None, description="이메일 본문")
    sender: Optional[str] = Field(None, description="발신자")
    attachments: Optional[list[str]] = Field(default_factory=list, description="첨부파일 목록")
    received_at: Optional[str] = Field(None, description="수신 시간")


class SpamClassificationResult(BaseModel):
    """스팸 분류 결과 모델."""

    is_spam: bool = Field(..., description="스팸 여부")
    confidence: float = Field(..., ge=0.0, le=1.0, description="신뢰도 (0.0-1.0)")
    reason: Optional[str] = Field(None, description="판별 이유")


class EmailAnalysisResponse(BaseModel):
    """이메일 분석 응답 모델."""

    classification: SpamClassificationResult = Field(..., description="KoELECTRA 분류 결과")
    detailed_analysis: Optional[str] = Field(None, description="EXAONE 상세 분석 (스팸 의심 시)")
    route_taken: Literal["direct_response", "exaone_analysis"] = Field(
        ..., description="사용된 라우팅 경로"
    )


# ==================== LangGraph State ====================

class VerdictAgentState(TypedDict):
    """LangGraph 상태 정의.

    KoELECTRA 게이트웨이 결과를 받아 EXAONE 분석 또는 직접 응답으로 라우팅.
    """

    email_input: EmailInput
    koelectra_result: Optional[SpamClassificationResult]
    exaone_analysis: Optional[str]
    final_response: Optional[EmailAnalysisResponse]
    route: Literal["direct_response", "exaone_analysis", None]


# ==================== Tool 정의 ====================

@tool
def analyze_email_content(email_subject: str, email_body: str) -> str:
    """이메일 제목과 본문을 분석하여 스팸 의심 요소를 찾는 도구.

    Args:
        email_subject: 이메일 제목
        email_body: 이메일 본문

    Returns:
        분석 결과 문자열
    """
    # 스팸 키워드 패턴
    spam_keywords = [
        "무료", "당첨", "확인", "급히", "지금", "한정", "특가", "할인",
        "click", "free", "urgent", "winner", "prize", "congratulations",
        "verify", "account", "suspended", "limited time"
    ]

    suspicious_elements = []
    text = f"{email_subject} {email_body}".lower()

    for keyword in spam_keywords:
        if keyword.lower() in text:
            suspicious_elements.append(f"- '{keyword}' 키워드 발견")

    # 과도한 대문자 사용 확인
    if email_subject and sum(1 for c in email_subject if c.isupper()) > len(email_subject) * 0.5:
        suspicious_elements.append("- 과도한 대문자 사용")

    # 과도한 특수문자 확인
    special_chars = sum(1 for c in email_subject if not c.isalnum() and c not in " ")
    if special_chars > len(email_subject) * 0.3:
        suspicious_elements.append("- 과도한 특수문자 사용")

    if suspicious_elements:
        return "의심 요소 발견:\n" + "\n".join(suspicious_elements)
    return "명확한 스팸 패턴은 발견되지 않았습니다."


@tool
def check_url_patterns(text: str) -> str:
    """텍스트에서 URL/링크 패턴을 찾고 의심스러운 링크를 확인하는 도구.

    Args:
        text: 검사할 텍스트

    Returns:
        URL 분석 결과
    """
    import re

    # URL 패턴 찾기
    url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
    urls = re.findall(url_pattern, text)

    if not urls:
        return "URL이 발견되지 않았습니다."

    suspicious_urls = []
    for url in urls:
        # 짧은 URL (단축 URL 의심)
        if len(url) < 30:
            suspicious_urls.append(f"- 짧은 URL (단축 URL 의심): {url}")
        # IP 주소 직접 사용
        ip_pattern = r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}'
        if re.search(ip_pattern, url):
            suspicious_urls.append(f"- IP 주소 직접 사용: {url}")

    if suspicious_urls:
        return "의심스러운 URL 발견:\n" + "\n".join(suspicious_urls)
    return f"발견된 URL: {len(urls)}개 (명확한 의심 요소 없음)"


@tool
def check_sender_reputation(sender: str) -> str:
    """발신자 이메일 주소의 신뢰도를 확인하는 도구.

    Args:
        sender: 발신자 이메일 주소

    Returns:
        발신자 신뢰도 분석 결과
    """
    if not sender:
        return "발신자 정보가 없습니다."

    sender_lower = sender.lower()

    # 의심스러운 도메인 패턴
    suspicious_domains = [
        "gmail", "yahoo", "hotmail", "outlook",  # 무료 이메일
        "temp", "test", "fake", "spam"  # 테스트/가짜 도메인
    ]

    # 무료 이메일 서비스 확인
    for domain in suspicious_domains[:4]:
        if domain in sender_lower:
            return f"무료 이메일 서비스 사용: {sender} (신뢰도 낮음)"

    # 숫자만 있는 사용자명 (의심)
    local_part = sender.split("@")[0] if "@" in sender else ""
    if local_part.isdigit():
        return f"숫자만 있는 사용자명: {sender} (의심)"

    # 일반적인 기업 도메인
    if any(domain in sender_lower for domain in [".co.kr", ".com", ".org", ".net"]):
        return f"일반적인 도메인 형식: {sender} (신뢰도 보통)"

    return f"발신자: {sender} (추가 검증 필요)"


# ==================== EXAONE 에이전트 서비스 ====================

class EXAONESpamAnalyzer:
    """EXAONE 스팸 메일 분석 에이전트.

    스팸 의심 이메일에 대한 정밀 분석을 수행.
    """

    def __init__(self, model_path: Optional[Path] = None, use_local: bool = True):
        """EXAONE 에이전트 초기화.

        Args:
            model_path: 로컬 EXAONE 모델 경로 (None이면 기본 경로 사용)
            use_local: 로컬 모델 사용 여부 (False면 API 모델 사용)
        """
        self.use_local = use_local
        self.model_path = model_path
        self.model = None
        self.tokenizer = None
        self.llm = None
        self.agent_executor = None
        self._load_model()

    def _load_model(self) -> None:
        """EXAONE 모델 로드 및 Agent 생성."""
        # 항상 로컬 모델 사용 (API 모델 fallback 제거)
        self._load_local_model()

        # Agent 생성 (Tool 사용)
        if self.llm is not None:
            self._create_agent()
        else:
            print("[WARNING] LLM 모델이 로드되지 않아 Agent를 생성할 수 없습니다.")

    def _load_local_model(self) -> None:
        """로컬 EXAONE 모델 로드."""
        # transformers와 torch 재확인 (런타임에 체크)
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
        except ImportError as e:
            print(f"[ERROR] transformers/torch import 실패: {e}")
            print("[ERROR] 로컬 모델을 사용할 수 없습니다. 필수 패키지를 설치해주세요.")
            return

        # 모델 경로 설정
        if self.model_path is None:
            # 기본 경로: api/model_weights
            graph_dir = Path(__file__).parent.resolve()
            api_root = graph_dir.parent.parent.parent
            default_path = (api_root / "model_weights").resolve()

            # 기본 경로가 없으면 artifacts 폴더 확인
            if default_path.exists():
                self.model_path = default_path
            else:
                # artifacts/base_models/exaone-3.5-2.4b-instruct 확인
                langchain_root = api_root.parent
                artifacts_path = langchain_root / "artifacts" / "base_models" / "exaone-3.5-2.4b-instruct"
                if artifacts_path.exists():
                    self.model_path = artifacts_path
                    print(f"[INFO] artifacts 폴더에서 모델 경로를 찾았습니다: {self.model_path}")
                else:
                    self.model_path = default_path

        print(f"[INFO] 로컬 EXAONE 모델 로딩 중: {self.model_path}")

        if not self.model_path.exists():
            print(f"[ERROR] 모델 경로를 찾을 수 없습니다: {self.model_path}")
            print("[ERROR] 로컬 모델을 사용할 수 없습니다. 모델 경로를 확인해주세요.")
            return

        # LoRA 어댑터 경로 확인
        adapter_path = None
        if self.model_path:
            # 1순위: artifacts/lora_adapters/final/api_outputs_adapter
            langchain_root = self.model_path.parent.parent.parent if "artifacts" in str(self.model_path) else self.model_path.parent.parent.parent.parent
            artifacts_adapter_path = langchain_root / "artifacts" / "lora_adapters" / "final" / "api_outputs_adapter"

            # 2순위: api/outputs/lora_adapter/adapter
            router_dir = Path(__file__).parent.parent.parent.resolve()
            api_adapter_path = router_dir / "outputs" / "lora_adapter" / "adapter"

            # 3순위: outputs/lora_adapter/final (기존 경로)
            exaone_adapter_path = langchain_root / "outputs" / "lora_adapter" / "final"

            if artifacts_adapter_path.exists():
                adapter_path = artifacts_adapter_path
                print(f"[INFO] artifacts 폴더에서 어댑터를 찾았습니다: {adapter_path}")
            elif api_adapter_path.exists():
                adapter_path = api_adapter_path
            elif exaone_adapter_path.exists():
                adapter_path = exaone_adapter_path

        try:
            # 간단한 방식: HuggingFace Pipeline 사용
            if HUGGINGFACE_PIPELINE_AVAILABLE:
                print("[INFO] HuggingFace Pipeline을 사용하여 모델 로드 중...")

                # 기본 모델 로드
                from transformers import AutoModelForCausalLM, AutoTokenizer
                base_model = AutoModelForCausalLM.from_pretrained(
                    str(self.model_path),
                    trust_remote_code=True,
                    device_map="auto" if torch.cuda.is_available() else None,
                    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                )
                tokenizer = AutoTokenizer.from_pretrained(
                    str(self.model_path),
                    trust_remote_code=True,
                )

                # LoRA 어댑터 로드
                if adapter_path:
                    try:
                        from peft import PeftModel
                        print(f"[INFO] EXAONE LoRA 어댑터 로드 중: {adapter_path}")
                        base_model = PeftModel.from_pretrained(base_model, str(adapter_path))
                        print("[OK] LoRA 어댑터 로드 완료")
                    except ImportError:
                        print("[WARNING] PEFT가 설치되지 않아 LoRA 어댑터를 사용할 수 없습니다.")
                    except Exception as e:
                        print(f"[WARNING] LoRA 어댑터 로드 실패: {e}")

                # 텍스트 생성 파이프라인 생성
                pipe = pipeline(
                    "text-generation",
                    model=base_model,
                    tokenizer=tokenizer,
                    trust_remote_code=True,
                    max_new_tokens=512,
                    temperature=0.3,
                    do_sample=True,
                    return_full_text=False,
                )

                # LangChain wrapper로 변환
                self.llm = HuggingFacePipeline(pipeline=pipe)
                print("[OK] 로컬 EXAONE 모델 로드 완료 (HuggingFace Pipeline)")
            else:
                # 직접 모델 로드 후 간단한 래퍼 생성
                print("[INFO] 직접 모델 로드를 시도합니다...")
                self.model = AutoModelForCausalLM.from_pretrained(
                    str(self.model_path),
                    trust_remote_code=True,
                    device_map="auto" if torch.cuda.is_available() else None,
                    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                )
                self.tokenizer = AutoTokenizer.from_pretrained(
                    str(self.model_path),
                    trust_remote_code=True,
                )

                # LoRA 어댑터 로드
                if adapter_path:
                    try:
                        from peft import PeftModel
                        print(f"[INFO] EXAONE LoRA 어댑터 로드 중: {adapter_path}")
                        self.model = PeftModel.from_pretrained(self.model, str(adapter_path))
                        print("[OK] LoRA 어댑터 로드 완료")
                    except ImportError:
                        print("[WARNING] PEFT가 설치되지 않아 LoRA 어댑터를 사용할 수 없습니다.")
                    except Exception as e:
                        print(f"[WARNING] LoRA 어댑터 로드 실패: {e}")

                # 간단한 LLM 래퍼 생성
                self.llm = self._create_local_llm_wrapper()
                print("[OK] 로컬 EXAONE 모델 로드 완료 (직접 로드)")
        except Exception as e:
            import traceback
            print(f"[ERROR] 로컬 EXAONE 모델 로드 실패: {e}")
            print(f"[DEBUG] 상세 에러:\n{traceback.format_exc()}")
            print("[ERROR] 로컬 모델을 사용할 수 없습니다. 모델 로드 오류를 확인해주세요.")
            self.llm = None

    def _create_local_llm_wrapper(self):
        """로컬 모델을 위한 간단한 LLM 래퍼 생성."""
        class LocalEXAONELLM:
            def __init__(self, model, tokenizer):
                self.model = model
                self.tokenizer = tokenizer
                self.model.eval()

            async def ainvoke(self, messages):
                # HumanMessage에서 텍스트 추출
                if isinstance(messages, list):
                    prompt = messages[-1].content if hasattr(messages[-1], 'content') else str(messages[-1])
                else:
                    prompt = str(messages)

                # EXAONE Instruct 형식 프롬프트
                formatted_prompt = f"<s>[INST] {prompt} [/INST]"

                # 토크나이징
                inputs = self.tokenizer(formatted_prompt, return_tensors="pt", truncation=True, max_length=1024)
                if torch.cuda.is_available():
                    inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

                # 생성
                with torch.no_grad():
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=512,
                        temperature=0.3,
                        do_sample=True,
                        pad_token_id=self.tokenizer.eos_token_id,
                    )

                # 디코딩
                generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                # 프롬프트 제거
                response = generated_text.replace(formatted_prompt, "").strip()

                class Response:
                    def __init__(self, content):
                        self.content = content

                return Response(response)

        return LocalEXAONELLM(self.model, self.tokenizer)

    def _load_api_model(self) -> None:
        """API 모델 로드 (대체용)."""
        if init_chat_model is None:
            print("[ERROR] init_chat_model을 사용할 수 없습니다.")
            return

        # UPSTAGE_API_KEY 확인
        upstage_key = os.getenv("UPSTAGE_API_KEY")
        if not upstage_key:
            print("[INFO] UPSTAGE_API_KEY가 없어 OpenAI 모델을 사용합니다.")
            model_name = "openai:gpt-4o-mini"
        else:
            model_name = "upstage:solar-1-mini-chat"

        print(f"[INFO] API 모델 로딩 중: {model_name}")
        try:
            self.llm = init_chat_model(
                model=model_name,
                temperature=0.3,
            )
            print(f"[OK] API 모델 로드 완료: {model_name}")
        except Exception as e:
            print(f"[ERROR] API 모델 로드 실패: {e}")
            print("[WARNING] LLM 모델을 사용할 수 없습니다.")

    def _create_agent(self) -> None:
        """Tool을 사용하는 Agent 생성."""
        if self.llm is None:
            return

        # Agent 생성 기능이 사용 가능한지 확인
        if not AGENT_AVAILABLE or create_openai_functions_agent is None or AgentExecutor is None:
            print("[INFO] Agent 기능을 사용할 수 없어 단순 LLM 모드를 사용합니다.")
            return

        try:
            # Tool 목록
            tools = [analyze_email_content, check_url_patterns, check_sender_reputation]

            # Agent 프롬프트
            prompt = ChatPromptTemplate.from_messages([
                ("system", """당신은 스팸메일 분석 전문가입니다.
다음 도구들을 사용하여 이메일을 상세히 분석하세요:
- analyze_email_content: 이메일 제목과 본문에서 스팸 의심 요소 찾기
- check_url_patterns: URL/링크 패턴 확인
- check_sender_reputation: 발신자 신뢰도 확인

분석 결과를 한국어로 명확하고 구조화된 형태로 제공하세요."""),
                MessagesPlaceholder(variable_name="chat_history", optional=True),
                ("human", "{input}"),
                MessagesPlaceholder(variable_name="agent_scratchpad"),
            ])

            # Agent 생성
            agent = create_openai_functions_agent(self.llm, tools, prompt)
            self.agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
            print("[OK] EXAONE Agent (Tool 포함) 생성 완료")
        except Exception as e:
            print(f"[WARNING] Agent 생성 실패: {e}")
            print("[INFO] 단순 LLM 모드로 전환합니다.")
            self.agent_executor = None

    async def analyze_spam_email(
        self, email: EmailInput, classification: SpamClassificationResult
    ) -> str:
        """스팸 의심 이메일에 대한 상세 분석 수행.

        Args:
            email: 이메일 입력 데이터
            classification: KoELECTRA 분류 결과

        Returns:
            상세 분석 결과 문자열
        """
        # 프롬프트 구성
        prompt = f"""다음 이메일이 스팸으로 의심됩니다. 상세 분석을 수행해주세요.

이메일 정보:
- 제목: {email.subject}
- 본문: {email.body or "(본문 없음)"}
- 발신자: {email.sender or "(발신자 정보 없음)"}
- 첨부파일: {', '.join(email.attachments) if email.attachments else "(첨부파일 없음)"}

KoELECTRA 판별 결과:
- 스팸 여부: {classification.is_spam}
- 신뢰도: {classification.confidence:.2%}
- 판별 이유: {classification.reason}

다음 항목에 대해 분석해주세요:
1. 스팸 의심 요소 (키워드, 패턴, 링크 등)
2. 위험도 평가 (낮음/보통/높음/매우높음)
3. 권장 조치 (차단, 격리, 경고 등)
4. 추가 확인 사항

분석 결과를 한국어로 명확하고 구조화된 형태로 제공해주세요."""

        try:
            # Agent가 있으면 Agent 사용, 없으면 단순 LLM 사용
            if self.agent_executor is not None:
                # Agent 실행
                result = await self.agent_executor.ainvoke({
                    "input": prompt,
                    "chat_history": []
                })
                return result.get("output", str(result))
            else:
                # 단순 LLM 호출 (기존 방식)
                messages = [HumanMessage(content=prompt)]
                response = await self.llm.ainvoke(messages)
                return response.content if hasattr(response, "content") else str(response)
        except Exception as e:
            return f"EXAONE 분석 중 오류 발생: {str(e)}"


# ==================== 전역 서비스 인스턴스 ====================

exaone_analyzer: Optional[EXAONESpamAnalyzer] = None


def initialize_exaone(model_path: Optional[Path] = None, use_local: bool = True) -> None:
    """EXAONE 에이전트 초기화.

    Args:
        model_path: 로컬 EXAONE 모델 경로 (None이면 기본 경로 사용)
        use_local: 로컬 모델 사용 여부 (True면 로컬, False면 API)
    """
    global exaone_analyzer

    if exaone_analyzer is None:
        try:
            exaone_analyzer = EXAONESpamAnalyzer(model_path=model_path, use_local=use_local)
        except Exception as e:
            import traceback
            print(f"[WARNING] EXAONE 에이전트 초기화 실패: {e}")
            print(f"[DEBUG] 상세 에러:\n{traceback.format_exc()}")


def get_exaone_analyzer() -> Optional[EXAONESpamAnalyzer]:
    """EXAONE 에이전트 인스턴스 가져오기.

    Returns:
        EXAONE 에이전트 인스턴스 (없으면 None)
    """
    return exaone_analyzer


# ==================== LangGraph 노드 정의 ====================

async def exaone_node(state: VerdictAgentState, config: RunnableConfig) -> VerdictAgentState:
    """EXAONE 분석 노드: 스팸 의심 이메일 상세 분석.

    Args:
        state: 현재 상태
        config: 실행 설정

    Returns:
        업데이트된 상태

    Raises:
        HTTPException: EXAONE 에이전트가 초기화되지 않은 경우
    """
    if exaone_analyzer is None:
        raise HTTPException(status_code=500, detail="EXAONE 에이전트가 초기화되지 않았습니다.")

    email = state["email_input"]
    classification = state["koelectra_result"]

    if classification is None:
        raise ValueError("KoELECTRA 결과가 없습니다.")

    analysis = await exaone_analyzer.analyze_spam_email(email, classification)

    return {
        **state,
        "exaone_analysis": analysis,
        "route": "exaone_analysis",
    }


def direct_response_node(state: VerdictAgentState) -> VerdictAgentState:
    """직접 응답 노드: 정상 이메일 즉시 응답.

    Args:
        state: 현재 상태

    Returns:
        업데이트된 상태

    Raises:
        ValueError: KoELECTRA 결과가 없는 경우
    """
    classification = state["koelectra_result"]
    if classification is None:
        raise ValueError("KoELECTRA 결과가 없습니다.")

    response = EmailAnalysisResponse(
        classification=classification,
        detailed_analysis=None,
        route_taken="direct_response",
    )

    return {
        **state,
        "final_response": response,
        "route": "direct_response",
    }


def create_response_node(state: VerdictAgentState) -> VerdictAgentState:
    """최종 응답 생성 노드: EXAONE 분석 결과 포함 응답.

    Args:
        state: 현재 상태

    Returns:
        업데이트된 상태

    Raises:
        ValueError: KoELECTRA 결과가 없는 경우
    """
    classification = state["koelectra_result"]
    analysis = state.get("exaone_analysis")

    if classification is None:
        raise ValueError("KoELECTRA 결과가 없습니다.")

    response = EmailAnalysisResponse(
        classification=classification,
        detailed_analysis=analysis,
        route_taken="exaone_analysis",
    )

    return {
        **state,
        "final_response": response,
    }


def should_route_to_exaone(state: VerdictAgentState) -> Literal["direct_response", "exaone_analysis"]:
    """라우팅 결정 함수: EXAONE으로 라우팅할지 결정.

    Args:
        state: 현재 상태

    Returns:
        다음 노드 이름
    """
    classification = state.get("koelectra_result")

    if classification is None:
        # KoELECTRA 결과가 없으면 EXAONE으로 라우팅
        return "exaone_analysis"

    # 신뢰도가 80% 미만이면 EXAONE으로 라우팅
    # 신뢰도가 80% 이상이면 (스팸이든 정상이든) 직접 응답
    if classification.confidence < 0.8:
        return "exaone_analysis"

    # 신뢰도 80% 이상: KoELECTRA 판별 결과 그대로 반환
    return "direct_response"


# ==================== LangGraph 구성 ====================

def create_verdict_graph() -> StateGraph:
    """판독 에이전트 LangGraph 생성.

    KoELECTRA 결과를 받아 EXAONE 분석 또는 직접 응답으로 라우팅.

    Returns:
        컴파일된 StateGraph
    """
    graph = StateGraph(VerdictAgentState)

    # 노드 추가
    graph.add_node("exaone", exaone_node)
    graph.add_node("direct_response", direct_response_node)
    graph.add_node("create_response", create_response_node)

    # 엣지 추가
    # START는 외부(KoELECTRA 게이트웨이)에서 처리
    graph.add_conditional_edges(
        START,
        should_route_to_exaone,
        {
            "direct_response": "direct_response",
            "exaone_analysis": "exaone",
        },
    )
    graph.add_edge("exaone", "create_response")
    graph.add_edge("direct_response", END)
    graph.add_edge("create_response", END)

    return graph.compile()


# 전역 그래프 인스턴스
verdict_graph: Optional[StateGraph] = None


def get_graph() -> StateGraph:
    """판독 에이전트 그래프 가져오기.

    Returns:
        컴파일된 그래프
    """
    global verdict_graph
    if verdict_graph is None:
        verdict_graph = create_verdict_graph()
    return verdict_graph

