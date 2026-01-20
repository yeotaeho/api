from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

# ✅ 로컬 모델 사용 (api/model_weights) - deps.py의 모델 재사용
from app.core.deps import get_llm
from langchain_huggingface import ChatHuggingFace

# -------------------------
# 1) State 정의
# -------------------------
class AgentState(TypedDict):
    # messages: 대화 로그(누적)
    messages: Annotated[list, add_messages]

# -------------------------
# 2) Tool 정의(예시)
# -------------------------
@tool
def get_server_time() -> str:
    """Return server time as ISO string."""
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()

TOOLS = [get_server_time]

# -------------------------
# 3) Model 초기화 함수 (지연 로딩)
# -------------------------
_llm_with_tools = None

def get_llm_with_tools():
    """LLM을 지연 로딩합니다.

    deps.py에서 이미 로드된 모델을 재사용하여 중복 로딩을 방지합니다.

    Returns:
        Tool binding이 적용된 LLM 인스턴스
    """
    global _llm_with_tools
    if _llm_with_tools is None:
        print("🔄 LangGraph 모델 준비 중... (기존 모델 재사용)")
        # deps.py에서 이미 로드된 HuggingFacePipeline 가져오기
        huggingface_pipeline = get_llm()

        # HuggingFacePipeline을 ChatHuggingFace로 감싸서 tool binding 지원
        llm = ChatHuggingFace(llm=huggingface_pipeline)

        # Tool binding (ChatHuggingFace는 bind_tools를 지원합니다)
        _llm_with_tools = llm.bind_tools(TOOLS)
        print("✅ LangGraph 모델 준비 완료 (기존 모델 재사용)")

    return _llm_with_tools

# -------------------------
# 4) Model 노드
# -------------------------
def model_node(state: AgentState):
    """모델 노드: LLM을 사용하여 응답 생성."""
    llm_with_tools = get_llm_with_tools()
    # state["messages"]는 누적 메시지
    resp = llm_with_tools.invoke(state["messages"])
    return {"messages": [resp]}

# -------------------------
# 5) Tool 노드
# -------------------------
def tool_node(state: AgentState):
    # 가장 최근 AIMessage가 tool_calls를 갖는지 확인
    last = state["messages"][-1]
    tool_calls = getattr(last, "tool_calls", None) or []

    results = []
    # tool_calls는 {"name": ..., "args": ...} 형태를 포함
    tool_map = {t.name: t for t in TOOLS}

    for call in tool_calls:
        name = call["name"]
        args = call.get("args") or {}
        if name not in tool_map:
            results.append(f"Tool {name} not found")
            continue
        out = tool_map[name].invoke(args)
        # Tool 결과는 ToolMessage로 넣는 게 정석이지만,
        # LangChain이 반환 타입을 ToolMessage로 감싸주는 경로가 있어
        # 간단히 문자열로도 동작합니다(테스트 목적).
        results.append(out)

    # Tool 결과를 다음 모델 입력 메시지로 연결
    from langchain_core.messages import ToolMessage
    tool_messages = []
    for i, out in enumerate(results):
        tool_messages.append(
            ToolMessage(content=str(out), tool_call_id=tool_calls[i]["id"])
        )
    return {"messages": tool_messages}

# -------------------------
# 6) 조건 분기(도구 호출 여부)
# -------------------------
def should_use_tools(state: AgentState):
    last = state["messages"][-1]
    tool_calls = getattr(last, "tool_calls", None) or []
    if tool_calls:
        return "tools"
    return "end"

# -------------------------
# 7) Graph 빌드
# -------------------------
def build_graph():
    g = StateGraph(AgentState)
    g.add_node("model", model_node)
    g.add_node("tools", tool_node)

    g.set_entry_point("model")
    g.add_conditional_edges(
        "model",
        should_use_tools,
        {
            "tools": "tools",
            "end": END,
        },
    )
    g.add_edge("tools", "model")
    return g.compile()

graph = build_graph()

# -------------------------
# 8) 간단 실행 헬퍼
# -------------------------
def run_once(user_text: str):
    init_state: AgentState = {
        "messages": [
            SystemMessage(content="You are a helpful assistant. Use tools when needed."),
            HumanMessage(content=user_text),
        ]
    }
    out = graph.invoke(init_state)
    return out["messages"][-1].content
