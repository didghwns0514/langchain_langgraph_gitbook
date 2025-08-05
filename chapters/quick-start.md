# 빠른 시작 가이드

## 5분 안에 시작하기

이 가이드는 LangChain과 LangGraph를 빠르게 시작할 수 있도록 도와드립니다.

## 설치

```bash
# 기본 패키지 설치
pip install langchain langchain-openai langgraph python-dotenv
```

## 환경 설정

`.env` 파일 생성:
```bash
OPENAI_API_KEY=sk-your-api-key-here
```

## 첫 번째 LangChain 앱

```python
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from dotenv import load_dotenv

# 환경 변수 로드
load_dotenv()

# LLM 초기화
llm = ChatOpenAI(model="gpt-3.5-turbo")

# 프롬프트 템플릿
prompt = ChatPromptTemplate.from_template(
    "Tell me a {adjective} fact about {topic}"
)

# 체인 생성 (LCEL 사용)
chain = prompt | llm

# 실행
result = chain.invoke({
    "adjective": "interesting",
    "topic": "space exploration"
})

print(result.content)
```

## 첫 번째 LangGraph 워크플로우

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated
import operator

# 1. 상태 정의
class State(TypedDict):
    messages: Annotated[list, operator.add]
    count: int

# 2. 노드 함수 정의
def chatbot(state: State):
    response = llm.invoke(state["messages"])
    return {"messages": [response], "count": state["count"] + 1}

def should_continue(state: State):
    if state["count"] > 3:
        return "end"
    return "continue"

# 3. 그래프 구성
workflow = StateGraph(State)

# 노드 추가
workflow.add_node("chatbot", chatbot)

# 시작점 설정
workflow.set_entry_point("chatbot")

# 조건부 엣지
workflow.add_conditional_edges(
    "chatbot",
    should_continue,
    {
        "continue": "chatbot",
        "end": END
    }
)

# 4. 컴파일
app = workflow.compile()

# 5. 실행
result = app.invoke({
    "messages": ["안녕하세요!"],
    "count": 0
})

print(f"대화 횟수: {result['count']}")
print(f"메시지: {result['messages']}")
```

## 실용적인 예제: 질문-답변 봇

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated, List
import operator

class QAState(TypedDict):
    question: str
    context: str
    answer: str
    sources: List[str]
    needs_search: bool

# 검색 노드
def search_node(state: QAState):
    if state["needs_search"]:
        # 실제로는 벡터 DB나 검색 엔진 사용
        context = f"찾은 정보: {state['question']}에 대한 관련 정보..."
        sources = ["source1.com", "source2.com"]
        return {
            "context": context,
            "sources": sources,
            "needs_search": False
        }
    return state

# 답변 생성 노드
def answer_node(state: QAState):
    prompt = f"""
    Context: {state['context']}
    Question: {state['question']}
    
    Answer the question based on the context.
    """
    
    answer = llm.invoke(prompt).content
    return {"answer": answer}

# 그래프 구성
qa_workflow = StateGraph(QAState)
qa_workflow.add_node("search", search_node)
qa_workflow.add_node("answer", answer_node)

qa_workflow.set_entry_point("search")
qa_workflow.add_edge("search", "answer")
qa_workflow.add_edge("answer", END)

# 컴파일 및 실행
qa_app = qa_workflow.compile()

result = qa_app.invoke({
    "question": "LangGraph란 무엇인가요?",
    "needs_search": True
})

print(f"질문: {result['question']}")
print(f"답변: {result['answer']}")
print(f"출처: {result['sources']}")
```

## 다음 단계

1. **[Chapter 1](chapter01.md)**: LangChain과 LangGraph의 개념 이해
2. **[Chapter 2](chapter02.md)**: 개발 환경 상세 설정
3. **[Chapter 3](chapter03.md)**: 고급 체인 패턴 학습
4. **[Chapter 4](chapter04.md)**: 상태 관리 마스터하기

## 유용한 팁

### 디버깅
```python
# Verbose 모드로 실행 과정 확인
app = workflow.compile(debug=True)
```

### 스트리밍
```python
# 실시간 응답 스트리밍
async for event in app.astream(initial_state):
    print(event)
```

### 체크포인트
```python
from langgraph.checkpoint.memory import MemorySaver

# 상태 저장 활성화
checkpointer = MemorySaver()
app = workflow.compile(checkpointer=checkpointer)
```

## 문제 해결

### 일반적인 문제

1. **API 키 오류**: `.env` 파일 확인
2. **패키지 버전 충돌**: `pip list`로 버전 확인
3. **메모리 부족**: 청크 크기 조정

### 도움 받기

- [공식 문서](https://python.langchain.com/)
- [GitHub Issues](https://github.com/langchain-ai/langchain/issues)
- [Discord 커뮤니티](https://discord.gg/langchain)

---

준비되셨나요? [Chapter 1](chapter01.md)부터 본격적으로 시작해보세요!