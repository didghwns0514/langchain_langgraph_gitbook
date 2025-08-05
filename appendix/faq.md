# 자주 묻는 질문 (FAQ)

## 일반적인 질문

### Q: LangChain과 LangGraph의 차이점은 무엇인가요?

**A:** LangChain은 LLM 애플리케이션을 구축하기 위한 기본 프레임워크로, 체인, 프롬프트, 메모리 등의 개념을 제공합니다. LangGraph는 LangChain의 확장으로, 더 복잡한 상태 기반 워크플로우를 구축할 수 있게 해줍니다.

```python
# LangChain - 순차적 체인
chain = prompt | llm | output_parser

# LangGraph - 상태 기반 워크플로우
workflow = StateGraph(State)
workflow.add_node("process", process_func)
workflow.add_conditional_edges("process", route_func)
```

### Q: 언제 LangChain을 사용하고 언제 LangGraph를 사용해야 하나요?

**A:** 
- **LangChain 사용**: 간단한 순차적 처리, 기본적인 체인, 단순한 도구 사용
- **LangGraph 사용**: 복잡한 워크플로우, 조건부 분기, 상태 관리가 필요한 경우, 멀티 에이전트 시스템

### Q: LangChain/LangGraph를 시작하는 데 필요한 사전 지식은 무엇인가요?

**A:**
1. Python 기본 문법과 비동기 프로그래밍 (async/await)
2. 타입 힌팅 (TypedDict, typing 모듈)
3. LLM과 프롬프트 엔지니어링 기초
4. 선택적: 벡터 데이터베이스, API 개발 경험

## 설치 및 설정

### Q: 설치 시 발생하는 의존성 충돌을 어떻게 해결하나요?

**A:** 가상 환경을 사용하고 버전을 명시적으로 지정하세요:

```bash
# 가상 환경 생성
python -m venv langchain_env
source langchain_env/bin/activate  # Windows: langchain_env\Scripts\activate

# 특정 버전 설치
pip install langchain==0.1.0 langgraph==0.0.26
```

### Q: API 키는 어떻게 안전하게 관리하나요?

**A:** 환경 변수나 `.env` 파일을 사용하세요:

```python
# .env 파일
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...

# Python 코드
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
```

## 상태 관리

### Q: LangGraph에서 상태가 제대로 업데이트되지 않아요.

**A:** Reducer 함수를 올바르게 사용하고 있는지 확인하세요:

```python
from typing import TypedDict, Annotated
import operator

class State(TypedDict):
    # 올바른 방법 - Annotated와 reducer 사용
    messages: Annotated[list, operator.add]
    
    # 잘못된 방법 - reducer 없음
    # messages: list

# 노드에서 상태 업데이트
def node_function(state: State):
    # 새 메시지를 리스트로 반환
    return {"messages": [new_message]}  # operator.add가 자동으로 추가
```

### Q: 상태의 일부만 업데이트하고 싶어요.

**A:** 필요한 필드만 포함한 딕셔너리를 반환하면 됩니다:

```python
def update_partial_state(state: State):
    # count만 업데이트, 다른 필드는 그대로 유지
    return {"count": state["count"] + 1}
```

## 메모리 관리

### Q: 대화가 길어질수록 토큰 사용량이 너무 많아져요.

**A:** 적절한 메모리 타입을 선택하고 컨텍스트 윈도우를 관리하세요:

```python
# 방법 1: ConversationSummaryMemory 사용
from langchain.memory import ConversationSummaryMemory

memory = ConversationSummaryMemory(llm=llm)

# 방법 2: ConversationTokenBufferMemory 사용
from langchain.memory import ConversationTokenBufferMemory

memory = ConversationTokenBufferMemory(
    llm=llm,
    max_token_limit=2000  # 최대 토큰 수 제한
)

# 방법 3: 커스텀 컨텍스트 관리
def optimize_context(messages: List[BaseMessage], max_tokens: int = 3000):
    # 최신 메시지 우선으로 토큰 계산하여 선택
    selected_messages = []
    current_tokens = 0
    
    for msg in reversed(messages):
        msg_tokens = count_tokens(msg.content)
        if current_tokens + msg_tokens > max_tokens:
            break
        selected_messages.insert(0, msg)
        current_tokens += msg_tokens
    
    return selected_messages
```

## 성능 최적화

### Q: LLM 호출이 너무 느려요. 어떻게 최적화할 수 있나요?

**A:** 여러 최적화 전략을 적용할 수 있습니다:

```python
# 1. 캐싱 사용
from langchain.cache import InMemoryCache
import langchain

langchain.llm_cache = InMemoryCache()

# 2. 스트리밍 사용
llm = ChatOpenAI(streaming=True)
for chunk in llm.stream("질문"):
    print(chunk.content, end="")

# 3. 병렬 처리
import asyncio

async def parallel_llm_calls(prompts: List[str]):
    tasks = [llm.ainvoke(prompt) for prompt in prompts]
    return await asyncio.gather(*tasks)

# 4. 적절한 모델 선택
def select_model(task_complexity: str):
    if task_complexity == "simple":
        return ChatOpenAI(model="gpt-3.5-turbo")
    else:
        return ChatOpenAI(model="gpt-4")
```

### Q: 메모리 사용량이 너무 많아요.

**A:** 스트리밍과 청크 처리를 활용하세요:

```python
# 대용량 문서 처리
async def process_large_documents(documents: List[Document]):
    chunk_size = 100
    
    for i in range(0, len(documents), chunk_size):
        chunk = documents[i:i + chunk_size]
        
        # 청크 처리
        results = await process_chunk(chunk)
        
        # 결과 저장 또는 스트리밍
        yield results
        
        # 메모리 정리
        del chunk
        if i % 1000 == 0:
            import gc
            gc.collect()
```

## 에러 처리

### Q: RateLimitError가 자주 발생해요.

**A:** 재시도 로직과 백오프를 구현하세요:

```python
from tenacity import retry, stop_after_attempt, wait_exponential

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=4, max=10)
)
async def call_llm_with_retry(prompt: str):
    return await llm.ainvoke(prompt)

# 또는 수동으로 구현
async def manual_retry(prompt: str, max_retries: int = 3):
    for attempt in range(max_retries):
        try:
            return await llm.ainvoke(prompt)
        except RateLimitError as e:
            if attempt == max_retries - 1:
                raise
            wait_time = (2 ** attempt) + random.random()
            await asyncio.sleep(wait_time)
```

### Q: 토큰 한계를 초과하는 에러가 발생해요.

**A:** 프롬프트를 압축하거나 분할하세요:

```python
def handle_token_limit(prompt: str, max_tokens: int = 3000):
    tokens = count_tokens(prompt)
    
    if tokens <= max_tokens:
        return prompt
    
    # 방법 1: 요약
    if tokens > max_tokens * 2:
        summary_prompt = f"Summarize this text to {max_tokens//2} tokens: {prompt}"
        summarized = llm.invoke(summary_prompt)
        return summarized.content
    
    # 방법 2: 잘라내기
    return truncate_to_tokens(prompt, max_tokens)
```

## 테스팅

### Q: LLM을 사용하는 코드를 어떻게 테스트하나요?

**A:** Mock 객체를 사용하여 테스트하세요:

```python
import pytest
from unittest.mock import Mock

@pytest.fixture
def mock_llm():
    llm = Mock()
    llm.invoke.return_value.content = "Mocked response"
    return llm

def test_my_chain(mock_llm):
    chain = create_chain(llm=mock_llm)
    result = chain.invoke({"input": "test"})
    
    assert result == "Expected output"
    mock_llm.invoke.assert_called_once()
```

### Q: 비결정적인 LLM 출력을 어떻게 테스트하나요?

**A:** 구조와 패턴을 검증하세요:

```python
def test_llm_output_structure():
    response = llm.invoke("Generate a JSON object with name and age")
    
    # JSON 구조 검증
    try:
        data = json.loads(response.content)
        assert "name" in data
        assert "age" in data
        assert isinstance(data["age"], int)
    except json.JSONDecodeError:
        pytest.fail("Response is not valid JSON")
```

## 프로덕션 배포

### Q: 프로덕션 환경에서 로깅을 어떻게 설정하나요?

**A:** 구조화된 로깅을 사용하세요:

```python
import logging
import json
from pythonjsonlogger import jsonlogger

# JSON 형식 로깅 설정
logHandler = logging.StreamHandler()
formatter = jsonlogger.JsonFormatter()
logHandler.setFormatter(formatter)
logger = logging.getLogger()
logger.addHandler(logHandler)
logger.setLevel(logging.INFO)

# 사용
logger.info("LLM call", extra={
    "model": "gpt-4",
    "tokens": 1500,
    "latency": 2.3,
    "user_id": "user123"
})
```

### Q: 비용을 어떻게 모니터링하고 제어하나요?

**A:** 토큰 사용량을 추적하고 제한을 설정하세요:

```python
class CostTracker:
    def __init__(self, daily_limit: float = 100.0):
        self.daily_limit = daily_limit
        self.daily_cost = 0.0
        self.reset_date = datetime.now().date()
    
    def track_usage(self, model: str, tokens: int):
        # 날짜 확인 및 리셋
        if datetime.now().date() > self.reset_date:
            self.daily_cost = 0.0
            self.reset_date = datetime.now().date()
        
        # 비용 계산
        cost = calculate_cost(model, tokens)
        
        # 한계 확인
        if self.daily_cost + cost > self.daily_limit:
            raise Exception("Daily cost limit exceeded")
        
        self.daily_cost += cost
        return cost
```

## 고급 패턴

### Q: 멀티 에이전트 시스템을 어떻게 구현하나요?

**A:** LangGraph를 사용하여 에이전트 간 통신을 구현하세요:

```python
class MultiAgentState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]
    current_agent: str
    task_queue: List[Dict]
    results: Dict[str, Any]

def create_multi_agent_workflow():
    workflow = StateGraph(MultiAgentState)
    
    # 에이전트 노드 추가
    workflow.add_node("coordinator", coordinator_agent)
    workflow.add_node("researcher", researcher_agent)
    workflow.add_node("writer", writer_agent)
    workflow.add_node("reviewer", reviewer_agent)
    
    # 조건부 라우팅
    workflow.add_conditional_edges(
        "coordinator",
        route_to_agent,
        {
            "research": "researcher",
            "write": "writer",
            "review": "reviewer",
            "end": END
        }
    )
    
    return workflow.compile()
```

### Q: Human-in-the-Loop를 어떻게 구현하나요?

**A:** 체크포인트와 승인 메커니즘을 사용하세요:

```python
class HITLState(TypedDict):
    content: str
    human_approval_required: bool
    approved: bool

def requires_approval(state: HITLState) -> HITLState:
    # 승인이 필요한 조건 확인
    if "삭제" in state["content"] or "변경" in state["content"]:
        return {"human_approval_required": True}
    return {"human_approval_required": False}

async def wait_for_approval(state: HITLState) -> HITLState:
    # 실제로는 웹 인터페이스나 API를 통해 구현
    print(f"승인 요청: {state['content']}")
    approval = input("승인하시겠습니까? (y/n): ")
    return {"approved": approval.lower() == 'y'}
```

## 문제 해결

### Q: "Module not found" 에러가 발생해요.

**A:** 필요한 패키지가 모두 설치되었는지 확인하세요:

```bash
pip install langchain langgraph langchain-openai langchain-community
```

### Q: 체인이 무한 루프에 빠져요.

**A:** 종료 조건을 명확히 설정하고 최대 반복 횟수를 제한하세요:

```python
class LoopState(TypedDict):
    counter: int
    max_iterations: int

def should_continue(state: LoopState) -> str:
    if state["counter"] >= state["max_iterations"]:
        return "end"
    return "continue"
```

---

더 많은 질문이 있으시면 [공식 문서](https://python.langchain.com/docs/get_started/introduction)를 참조하거나 커뮤니티 포럼에서 질문해주세요.

[← 메인으로](../README.md)