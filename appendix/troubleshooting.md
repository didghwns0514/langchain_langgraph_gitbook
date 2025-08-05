# 문제 해결 가이드 (Troubleshooting)

## 설치 및 환경 문제

### 1. ImportError: No module named 'langchain'

**증상:**
```python
ImportError: No module named 'langchain'
```

**원인:**
- LangChain이 설치되지 않음
- 가상 환경이 활성화되지 않음
- 잘못된 Python 환경 사용

**해결책:**
```bash
# 가상 환경 확인
which python
python --version

# 가상 환경 활성화
source venv/bin/activate  # Linux/Mac
# 또는
venv\Scripts\activate  # Windows

# LangChain 설치
pip install langchain langgraph

# 설치 확인
pip list | grep langchain
```

### 2. Dependency Conflict (의존성 충돌)

**증상:**
```
ERROR: pip's dependency resolver does not currently take into account all the packages that are installed.
```

**해결책:**
```bash
# 방법 1: 클린 설치
pip uninstall langchain langgraph -y
pip install --upgrade pip
pip install langchain==0.1.0 langgraph==0.0.26

# 방법 2: requirements.txt 사용
cat > requirements.txt << EOF
langchain==0.1.0
langgraph==0.0.26
langchain-openai==0.0.5
langchain-community==0.0.10
EOF

pip install -r requirements.txt

# 방법 3: 의존성 트리 확인
pip install pipdeptree
pipdeptree -p langchain
```

### 3. SSL Certificate Error

**증상:**
```
SSL: CERTIFICATE_VERIFY_FAILED
```

**해결책:**
```python
# 임시 해결 (보안 주의)
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

# 영구 해결 - 인증서 업데이트
# Mac
brew install ca-certificates

# Ubuntu/Debian
sudo apt-get update && sudo apt-get install ca-certificates

# Python 인증서 업데이트
pip install --upgrade certifi
```

## API 및 인증 문제

### 4. OpenAI API Key Error

**증상:**
```
openai.error.AuthenticationError: Incorrect API key provided
```

**해결책:**
```python
# 방법 1: 환경 변수 설정
import os
os.environ["OPENAI_API_KEY"] = "sk-..."

# 방법 2: .env 파일 사용
# .env 파일 생성
OPENAI_API_KEY=sk-...

# Python 코드
from dotenv import load_dotenv
load_dotenv()

# 방법 3: 직접 전달
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(api_key="sk-...")

# API 키 검증
def validate_api_key():
    try:
        llm = ChatOpenAI()
        llm.invoke("test")
        print("API key is valid")
    except Exception as e:
        print(f"API key error: {e}")
```

### 5. Rate Limit Error

**증상:**
```
openai.error.RateLimitError: Rate limit reached
```

**해결책:**
```python
import time
from tenacity import retry, stop_after_attempt, wait_exponential

# 방법 1: 재시도 로직
@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=4, max=10),
    retry_error_callback=lambda retry_state: print(f"Retry {retry_state.attempt_number}")
)
async def call_with_retry(prompt):
    return await llm.ainvoke(prompt)

# 방법 2: 속도 제한
class RateLimiter:
    def __init__(self, calls_per_minute=20):
        self.calls_per_minute = calls_per_minute
        self.calls = []
    
    async def wait_if_needed(self):
        now = time.time()
        self.calls = [call for call in self.calls if now - call < 60]
        
        if len(self.calls) >= self.calls_per_minute:
            sleep_time = 60 - (now - self.calls[0])
            await asyncio.sleep(sleep_time)
        
        self.calls.append(now)

# 방법 3: 백오프 전략
async def exponential_backoff(func, max_retries=3):
    for i in range(max_retries):
        try:
            return await func()
        except RateLimitError:
            if i == max_retries - 1:
                raise
            wait_time = (2 ** i) + random.random()
            await asyncio.sleep(wait_time)
```

## 메모리 및 성능 문제

### 6. Out of Memory Error

**증상:**
```
MemoryError: Unable to allocate array
```

**해결책:**
```python
# 방법 1: 배치 처리
def process_in_batches(documents, batch_size=100):
    for i in range(0, len(documents), batch_size):
        batch = documents[i:i + batch_size]
        yield process_batch(batch)
        
        # 메모리 정리
        del batch
        gc.collect()

# 방법 2: 스트리밍 처리
async def stream_large_file(filepath):
    with open(filepath, 'r') as f:
        for line in f:
            yield process_line(line)

# 방법 3: 메모리 프로파일링
from memory_profiler import profile

@profile
def memory_intensive_function():
    # 메모리 사용량 추적
    pass

# 방법 4: 컨텍스트 크기 제한
def limit_context_size(messages, max_tokens=3000):
    total_tokens = 0
    limited_messages = []
    
    for msg in reversed(messages):
        msg_tokens = count_tokens(msg.content)
        if total_tokens + msg_tokens > max_tokens:
            break
        limited_messages.insert(0, msg)
        total_tokens += msg_tokens
    
    return limited_messages
```

### 7. Slow Response Time

**증상:**
- API 응답이 느림
- 타임아웃 발생

**해결책:**
```python
# 방법 1: 캐싱 구현
from functools import lru_cache
import hashlib

class ResponseCache:
    def __init__(self):
        self.cache = {}
    
    def get_cache_key(self, prompt):
        return hashlib.md5(prompt.encode()).hexdigest()
    
    async def get_or_generate(self, prompt, generate_func):
        key = self.get_cache_key(prompt)
        
        if key in self.cache:
            return self.cache[key]
        
        response = await generate_func(prompt)
        self.cache[key] = response
        return response

# 방법 2: 병렬 처리
async def parallel_process(prompts):
    tasks = [llm.ainvoke(prompt) for prompt in prompts]
    return await asyncio.gather(*tasks)

# 방법 3: 타임아웃 설정
async def with_timeout(coro, timeout=30):
    try:
        return await asyncio.wait_for(coro, timeout=timeout)
    except asyncio.TimeoutError:
        raise TimeoutError(f"Operation timed out after {timeout} seconds")
```

## LangGraph 특정 문제

### 8. State Not Updating

**증상:**
```python
# 상태가 업데이트되지 않음
state["count"] = 5  # 작동하지 않음
```

**해결책:**
```python
# 올바른 상태 업데이트 방법
from typing import TypedDict, Annotated
import operator

class State(TypedDict):
    count: int
    messages: Annotated[list, operator.add]

def update_state(state: State):
    # 방법 1: 전체 필드 반환
    return {"count": state["count"] + 1}
    
    # 방법 2: Reducer 사용 (리스트의 경우)
    return {"messages": [new_message]}  # operator.add가 자동으로 추가

# 커스텀 Reducer
def merge_dicts(a: dict, b: dict) -> dict:
    result = a.copy()
    result.update(b)
    return result

class StateWithDict(TypedDict):
    data: Annotated[dict, merge_dicts]
```

### 9. Infinite Loop in Graph

**증상:**
- 워크플로우가 끝나지 않음
- 무한 루프 발생

**해결책:**
```python
# 방법 1: 최대 반복 횟수 제한
class LoopState(TypedDict):
    iterations: int
    max_iterations: int
    should_continue: bool

def check_loop_condition(state: LoopState) -> str:
    if state["iterations"] >= state["max_iterations"]:
        return "end"
    
    if not state["should_continue"]:
        return "end"
    
    return "continue"

# 방법 2: 타임아웃 설정
async def run_with_timeout(workflow, initial_state, timeout=300):
    try:
        return await asyncio.wait_for(
            workflow.ainvoke(initial_state),
            timeout=timeout
        )
    except asyncio.TimeoutError:
        raise TimeoutError("Workflow execution timed out")

# 방법 3: 실행 추적
class ExecutionTracker:
    def __init__(self):
        self.visited_nodes = []
        self.loop_detection_threshold = 100
    
    def track_node(self, node_name):
        self.visited_nodes.append(node_name)
        
        # 같은 노드를 너무 많이 방문했는지 확인
        recent_visits = self.visited_nodes[-self.loop_detection_threshold:]
        node_count = recent_visits.count(node_name)
        
        if node_count > self.loop_detection_threshold // 2:
            raise Exception(f"Possible infinite loop detected at node: {node_name}")
```

### 10. Checkpoint/Persistence Issues

**증상:**
- 체크포인트가 저장되지 않음
- 상태 복원 실패

**해결책:**
```python
# 방법 1: 올바른 체크포인터 설정
from langgraph.checkpoint.sqlite import SqliteSaver

# SQLite 체크포인터
checkpointer = SqliteSaver.from_conn_string("checkpoints.db")

# 컴파일 시 체크포인터 전달
app = workflow.compile(checkpointer=checkpointer)

# 방법 2: 체크포인트 디버깅
def debug_checkpoint(thread_id):
    # 체크포인트 상태 확인
    state = app.get_state({"configurable": {"thread_id": thread_id}})
    
    print(f"Current state: {state.values}")
    print(f"Next node: {state.next}")
    print(f"Checkpoint: {state.checkpoint}")
    
    return state

# 방법 3: 커스텀 체크포인터
class CustomCheckpointer:
    def __init__(self):
        self.checkpoints = {}
    
    def save(self, thread_id, state):
        self.checkpoints[thread_id] = {
            "state": state.copy(),
            "timestamp": time.time()
        }
    
    def load(self, thread_id):
        return self.checkpoints.get(thread_id, {}).get("state")
```

## 디버깅 기법

### 11. 일반적인 디버깅 방법

```python
# 1. 로깅 추가
import logging

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

def debug_node(state):
    logger.debug(f"Node input: {state}")
    
    try:
        result = process_state(state)
        logger.debug(f"Node output: {result}")
        return result
    except Exception as e:
        logger.error(f"Node error: {e}", exc_info=True)
        raise

# 2. 상태 검사
def inspect_state(state):
    print("=== State Inspection ===")
    print(f"Type: {type(state)}")
    print(f"Keys: {state.keys() if hasattr(state, 'keys') else 'N/A'}")
    print(f"Content: {state}")
    print("=" * 20)

# 3. 실행 추적
class ExecutionDebugger:
    def __init__(self):
        self.trace = []
    
    def wrap_node(self, node_name, node_func):
        def wrapped(state):
            self.trace.append({
                "node": node_name,
                "input": state.copy(),
                "timestamp": time.time()
            })
            
            result = node_func(state)
            
            self.trace.append({
                "node": node_name,
                "output": result,
                "timestamp": time.time()
            })
            
            return result
        
        return wrapped
    
    def print_trace(self):
        for event in self.trace:
            print(f"{event['timestamp']}: {event['node']} - {event.get('input') or event.get('output')}")
```

### 12. 성능 프로파일링

```python
# 1. 시간 측정
import time
from contextlib import contextmanager

@contextmanager
def timer(name):
    start = time.time()
    yield
    end = time.time()
    print(f"{name} took {end - start:.2f} seconds")

# 사용
with timer("LLM Call"):
    response = llm.invoke("Hello")

# 2. 메모리 프로파일링
import tracemalloc

tracemalloc.start()

# 코드 실행
result = memory_intensive_function()

current, peak = tracemalloc.get_traced_memory()
print(f"Current memory usage: {current / 10**6:.1f} MB")
print(f"Peak memory usage: {peak / 10**6:.1f} MB")
tracemalloc.stop()

# 3. cProfile 사용
import cProfile
import pstats

profiler = cProfile.Profile()
profiler.enable()

# 프로파일링할 코드
workflow.invoke(initial_state)

profiler.disable()
stats = pstats.Stats(profiler).sort_stats('cumulative')
stats.print_stats(10)  # 상위 10개 함수 출력
```

## 모범 사례

### 에러 예방

1. **입력 검증**
```python
def validate_input(data):
    required_fields = ["prompt", "max_tokens"]
    for field in required_fields:
        if field not in data:
            raise ValueError(f"Missing required field: {field}")
    
    if not isinstance(data["max_tokens"], int) or data["max_tokens"] <= 0:
        raise ValueError("max_tokens must be a positive integer")
```

2. **타입 힌팅 사용**
```python
from typing import Dict, List, Optional

def process_messages(
    messages: List[BaseMessage],
    max_tokens: Optional[int] = None
) -> Dict[str, Any]:
    # 타입이 명확하여 에러 예방
    pass
```

3. **단위 테스트 작성**
```python
import pytest

def test_state_update():
    state = {"count": 0}
    result = increment_count(state)
    assert result["count"] == 1

def test_error_handling():
    with pytest.raises(ValueError):
        process_invalid_input({})
```

---

더 자세한 도움이 필요하면 [공식 문서](https://python.langchain.com/docs/get_started/introduction)나 [GitHub Issues](https://github.com/langchain-ai/langchain/issues)를 참조하세요.

[← 메인으로](../README.md)