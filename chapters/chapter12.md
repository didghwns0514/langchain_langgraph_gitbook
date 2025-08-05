# Chapter 12: 베스트 프랙티스와 고급 패턴

## 학습 목표

이 장을 마치면 다음을 할 수 있게 됩니다:
- LangChain/LangGraph 개발의 베스트 프랙티스 적용하기
- 고급 디자인 패턴 활용하기
- 일반적인 함정 피하기
- 성능과 비용 최적화하기

## 12.1 아키텍처 베스트 프랙티스

### 모듈화와 재사용성

```python
from abc import ABC, abstractmethod
from typing import Generic, TypeVar, Dict, Any
from langgraph.graph import StateGraph

# 제네릭 상태 타입
StateType = TypeVar('StateType', bound=Dict[str, Any])

class BaseAgent(ABC, Generic[StateType]):
    """재사용 가능한 베이스 에이전트"""
    
    def __init__(self, name: str, llm=None):
        self.name = name
        self.llm = llm
        self.metrics = {"calls": 0, "errors": 0, "latency": []}
    
    @abstractmethod
    async def process(self, state: StateType) -> StateType:
        """상태 처리 로직"""
        pass
    
    async def __call__(self, state: StateType) -> StateType:
        """메트릭 수집과 함께 처리"""
        import time
        
        start = time.time()
        self.metrics["calls"] += 1
        
        try:
            result = await self.process(state)
            self.metrics["latency"].append(time.time() - start)
            return result
        except Exception as e:
            self.metrics["errors"] += 1
            raise e
    
    def get_metrics(self) -> Dict:
        """메트릭 조회"""
        avg_latency = sum(self.metrics["latency"]) / len(self.metrics["latency"]) if self.metrics["latency"] else 0
        return {
            "name": self.name,
            "calls": self.metrics["calls"],
            "errors": self.metrics["errors"],
            "error_rate": self.metrics["errors"] / self.metrics["calls"] if self.metrics["calls"] > 0 else 0,
            "avg_latency": avg_latency
        }

# 구체적인 에이전트 구현
class SearchAgent(BaseAgent[Dict[str, Any]]):
    """검색 전문 에이전트"""
    
    async def process(self, state: Dict[str, Any]) -> Dict[str, Any]:
        query = state.get("query", "")
        
        # 검색 로직
        results = await self.perform_search(query)
        
        return {"search_results": results}
    
    async def perform_search(self, query: str) -> List[Dict]:
        # 실제 검색 구현
        pass

# 에이전트 팩토리
class AgentFactory:
    """에이전트 생성 팩토리"""
    
    _agents = {
        "search": SearchAgent,
        "summarizer": SummarizerAgent,
        "analyzer": AnalyzerAgent
    }
    
    @classmethod
    def create(cls, agent_type: str, **kwargs) -> BaseAgent:
        """에이전트 생성"""
        if agent_type not in cls._agents:
            raise ValueError(f"Unknown agent type: {agent_type}")
        
        agent_class = cls._agents[agent_type]
        return agent_class(**kwargs)
    
    @classmethod
    def register(cls, agent_type: str, agent_class: Type[BaseAgent]):
        """새 에이전트 타입 등록"""
        cls._agents[agent_type] = agent_class
```

### 의존성 주입

```python
from typing import Protocol, Optional
from dataclasses import dataclass

# 프로토콜 정의
class LLMProtocol(Protocol):
    """LLM 인터페이스"""
    async def invoke(self, prompt: str) -> str: ...

class VectorStoreProtocol(Protocol):
    """벡터 스토어 인터페이스"""
    async def search(self, query: str, k: int) -> List[Dict]: ...

class CacheProtocol(Protocol):
    """캐시 인터페이스"""
    async def get(self, key: str) -> Optional[Any]: ...
    async def set(self, key: str, value: Any): ...

# 의존성 컨테이너
@dataclass
class Dependencies:
    """의존성 컨테이너"""
    llm: LLMProtocol
    vector_store: VectorStoreProtocol
    cache: CacheProtocol
    
    @classmethod
    def create_default(cls) -> "Dependencies":
        """기본 의존성 생성"""
        from langchain_openai import ChatOpenAI
        from langchain_community.vectorstores import Chroma
        from .cache import RedisCache
        
        return cls(
            llm=ChatOpenAI(model="gpt-4"),
            vector_store=Chroma(),
            cache=RedisCache()
        )

# 의존성 주입을 사용하는 워크플로우
class RAGWorkflow:
    """의존성 주입을 사용하는 RAG 워크플로우"""
    
    def __init__(self, dependencies: Dependencies):
        self.deps = dependencies
        self.workflow = self._build_workflow()
    
    def _build_workflow(self) -> StateGraph:
        workflow = StateGraph(RAGState)
        
        # 의존성을 주입받은 노드들
        workflow.add_node(
            "retrieve",
            lambda state: self.retrieve_documents(state)
        )
        workflow.add_node(
            "generate",
            lambda state: self.generate_response(state)
        )
        
        return workflow
    
    async def retrieve_documents(self, state: RAGState) -> Dict:
        """문서 검색"""
        # 캐시 확인
        cache_key = f"search:{state['query']}"
        cached = await self.deps.cache.get(cache_key)
        
        if cached:
            return {"documents": cached}
        
        # 벡터 스토어 검색
        docs = await self.deps.vector_store.search(
            state["query"], 
            k=5
        )
        
        # 캐시 저장
        await self.deps.cache.set(cache_key, docs)
        
        return {"documents": docs}
```

### 에러 처리와 복구

```python
from typing import Optional, Callable, Any
import asyncio
from functools import wraps

class RetryConfig:
    """재시도 설정"""
    def __init__(
        self,
        max_attempts: int = 3,
        initial_delay: float = 1.0,
        max_delay: float = 60.0,
        exponential_base: float = 2.0,
        jitter: bool = True
    ):
        self.max_attempts = max_attempts
        self.initial_delay = initial_delay
        self.max_delay = max_delay
        self.exponential_base = exponential_base
        self.jitter = jitter

def with_retry(config: RetryConfig = RetryConfig()):
    """재시도 데코레이터"""
    def decorator(func: Callable):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            last_exception = None
            
            for attempt in range(config.max_attempts):
                try:
                    return await func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    
                    if attempt == config.max_attempts - 1:
                        break
                    
                    # 지수 백오프
                    delay = min(
                        config.initial_delay * (config.exponential_base ** attempt),
                        config.max_delay
                    )
                    
                    # 지터 추가
                    if config.jitter:
                        import random
                        delay *= (0.5 + random.random())
                    
                    await asyncio.sleep(delay)
            
            raise last_exception
        
        return wrapper
    return decorator

# 에러 처리를 포함한 노드
class ResilientNode:
    """복원력 있는 노드"""
    
    def __init__(self, name: str, fallback_handler: Optional[Callable] = None):
        self.name = name
        self.fallback_handler = fallback_handler
    
    @with_retry(RetryConfig(max_attempts=3))
    async def process(self, state: Dict) -> Dict:
        """재시도 로직이 포함된 처리"""
        try:
            # 메인 로직
            return await self._main_logic(state)
        except Exception as e:
            if self.fallback_handler:
                # 폴백 처리
                return await self.fallback_handler(state, e)
            raise
    
    async def _main_logic(self, state: Dict) -> Dict:
        """메인 처리 로직"""
        # 실제 처리 구현
        pass

# 회로 차단기 패턴
class CircuitBreaker:
    """회로 차단기 구현"""
    
    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: float = 60.0,
        expected_exception: type = Exception
    ):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.expected_exception = expected_exception
        self.failure_count = 0
        self.last_failure_time = None
        self.state = "CLOSED"  # CLOSED, OPEN, HALF_OPEN
    
    async def call(self, func: Callable, *args, **kwargs):
        """회로 차단기를 통한 호출"""
        if self.state == "OPEN":
            if self._should_attempt_reset():
                self.state = "HALF_OPEN"
            else:
                raise Exception("Circuit breaker is OPEN")
        
        try:
            result = await func(*args, **kwargs)
            self._on_success()
            return result
        except self.expected_exception as e:
            self._on_failure()
            raise e
    
    def _should_attempt_reset(self) -> bool:
        """리셋 시도 여부"""
        import time
        return (
            self.last_failure_time and
            time.time() - self.last_failure_time >= self.recovery_timeout
        )
    
    def _on_success(self):
        """성공 시 처리"""
        self.failure_count = 0
        self.state = "CLOSED"
    
    def _on_failure(self):
        """실패 시 처리"""
        import time
        self.failure_count += 1
        self.last_failure_time = time.time()
        
        if self.failure_count >= self.failure_threshold:
            self.state = "OPEN"
```

## 12.2 상태 관리 패턴

### 불변 상태 패턴

```python
from typing import TypedDict, Annotated, FrozenSet
from dataclasses import dataclass, replace
import operator

# 불변 상태 클래스
@dataclass(frozen=True)
class ImmutableState:
    """불변 상태 구현"""
    messages: tuple = ()
    metadata: FrozenSet = frozenset()
    
    def add_message(self, message: str) -> "ImmutableState":
        """메시지 추가 (새 인스턴스 반환)"""
        return replace(
            self,
            messages=self.messages + (message,)
        )
    
    def update_metadata(self, key: str, value: Any) -> "ImmutableState":
        """메타데이터 업데이트"""
        # 기존 메타데이터를 dict로 변환
        meta_dict = dict(self.metadata)
        meta_dict[key] = value
        
        # 새 frozenset 생성
        return replace(
            self,
            metadata=frozenset(meta_dict.items())
        )

# 상태 버전 관리
class VersionedState(TypedDict):
    """버전 관리가 포함된 상태"""
    version: int
    data: Dict[str, Any]
    history: List[Dict[str, Any]]
    
def versioned_update(state: VersionedState, updates: Dict) -> VersionedState:
    """버전이 관리되는 상태 업데이트"""
    # 현재 상태를 히스토리에 추가
    new_history = state["history"].copy()
    new_history.append({
        "version": state["version"],
        "data": state["data"].copy(),
        "timestamp": datetime.now().isoformat()
    })
    
    # 새 상태 생성
    new_data = state["data"].copy()
    new_data.update(updates)
    
    return {
        "version": state["version"] + 1,
        "data": new_data,
        "history": new_history[-10:]  # 최근 10개만 유지
    }
```

### 상태 유효성 검증

```python
from pydantic import BaseModel, validator, Field
from typing import List, Optional

class ValidatedState(BaseModel):
    """Pydantic을 사용한 상태 검증"""
    
    query: str = Field(..., min_length=1, max_length=500)
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(1000, ge=1, le=4000)
    messages: List[str] = Field(default_factory=list)
    
    @validator('query')
    def validate_query(cls, v):
        """쿼리 검증"""
        if not v.strip():
            raise ValueError("Query cannot be empty")
        return v.strip()
    
    @validator('messages')
    def validate_messages(cls, v):
        """메시지 검증"""
        if len(v) > 100:
            raise ValueError("Too many messages (max 100)")
        return v
    
    class Config:
        # 추가 필드 허용
        extra = "allow"

# 상태 검증 미들웨어
class StateValidator:
    """상태 검증 미들웨어"""
    
    def __init__(self, state_model: Type[BaseModel]):
        self.state_model = state_model
    
    def validate(self, func: Callable) -> Callable:
        """검증 데코레이터"""
        @wraps(func)
        async def wrapper(state: Dict) -> Dict:
            # 입력 검증
            validated_state = self.state_model(**state)
            
            # 함수 실행
            result = await func(validated_state.dict())
            
            # 출력 검증
            if isinstance(result, dict):
                # 부분 업데이트 검증
                updated_state = {**state, **result}
                self.state_model(**updated_state)
            
            return result
        
        return wrapper
```

### 상태 파티셔닝

```python
class PartitionedState(TypedDict):
    """파티션된 상태"""
    # 자주 변경되는 상태
    volatile: Dict[str, Any]
    
    # 거의 변경되지 않는 상태
    stable: Dict[str, Any]
    
    # 계산된 상태 (캐시)
    computed: Dict[str, Any]

class StatePartitioner:
    """상태 파티셔닝 관리자"""
    
    def __init__(self):
        self.volatile_keys = {"messages", "current_step", "temp_data"}
        self.stable_keys = {"user_id", "config", "settings"}
        self.computed_keys = {"summary", "analysis", "embeddings"}
    
    def partition(self, state: Dict) -> PartitionedState:
        """상태를 파티션으로 분할"""
        partitioned = {
            "volatile": {},
            "stable": {},
            "computed": {}
        }
        
        for key, value in state.items():
            if key in self.volatile_keys:
                partitioned["volatile"][key] = value
            elif key in self.stable_keys:
                partitioned["stable"][key] = value
            elif key in self.computed_keys:
                partitioned["computed"][key] = value
            else:
                # 기본적으로 volatile로 분류
                partitioned["volatile"][key] = value
        
        return PartitionedState(**partitioned)
    
    def merge(self, partitioned: PartitionedState) -> Dict:
        """파티션된 상태를 병합"""
        merged = {}
        merged.update(partitioned["stable"])
        merged.update(partitioned["computed"])
        merged.update(partitioned["volatile"])
        return merged
    
    def should_recompute(
        self, 
        old_state: PartitionedState, 
        new_state: PartitionedState
    ) -> bool:
        """재계산 필요 여부 확인"""
        # volatile이나 stable이 변경되면 재계산 필요
        return (
            old_state["volatile"] != new_state["volatile"] or
            old_state["stable"] != new_state["stable"]
        )
```

## 12.3 성능 최적화 패턴

### 지연 로딩과 스트리밍

```python
from typing import AsyncIterator, AsyncGenerator
import asyncio

class LazyLoader:
    """지연 로딩 구현"""
    
    def __init__(self):
        self._cache = {}
        self._loaders = {}
    
    def register_loader(self, key: str, loader: Callable):
        """로더 등록"""
        self._loaders[key] = loader
    
    async def get(self, key: str) -> Any:
        """지연 로딩으로 데이터 가져오기"""
        if key not in self._cache:
            if key not in self._loaders:
                raise KeyError(f"No loader registered for {key}")
            
            # 로딩 중복 방지
            if not hasattr(self, '_loading'):
                self._loading = {}
            
            if key not in self._loading:
                self._loading[key] = asyncio.create_task(
                    self._loaders[key]()
                )
            
            self._cache[key] = await self._loading[key]
            del self._loading[key]
        
        return self._cache[key]

# 스트리밍 응답 처리
class StreamingProcessor:
    """스트리밍 처리기"""
    
    async def process_stream(
        self, 
        input_stream: AsyncIterator[str]
    ) -> AsyncGenerator[str, None]:
        """스트림 처리"""
        buffer = ""
        
        async for chunk in input_stream:
            buffer += chunk
            
            # 완전한 문장이 있으면 처리
            while "." in buffer or "!" in buffer or "?" in buffer:
                # 문장 추출
                for delimiter in [".", "!", "?"]:
                    if delimiter in buffer:
                        idx = buffer.index(delimiter)
                        sentence = buffer[:idx + 1]
                        buffer = buffer[idx + 1:].lstrip()
                        
                        # 문장 처리 및 반환
                        processed = await self.process_sentence(sentence)
                        yield processed
                        break
        
        # 남은 버퍼 처리
        if buffer.strip():
            processed = await self.process_sentence(buffer)
            yield processed
    
    async def process_sentence(self, sentence: str) -> str:
        """문장 처리"""
        # 실제 처리 로직
        return sentence.upper()  # 예시
```

### 배치 처리와 파이프라이닝

```python
from typing import List, TypeVar, Generic
import asyncio
from collections import deque

T = TypeVar('T')
R = TypeVar('R')

class BatchProcessor(Generic[T, R]):
    """배치 처리기"""
    
    def __init__(
        self,
        process_func: Callable[[List[T]], List[R]],
        batch_size: int = 10,
        max_wait_time: float = 1.0
    ):
        self.process_func = process_func
        self.batch_size = batch_size
        self.max_wait_time = max_wait_time
        self.queue = deque()
        self.results = {}
        self._processor_task = None
    
    async def submit(self, item: T) -> R:
        """아이템 제출"""
        future = asyncio.Future()
        self.queue.append((item, future))
        
        # 처리기 시작
        if not self._processor_task:
            self._processor_task = asyncio.create_task(self._process_batches())
        
        return await future
    
    async def _process_batches(self):
        """배치 처리"""
        while True:
            batch = []
            futures = []
            
            # 배치 수집
            start_time = asyncio.get_event_loop().time()
            while len(batch) < self.batch_size:
                try:
                    timeout = self.max_wait_time - (
                        asyncio.get_event_loop().time() - start_time
                    )
                    
                    if timeout <= 0:
                        break
                    
                    # 큐에서 아이템 가져오기
                    await asyncio.wait_for(
                        self._wait_for_item(), 
                        timeout=timeout
                    )
                    
                    if self.queue:
                        item, future = self.queue.popleft()
                        batch.append(item)
                        futures.append(future)
                
                except asyncio.TimeoutError:
                    break
            
            if batch:
                # 배치 처리
                try:
                    results = await self.process_func(batch)
                    
                    # 결과 전달
                    for future, result in zip(futures, results):
                        future.set_result(result)
                
                except Exception as e:
                    # 에러 전달
                    for future in futures:
                        future.set_exception(e)
            
            # 큐가 비어있으면 종료
            if not self.queue:
                self._processor_task = None
                break
    
    async def _wait_for_item(self):
        """큐에 아이템이 들어올 때까지 대기"""
        while not self.queue:
            await asyncio.sleep(0.01)

# 파이프라인 처리
class Pipeline:
    """처리 파이프라인"""
    
    def __init__(self):
        self.stages = []
    
    def add_stage(self, name: str, processor: Callable):
        """스테이지 추가"""
        self.stages.append((name, processor))
        return self
    
    async def process(self, input_data: Any) -> Any:
        """파이프라인 처리"""
        result = input_data
        
        for stage_name, processor in self.stages:
            try:
                result = await processor(result)
            except Exception as e:
                raise Exception(f"Error in stage '{stage_name}': {str(e)}")
        
        return result
    
    async def process_parallel(self, input_data: List[Any]) -> List[Any]:
        """병렬 파이프라인 처리"""
        tasks = [
            self.process(item) 
            for item in input_data
        ]
        
        return await asyncio.gather(*tasks)
```

### 캐싱 전략

```python
from functools import lru_cache, wraps
from typing import Optional, Callable, Hashable
import hashlib
import pickle

class SmartCache:
    """스마트 캐싱 시스템"""
    
    def __init__(self, ttl: int = 3600, max_size: int = 1000):
        self.ttl = ttl
        self.max_size = max_size
        self.cache = {}
        self.access_count = {}
        self.last_access = {}
    
    def make_key(self, *args, **kwargs) -> str:
        """캐시 키 생성"""
        # 인자를 직렬화하여 해시
        key_data = pickle.dumps((args, sorted(kwargs.items())))
        return hashlib.md5(key_data).hexdigest()
    
    def get(self, key: str) -> Optional[Any]:
        """캐시에서 가져오기"""
        import time
        
        if key in self.cache:
            # TTL 확인
            if time.time() - self.last_access.get(key, 0) > self.ttl:
                del self.cache[key]
                return None
            
            # 접근 통계 업데이트
            self.access_count[key] = self.access_count.get(key, 0) + 1
            self.last_access[key] = time.time()
            
            return self.cache[key]
        
        return None
    
    def set(self, key: str, value: Any):
        """캐시에 저장"""
        import time
        
        # 캐시 크기 관리
        if len(self.cache) >= self.max_size:
            # LFU (Least Frequently Used) 제거
            self._evict_lfu()
        
        self.cache[key] = value
        self.access_count[key] = 1
        self.last_access[key] = time.time()
    
    def _evict_lfu(self):
        """가장 적게 사용된 항목 제거"""
        if not self.cache:
            return
        
        # 접근 횟수가 가장 적은 키 찾기
        min_key = min(
            self.access_count.keys(),
            key=lambda k: self.access_count[k]
        )
        
        del self.cache[min_key]
        del self.access_count[min_key]
        del self.last_access[min_key]

# 캐싱 데코레이터
def smart_cache(ttl: int = 3600, key_func: Optional[Callable] = None):
    """스마트 캐싱 데코레이터"""
    cache = SmartCache(ttl=ttl)
    
    def decorator(func: Callable):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            # 캐시 키 생성
            if key_func:
                cache_key = key_func(*args, **kwargs)
            else:
                cache_key = cache.make_key(*args, **kwargs)
            
            # 캐시 확인
            cached_result = cache.get(cache_key)
            if cached_result is not None:
                return cached_result
            
            # 함수 실행
            result = await func(*args, **kwargs)
            
            # 결과 캐싱
            cache.set(cache_key, result)
            
            return result
        
        # 캐시 제어 메서드 추가
        wrapper.cache = cache
        wrapper.clear_cache = lambda: cache.cache.clear()
        
        return wrapper
    
    return decorator
```

## 12.4 비용 최적화

### 토큰 사용량 최적화

```python
import tiktoken
from typing import List, Tuple

class TokenOptimizer:
    """토큰 사용 최적화"""
    
    def __init__(self, model: str = "gpt-3.5-turbo"):
        self.encoding = tiktoken.encoding_for_model(model)
        self.model = model
        self.cost_per_1k_tokens = {
            "gpt-3.5-turbo": {"input": 0.001, "output": 0.002},
            "gpt-4": {"input": 0.03, "output": 0.06}
        }
    
    def count_tokens(self, text: str) -> int:
        """토큰 수 계산"""
        return len(self.encoding.encode(text))
    
    def estimate_cost(
        self, 
        input_text: str, 
        expected_output_tokens: int = 500
    ) -> float:
        """비용 추정"""
        input_tokens = self.count_tokens(input_text)
        
        costs = self.cost_per_1k_tokens.get(self.model, {"input": 0, "output": 0})
        
        input_cost = (input_tokens / 1000) * costs["input"]
        output_cost = (expected_output_tokens / 1000) * costs["output"]
        
        return input_cost + output_cost
    
    def optimize_prompt(self, prompt: str, max_tokens: int = 2000) -> str:
        """프롬프트 최적화"""
        tokens = self.count_tokens(prompt)
        
        if tokens <= max_tokens:
            return prompt
        
        # 프롬프트 압축 전략
        optimized = prompt
        
        # 1. 중복 제거
        optimized = self._remove_duplicates(optimized)
        
        # 2. 불필요한 공백 제거
        optimized = " ".join(optimized.split())
        
        # 3. 여전히 크면 요약
        if self.count_tokens(optimized) > max_tokens:
            optimized = self._summarize_prompt(optimized, max_tokens)
        
        return optimized
    
    def _remove_duplicates(self, text: str) -> str:
        """중복 문장 제거"""
        sentences = text.split('.')
        unique_sentences = []
        seen = set()
        
        for sentence in sentences:
            sentence = sentence.strip()
            if sentence and sentence not in seen:
                seen.add(sentence)
                unique_sentences.append(sentence)
        
        return '. '.join(unique_sentences)
    
    def _summarize_prompt(self, prompt: str, max_tokens: int) -> str:
        """프롬프트 요약"""
        # 간단한 요약 전략: 처음과 끝 부분 유지
        tokens = self.encoding.encode(prompt)
        
        if len(tokens) <= max_tokens:
            return prompt
        
        # 처음 40%와 마지막 40% 유지
        start_tokens = int(max_tokens * 0.4)
        end_tokens = int(max_tokens * 0.4)
        
        start = self.encoding.decode(tokens[:start_tokens])
        end = self.encoding.decode(tokens[-end_tokens:])
        
        return f"{start}\n\n[... content truncated ...]\n\n{end}"

# 토큰 효율적인 체인
class TokenEfficientChain:
    """토큰 효율적인 체인"""
    
    def __init__(self, llm, token_optimizer: TokenOptimizer):
        self.llm = llm
        self.optimizer = token_optimizer
        self.token_usage = {"input": 0, "output": 0}
        self.cost_total = 0.0
    
    async def run(self, prompt: str) -> str:
        """최적화된 실행"""
        # 프롬프트 최적화
        optimized_prompt = self.optimizer.optimize_prompt(prompt)
        
        # 토큰 수 계산
        input_tokens = self.optimizer.count_tokens(optimized_prompt)
        self.token_usage["input"] += input_tokens
        
        # LLM 호출
        response = await self.llm.ainvoke(optimized_prompt)
        
        # 출력 토큰 계산
        output_tokens = self.optimizer.count_tokens(response.content)
        self.token_usage["output"] += output_tokens
        
        # 비용 계산
        cost = self.optimizer.estimate_cost(
            optimized_prompt, 
            output_tokens
        )
        self.cost_total += cost
        
        return response.content
    
    def get_usage_report(self) -> Dict:
        """사용량 리포트"""
        return {
            "token_usage": self.token_usage,
            "total_cost": self.cost_total,
            "average_input_tokens": self.token_usage["input"] / max(1, self.call_count),
            "average_output_tokens": self.token_usage["output"] / max(1, self.call_count)
        }
```

### 모델 선택 전략

```python
class ModelSelector:
    """작업에 따른 최적 모델 선택"""
    
    def __init__(self):
        self.models = {
            "simple": {
                "name": "gpt-3.5-turbo",
                "cost_per_1k": 0.002,
                "latency": 0.5,
                "quality": 0.7
            },
            "balanced": {
                "name": "gpt-3.5-turbo-16k",
                "cost_per_1k": 0.004,
                "latency": 0.7,
                "quality": 0.8
            },
            "advanced": {
                "name": "gpt-4",
                "cost_per_1k": 0.06,
                "latency": 2.0,
                "quality": 0.95
            }
        }
        
        self.task_requirements = {
            "summarization": {"quality": 0.7, "latency": 2.0, "cost": 0.01},
            "translation": {"quality": 0.8, "latency": 1.5, "cost": 0.02},
            "analysis": {"quality": 0.9, "latency": 5.0, "cost": 0.10},
            "creative": {"quality": 0.95, "latency": 10.0, "cost": 0.20}
        }
    
    def select_model(
        self, 
        task_type: str, 
        constraints: Optional[Dict] = None
    ) -> str:
        """작업에 맞는 모델 선택"""
        requirements = self.task_requirements.get(
            task_type, 
            {"quality": 0.8, "latency": 3.0, "cost": 0.05}
        )
        
        # 제약 조건 병합
        if constraints:
            requirements.update(constraints)
        
        # 점수 계산
        scores = {}
        for model_type, model_info in self.models.items():
            score = self._calculate_score(model_info, requirements)
            scores[model_type] = score
        
        # 최적 모델 선택
        best_model = max(scores.items(), key=lambda x: x[1])
        return self.models[best_model[0]]["name"]
    
    def _calculate_score(
        self, 
        model_info: Dict, 
        requirements: Dict
    ) -> float:
        """모델 점수 계산"""
        score = 0.0
        
        # 품질 점수 (가중치 0.5)
        if model_info["quality"] >= requirements["quality"]:
            score += 0.5
        else:
            score += 0.5 * (model_info["quality"] / requirements["quality"])
        
        # 지연시간 점수 (가중치 0.3)
        if model_info["latency"] <= requirements["latency"]:
            score += 0.3
        else:
            score += 0.3 * (requirements["latency"] / model_info["latency"])
        
        # 비용 점수 (가중치 0.2)
        if model_info["cost_per_1k"] <= requirements["cost"]:
            score += 0.2
        else:
            score += 0.2 * (requirements["cost"] / model_info["cost_per_1k"])
        
        return score
```

## 12.5 테스팅과 디버깅

### 통합 테스트 프레임워크

```python
import pytest
from typing import Dict, Any, List
import asyncio

class WorkflowTestCase:
    """워크플로우 테스트 케이스"""
    
    def __init__(self, name: str):
        self.name = name
        self.setup_funcs = []
        self.teardown_funcs = []
        self.assertions = []
    
    def setup(self, func: Callable):
        """셋업 함수 등록"""
        self.setup_funcs.append(func)
        return func
    
    def teardown(self, func: Callable):
        """티어다운 함수 등록"""
        self.teardown_funcs.append(func)
        return func
    
    def assert_state(self, key: str, expected: Any):
        """상태 검증 추가"""
        self.assertions.append(("state", key, expected))
        return self
    
    def assert_output(self, expected: Any):
        """출력 검증 추가"""
        self.assertions.append(("output", None, expected))
        return self
    
    async def run(self, workflow: StateGraph, initial_state: Dict) -> None:
        """테스트 실행"""
        # 셋업
        for setup_func in self.setup_funcs:
            await setup_func()
        
        try:
            # 워크플로우 실행
            result = await workflow.ainvoke(initial_state)
            
            # 검증
            for assert_type, key, expected in self.assertions:
                if assert_type == "state":
                    assert key in result, f"Key '{key}' not found in result"
                    assert result[key] == expected, f"Expected {expected}, got {result[key]}"
                elif assert_type == "output":
                    assert result == expected, f"Expected {expected}, got {result}"
        
        finally:
            # 티어다운
            for teardown_func in self.teardown_funcs:
                await teardown_func()

# 목(Mock) 에이전트
class MockAgent:
    """테스트용 목 에이전트"""
    
    def __init__(self, return_value: Any = None, side_effect: Any = None):
        self.return_value = return_value
        self.side_effect = side_effect
        self.call_count = 0
        self.call_args_list = []
    
    async def __call__(self, *args, **kwargs):
        """호출 처리"""
        self.call_count += 1
        self.call_args_list.append((args, kwargs))
        
        if self.side_effect:
            if callable(self.side_effect):
                return await self.side_effect(*args, **kwargs)
            else:
                raise self.side_effect
        
        return self.return_value
    
    def assert_called_once(self):
        """한 번만 호출되었는지 확인"""
        assert self.call_count == 1, f"Expected 1 call, got {self.call_count}"
    
    def assert_called_with(self, *args, **kwargs):
        """특정 인자로 호출되었는지 확인"""
        assert (args, kwargs) in self.call_args_list, "Not called with expected arguments"

# 워크플로우 테스트 헬퍼
class WorkflowTester:
    """워크플로우 테스트 헬퍼"""
    
    def __init__(self, workflow: StateGraph):
        self.workflow = workflow
        self.mocks = {}
    
    def mock_node(self, node_name: str, mock: MockAgent):
        """노드를 목으로 교체"""
        self.mocks[node_name] = mock
        # 실제 노드를 목으로 교체하는 로직
        return self
    
    async def test_path(
        self, 
        initial_state: Dict, 
        expected_path: List[str]
    ) -> None:
        """경로 테스트"""
        actual_path = []
        
        # 경로 추적을 위한 래퍼
        def track_node(node_name: str, original_func: Callable):
            async def wrapper(state):
                actual_path.append(node_name)
                return await original_func(state)
            return wrapper
        
        # 노드 래핑
        # ... 구현 ...
        
        # 실행
        await self.workflow.ainvoke(initial_state)
        
        # 경로 검증
        assert actual_path == expected_path, f"Expected path {expected_path}, got {actual_path}"
```

### 디버깅 도구

```python
import logging
from typing import Any, Dict, List
import json
from datetime import datetime

class WorkflowDebugger:
    """워크플로우 디버거"""
    
    def __init__(self, workflow: StateGraph):
        self.workflow = workflow
        self.breakpoints = set()
        self.watch_expressions = {}
        self.execution_history = []
        self.logger = logging.getLogger(__name__)
    
    def set_breakpoint(self, node_name: str) -> None:
        """브레이크포인트 설정"""
        self.breakpoints.add(node_name)
    
    def watch(self, name: str, expression: str) -> None:
        """관찰 표현식 추가"""
        self.watch_expressions[name] = expression
    
    async def debug_run(self, initial_state: Dict) -> Dict:
        """디버그 모드로 실행"""
        # 노드 래핑
        wrapped_workflow = self._wrap_nodes_for_debugging()
        
        # 실행
        try:
            result = await wrapped_workflow.ainvoke(initial_state)
            return result
        except Exception as e:
            self._handle_exception(e)
            raise
    
    def _wrap_nodes_for_debugging(self) -> StateGraph:
        """디버깅을 위해 노드 래핑"""
        # 각 노드를 디버깅 래퍼로 감싸기
        # ... 구현 ...
        pass
    
    async def _debug_wrapper(
        self, 
        node_name: str, 
        original_func: Callable, 
        state: Dict
    ) -> Dict:
        """디버깅 래퍼"""
        # 실행 전
        self.execution_history.append({
            "node": node_name,
            "timestamp": datetime.now().isoformat(),
            "state_before": state.copy(),
            "event": "enter"
        })
        
        # 브레이크포인트 확인
        if node_name in self.breakpoints:
            await self._handle_breakpoint(node_name, state)
        
        # 관찰 표현식 평가
        watches = self._evaluate_watches(state)
        if watches:
            self.logger.info(f"Watches at {node_name}: {watches}")
        
        # 노드 실행
        try:
            result = await original_func(state)
            
            # 실행 후
            self.execution_history.append({
                "node": node_name,
                "timestamp": datetime.now().isoformat(),
                "state_after": result,
                "event": "exit"
            })
            
            return result
            
        except Exception as e:
            # 에러 기록
            self.execution_history.append({
                "node": node_name,
                "timestamp": datetime.now().isoformat(),
                "error": str(e),
                "event": "error"
            })
            raise
    
    def _evaluate_watches(self, state: Dict) -> Dict:
        """관찰 표현식 평가"""
        results = {}
        
        for name, expression in self.watch_expressions.items():
            try:
                # 안전한 평가
                result = eval(expression, {"state": state})
                results[name] = result
            except Exception as e:
                results[name] = f"Error: {str(e)}"
        
        return results
    
    async def _handle_breakpoint(self, node_name: str, state: Dict) -> None:
        """브레이크포인트 처리"""
        print(f"\n🔴 Breakpoint hit at node: {node_name}")
        print(f"Current state: {json.dumps(state, indent=2)}")
        
        # 대화형 디버깅
        while True:
            command = input("(c)ontinue, (s)tep, (p)rint state, (w)atch: ")
            
            if command == "c":
                break
            elif command == "s":
                # 다음 노드에서도 중단
                break
            elif command == "p":
                print(json.dumps(state, indent=2))
            elif command.startswith("w "):
                # 관찰 표현식 추가
                expr = command[2:]
                self.watch("interactive", expr)
    
    def get_execution_trace(self) -> List[Dict]:
        """실행 추적 정보 반환"""
        return self.execution_history
    
    def visualize_execution(self) -> str:
        """실행 시각화"""
        # Mermaid 다이어그램 생성
        mermaid = "graph TD\n"
        
        for i, event in enumerate(self.execution_history):
            if event["event"] == "enter":
                if i + 1 < len(self.execution_history):
                    next_event = self.execution_history[i + 1]
                    if next_event["event"] == "exit":
                        mermaid += f"    {event['node']} --> "
        
        return mermaid
```

## 실습 프로젝트: 프로덕션 준비 시스템

```python
# production_system.py
from typing import Dict, Any, Optional
import asyncio
from dataclasses import dataclass
import structlog

@dataclass
class ProductionConfig:
    """프로덕션 설정"""
    environment: str = "production"
    max_retries: int = 3
    timeout: float = 30.0
    cache_ttl: int = 3600
    enable_monitoring: bool = True
    enable_caching: bool = True
    model_selection_strategy: str = "balanced"

class ProductionWorkflow:
    """프로덕션 준비가 된 워크플로우"""
    
    def __init__(self, config: ProductionConfig):
        self.config = config
        self.logger = structlog.get_logger()
        
        # 컴포넌트 초기화
        self.token_optimizer = TokenOptimizer()
        self.model_selector = ModelSelector()
        self.cache = SmartCache(ttl=config.cache_ttl)
        self.circuit_breaker = CircuitBreaker()
        
        # 워크플로우 설정
        self.workflow = self._build_workflow()
    
    def _build_workflow(self) -> StateGraph:
        """워크플로우 구성"""
        workflow = StateGraph(Dict[str, Any])
        
        # 미들웨어 체인
        middleware_chain = self._create_middleware_chain()
        
        # 노드 추가 (미들웨어 적용)
        for node_name, node_func in self.get_nodes().items():
            wrapped_func = middleware_chain(node_func)
            workflow.add_node(node_name, wrapped_func)
        
        # 엣지 설정
        self._setup_edges(workflow)
        
        return workflow.compile()
    
    def _create_middleware_chain(self) -> Callable:
        """미들웨어 체인 생성"""
        def middleware_chain(func: Callable) -> Callable:
            # 순서대로 미들웨어 적용
            
            # 1. 검증
            func = StateValidator(ValidatedState).validate(func)
            
            # 2. 캐싱
            if self.config.enable_caching:
                func = smart_cache(ttl=self.config.cache_ttl)(func)
            
            # 3. 재시도
            func = with_retry(
                RetryConfig(max_attempts=self.config.max_retries)
            )(func)
            
            # 4. 회로 차단기
            async def circuit_breaker_wrapper(*args, **kwargs):
                return await self.circuit_breaker.call(func, *args, **kwargs)
            func = circuit_breaker_wrapper
            
            # 5. 모니터링
            if self.config.enable_monitoring:
                func = self._monitoring_wrapper(func)
            
            # 6. 로깅
            func = self._logging_wrapper(func)
            
            return func
        
        return middleware_chain
    
    def _monitoring_wrapper(self, func: Callable) -> Callable:
        """모니터링 래퍼"""
        @wraps(func)
        async def wrapper(*args, **kwargs):
            import time
            start_time = time.time()
            
            try:
                result = await func(*args, **kwargs)
                
                # 메트릭 수집
                duration = time.time() - start_time
                await self._collect_metrics({
                    "function": func.__name__,
                    "duration": duration,
                    "status": "success"
                })
                
                return result
                
            except Exception as e:
                # 에러 메트릭
                duration = time.time() - start_time
                await self._collect_metrics({
                    "function": func.__name__,
                    "duration": duration,
                    "status": "error",
                    "error_type": type(e).__name__
                })
                raise
        
        return wrapper
    
    def _logging_wrapper(self, func: Callable) -> Callable:
        """로깅 래퍼"""
        @wraps(func)
        async def wrapper(state: Dict, *args, **kwargs):
            # 구조화된 로깅
            self.logger.info(
                "node_execution_start",
                node=func.__name__,
                state_keys=list(state.keys())
            )
            
            try:
                result = await func(state, *args, **kwargs)
                
                self.logger.info(
                    "node_execution_success",
                    node=func.__name__,
                    result_keys=list(result.keys()) if isinstance(result, dict) else None
                )
                
                return result
                
            except Exception as e:
                self.logger.error(
                    "node_execution_error",
                    node=func.__name__,
                    error=str(e),
                    error_type=type(e).__name__
                )
                raise
        
        return wrapper
    
    async def _collect_metrics(self, metrics: Dict) -> None:
        """메트릭 수집"""
        # 실제 메트릭 시스템으로 전송
        # 예: Prometheus, CloudWatch, DataDog 등
        pass
    
    def get_nodes(self) -> Dict[str, Callable]:
        """노드 정의"""
        return {
            "validate_input": self.validate_input_node,
            "select_model": self.select_model_node,
            "process": self.process_node,
            "validate_output": self.validate_output_node
        }
    
    async def validate_input_node(self, state: Dict) -> Dict:
        """입력 검증 노드"""
        # Pydantic 모델로 검증
        validated = ValidatedState(**state)
        return validated.dict()
    
    async def select_model_node(self, state: Dict) -> Dict:
        """모델 선택 노드"""
        task_type = state.get("task_type", "general")
        
        # 최적 모델 선택
        model_name = self.model_selector.select_model(
            task_type,
            constraints=state.get("constraints")
        )
        
        return {"selected_model": model_name}
    
    async def process_node(self, state: Dict) -> Dict:
        """메인 처리 노드"""
        # 토큰 최적화
        prompt = state.get("prompt", "")
        optimized_prompt = self.token_optimizer.optimize_prompt(prompt)
        
        # 처리
        # ... 실제 처리 로직 ...
        
        return {"result": "processed"}
    
    async def validate_output_node(self, state: Dict) -> Dict:
        """출력 검증 노드"""
        # 출력 검증 로직
        return state

# 사용 예시
if __name__ == "__main__":
    # 프로덕션 설정
    config = ProductionConfig(
        environment="production",
        max_retries=3,
        enable_monitoring=True,
        enable_caching=True
    )
    
    # 워크플로우 생성
    workflow = ProductionWorkflow(config)
    
    # 실행
    async def main():
        result = await workflow.workflow.ainvoke({
            "query": "Analyze this data",
            "task_type": "analysis"
        })
        print(result)
    
    asyncio.run(main())
```

## 실습 과제

1. 커스텀 미들웨어 시스템 구현
2. 분산 트레이싱 시스템 통합
3. A/B 테스팅 프레임워크 구축
4. 자동 스케일링 시스템 개발
5. 장애 복구 시스템 구현

## 요약

- 모듈화와 재사용성을 통한 유지보수성 향상
- 의존성 주입으로 테스트 가능한 코드 작성
- 에러 처리와 복구 전략으로 안정성 확보
- 성능 최적화로 효율적인 시스템 구축
- 비용 최적화로 경제적인 운영
- 철저한 테스팅과 디버깅으로 품질 보장

---

[← 이전: Chapter 11](chapter11.md) | [처음으로 →](../README.md)