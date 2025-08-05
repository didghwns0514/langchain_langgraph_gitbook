# 성능 최적화

## 개요

LangChain과 LangGraph 애플리케이션의 성능 최적화는 비용 절감, 응답 시간 단축, 사용자 경험 향상에 필수적입니다. 이 장에서는 다양한 최적화 기법과 모범 사례를 다룹니다.

## 성능 병목 지점 식별

### 프로파일링 도구

```python
import time
import functools
from typing import Callable, Any
import cProfile
import pstats
from dataclasses import dataclass
from collections import defaultdict

@dataclass
class PerformanceMetrics:
    """성능 메트릭"""
    function_name: str
    total_time: float
    call_count: int
    avg_time: float
    max_time: float
    min_time: float

class PerformanceProfiler:
    """성능 프로파일러"""
    
    def __init__(self):
        self.metrics = defaultdict(lambda: {
            "times": [],
            "count": 0
        })
    
    def profile(self, func: Callable) -> Callable:
        """함수 프로파일링 데코레이터"""
        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            start_time = time.perf_counter()
            
            try:
                result = await func(*args, **kwargs)
                return result
            finally:
                end_time = time.perf_counter()
                elapsed = end_time - start_time
                
                self.metrics[func.__name__]["times"].append(elapsed)
                self.metrics[func.__name__]["count"] += 1
        
        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs):
            start_time = time.perf_counter()
            
            try:
                result = func(*args, **kwargs)
                return result
            finally:
                end_time = time.perf_counter()
                elapsed = end_time - start_time
                
                self.metrics[func.__name__]["times"].append(elapsed)
                self.metrics[func.__name__]["count"] += 1
        
        return async_wrapper if asyncio.iscoroutinefunction(func) else sync_wrapper
    
    def get_report(self) -> List[PerformanceMetrics]:
        """성능 리포트 생성"""
        report = []
        
        for func_name, data in self.metrics.items():
            times = data["times"]
            if times:
                report.append(PerformanceMetrics(
                    function_name=func_name,
                    total_time=sum(times),
                    call_count=data["count"],
                    avg_time=sum(times) / len(times),
                    max_time=max(times),
                    min_time=min(times)
                ))
        
        return sorted(report, key=lambda x: x.total_time, reverse=True)

# 사용 예제
profiler = PerformanceProfiler()

@profiler.profile
async def expensive_operation():
    await asyncio.sleep(0.1)
    return "result"
```

### 병목 지점 분석

```python
class BottleneckAnalyzer:
    """병목 지점 분석기"""
    
    def __init__(self):
        self.checkpoints = {}
        self.flow_times = defaultdict(list)
    
    def checkpoint(self, name: str):
        """체크포인트 설정"""
        self.checkpoints[name] = time.perf_counter()
    
    def measure_between(self, start: str, end: str) -> float:
        """두 체크포인트 간 시간 측정"""
        if start in self.checkpoints and end in self.checkpoints:
            elapsed = self.checkpoints[end] - self.checkpoints[start]
            self.flow_times[f"{start}->{end}"].append(elapsed)
            return elapsed
        return 0.0
    
    def get_bottlenecks(self, threshold_percentile: float = 90) -> List[str]:
        """병목 지점 식별"""
        bottlenecks = []
        
        for flow, times in self.flow_times.items():
            if times:
                # 90 퍼센타일 이상의 시간이 걸리는 구간
                percentile_time = sorted(times)[int(len(times) * threshold_percentile / 100)]
                avg_time = sum(times) / len(times)
                
                if percentile_time > avg_time * 1.5:  # 평균의 1.5배 이상
                    bottlenecks.append({
                        "flow": flow,
                        "avg_time": avg_time,
                        "p90_time": percentile_time,
                        "samples": len(times)
                    })
        
        return sorted(bottlenecks, key=lambda x: x["p90_time"], reverse=True)
```

## 캐싱 전략

### 다층 캐싱

```python
from abc import ABC, abstractmethod
import redis
import pickle
import hashlib
from typing import Optional, Any, Union

class CacheLayer(ABC):
    """캐시 레이어 인터페이스"""
    
    @abstractmethod
    async def get(self, key: str) -> Optional[Any]:
        pass
    
    @abstractmethod
    async def set(self, key: str, value: Any, ttl: Optional[int] = None):
        pass
    
    @abstractmethod
    async def delete(self, key: str):
        pass

class MemoryCache(CacheLayer):
    """메모리 캐시 레이어"""
    
    def __init__(self, max_size: int = 1000):
        self.cache = {}
        self.max_size = max_size
        self.access_count = defaultdict(int)
    
    async def get(self, key: str) -> Optional[Any]:
        if key in self.cache:
            self.access_count[key] += 1
            return self.cache[key]["value"]
        return None
    
    async def set(self, key: str, value: Any, ttl: Optional[int] = None):
        if len(self.cache) >= self.max_size:
            # LRU 제거
            lru_key = min(self.access_count.keys(), key=lambda k: self.access_count[k])
            del self.cache[lru_key]
            del self.access_count[lru_key]
        
        self.cache[key] = {
            "value": value,
            "expires_at": time.time() + ttl if ttl else None
        }
    
    async def delete(self, key: str):
        self.cache.pop(key, None)
        self.access_count.pop(key, None)

class RedisCache(CacheLayer):
    """Redis 캐시 레이어"""
    
    def __init__(self, redis_client: redis.Redis):
        self.client = redis_client
    
    async def get(self, key: str) -> Optional[Any]:
        value = await self.client.get(key)
        if value:
            return pickle.loads(value)
        return None
    
    async def set(self, key: str, value: Any, ttl: Optional[int] = None):
        serialized = pickle.dumps(value)
        if ttl:
            await self.client.setex(key, ttl, serialized)
        else:
            await self.client.set(key, serialized)
    
    async def delete(self, key: str):
        await self.client.delete(key)

class MultiLayerCache:
    """다층 캐시 시스템"""
    
    def __init__(self, layers: List[CacheLayer]):
        self.layers = layers
    
    async def get(self, key: str) -> Optional[Any]:
        """캐시에서 값 가져오기 (상위 레이어부터)"""
        for i, layer in enumerate(self.layers):
            value = await layer.get(key)
            if value is not None:
                # 상위 레이어에도 캐싱
                for j in range(i):
                    await self.layers[j].set(key, value)
                return value
        return None
    
    async def set(self, key: str, value: Any, ttl: Optional[int] = None):
        """모든 레이어에 값 설정"""
        tasks = [layer.set(key, value, ttl) for layer in self.layers]
        await asyncio.gather(*tasks)
    
    def cache_key(self, *args, **kwargs) -> str:
        """캐시 키 생성"""
        key_data = pickle.dumps((args, sorted(kwargs.items())))
        return hashlib.sha256(key_data).hexdigest()

# 사용 예제
cache = MultiLayerCache([
    MemoryCache(max_size=100),
    RedisCache(redis.Redis())
])

@cache_decorator(cache)
async def expensive_llm_call(prompt: str) -> str:
    # 비용이 많이 드는 LLM 호출
    pass
```

### 지능형 캐싱

```python
class SmartCache:
    """지능형 캐싱 시스템"""
    
    def __init__(self, cache: MultiLayerCache):
        self.cache = cache
        self.hit_rate = defaultdict(int)
        self.miss_rate = defaultdict(int)
        self.cost_saved = defaultdict(float)
    
    async def get_or_compute(
        self,
        key: str,
        compute_func: Callable,
        cost: float = 0.0,
        ttl: Optional[int] = None,
        cache_condition: Optional[Callable] = None
    ) -> Any:
        """캐시에서 가져오거나 계산"""
        
        # 캐시 확인
        cached_value = await self.cache.get(key)
        if cached_value is not None:
            self.hit_rate[key] += 1
            self.cost_saved[key] += cost
            return cached_value
        
        # 계산
        self.miss_rate[key] += 1
        result = await compute_func()
        
        # 캐싱 조건 확인
        should_cache = True
        if cache_condition:
            should_cache = cache_condition(result)
        
        if should_cache:
            await self.cache.set(key, result, ttl)
        
        return result
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """캐시 통계"""
        total_hits = sum(self.hit_rate.values())
        total_misses = sum(self.miss_rate.values())
        total_requests = total_hits + total_misses
        
        return {
            "hit_rate": total_hits / total_requests if total_requests > 0 else 0,
            "total_cost_saved": sum(self.cost_saved.values()),
            "hot_keys": sorted(
                self.hit_rate.items(),
                key=lambda x: x[1],
                reverse=True
            )[:10]
        }
```

## 병렬 처리와 동시성

### 동적 병렬화

```python
class DynamicParallelizer:
    """동적 병렬 처리기"""
    
    def __init__(self, max_workers: int = 10):
        self.max_workers = max_workers
        self.semaphore = asyncio.Semaphore(max_workers)
        self.performance_history = defaultdict(list)
    
    async def parallel_map(
        self,
        func: Callable,
        items: List[Any],
        batch_size: Optional[int] = None
    ) -> List[Any]:
        """동적 배치 크기로 병렬 처리"""
        
        if batch_size is None:
            # 성능 히스토리 기반 최적 배치 크기 결정
            batch_size = self._calculate_optimal_batch_size(len(items))
        
        results = []
        batches = [items[i:i + batch_size] for i in range(0, len(items), batch_size)]
        
        start_time = time.perf_counter()
        
        # 배치 병렬 처리
        batch_results = await asyncio.gather(*[
            self._process_batch(func, batch) for batch in batches
        ])
        
        # 결과 평탄화
        for batch_result in batch_results:
            results.extend(batch_result)
        
        # 성능 기록
        elapsed = time.perf_counter() - start_time
        self.performance_history[len(items)].append({
            "batch_size": batch_size,
            "time": elapsed,
            "throughput": len(items) / elapsed
        })
        
        return results
    
    async def _process_batch(self, func: Callable, batch: List[Any]) -> List[Any]:
        """배치 처리"""
        async with self.semaphore:
            tasks = [func(item) for item in batch]
            return await asyncio.gather(*tasks)
    
    def _calculate_optimal_batch_size(self, total_items: int) -> int:
        """최적 배치 크기 계산"""
        if not self.performance_history:
            return min(10, total_items)
        
        # 유사한 크기의 작업에서 최고 처리량을 보인 배치 크기 선택
        similar_sizes = [
            perf for size, perfs in self.performance_history.items()
            if 0.5 * total_items <= size <= 1.5 * total_items
            for perf in perfs
        ]
        
        if similar_sizes:
            best = max(similar_sizes, key=lambda x: x["throughput"])
            return best["batch_size"]
        
        return min(self.max_workers, total_items)
```

### 파이프라인 병렬화

```python
class PipelineStage:
    """파이프라인 스테이지"""
    
    def __init__(self, name: str, func: Callable, concurrency: int = 1):
        self.name = name
        self.func = func
        self.concurrency = concurrency
        self.input_queue = asyncio.Queue()
        self.output_queue = asyncio.Queue()
        self.workers = []
    
    async def start(self):
        """스테이지 시작"""
        for i in range(self.concurrency):
            worker = asyncio.create_task(self._worker(i))
            self.workers.append(worker)
    
    async def stop(self):
        """스테이지 중지"""
        for worker in self.workers:
            worker.cancel()
    
    async def _worker(self, worker_id: int):
        """워커 프로세스"""
        while True:
            try:
                item = await self.input_queue.get()
                if item is None:  # 종료 신호
                    await self.output_queue.put(None)
                    break
                
                result = await self.func(item)
                await self.output_queue.put(result)
                
            except Exception as e:
                await self.output_queue.put({"error": str(e), "item": item})

class Pipeline:
    """파이프라인"""
    
    def __init__(self):
        self.stages = []
    
    def add_stage(self, stage: PipelineStage):
        """스테이지 추가"""
        if self.stages:
            # 이전 스테이지의 출력을 현재 스테이지의 입력으로 연결
            prev_stage = self.stages[-1]
            stage.input_queue = prev_stage.output_queue
        
        self.stages.append(stage)
        return self
    
    async def process(self, items: List[Any]) -> List[Any]:
        """파이프라인 처리"""
        # 모든 스테이지 시작
        for stage in self.stages:
            await stage.start()
        
        # 첫 번째 스테이지에 아이템 주입
        first_stage = self.stages[0]
        for item in items:
            await first_stage.input_queue.put(item)
        
        # 종료 신호
        await first_stage.input_queue.put(None)
        
        # 결과 수집
        results = []
        last_stage = self.stages[-1]
        
        while True:
            result = await last_stage.output_queue.get()
            if result is None:
                break
            results.append(result)
        
        # 모든 스테이지 중지
        for stage in self.stages:
            await stage.stop()
        
        return results
```

## 메모리 최적화

### 스트리밍과 청크 처리

```python
class MemoryEfficientProcessor:
    """메모리 효율적인 처리기"""
    
    def __init__(self, chunk_size: int = 1000):
        self.chunk_size = chunk_size
    
    async def process_large_dataset(
        self,
        data_source: AsyncIterator[Any],
        processor: Callable,
        result_handler: Callable
    ):
        """대용량 데이터셋 처리"""
        chunk = []
        processed_count = 0
        
        async for item in data_source:
            chunk.append(item)
            
            if len(chunk) >= self.chunk_size:
                # 청크 처리
                results = await self._process_chunk(chunk, processor)
                await result_handler(results)
                
                processed_count += len(chunk)
                chunk = []
                
                # 메모리 정리
                if processed_count % (self.chunk_size * 10) == 0:
                    import gc
                    gc.collect()
        
        # 남은 청크 처리
        if chunk:
            results = await self._process_chunk(chunk, processor)
            await result_handler(results)
    
    async def _process_chunk(self, chunk: List[Any], processor: Callable) -> List[Any]:
        """청크 처리"""
        return await asyncio.gather(*[processor(item) for item in chunk])
```

### 객체 풀링

```python
class ObjectPool:
    """객체 풀"""
    
    def __init__(self, factory: Callable, max_size: int = 10):
        self.factory = factory
        self.max_size = max_size
        self.available = asyncio.Queue(maxsize=max_size)
        self.in_use = set()
    
    async def acquire(self) -> Any:
        """객체 획득"""
        try:
            # 사용 가능한 객체 가져오기
            obj = self.available.get_nowait()
        except asyncio.QueueEmpty:
            # 새 객체 생성
            if len(self.in_use) < self.max_size:
                obj = await self.factory()
            else:
                # 최대 크기 도달 - 대기
                obj = await self.available.get()
        
        self.in_use.add(id(obj))
        return obj
    
    async def release(self, obj: Any):
        """객체 반환"""
        obj_id = id(obj)
        if obj_id in self.in_use:
            self.in_use.remove(obj_id)
            
            try:
                self.available.put_nowait(obj)
            except asyncio.QueueFull:
                # 풀이 가득 참 - 객체 파괴
                if hasattr(obj, 'close'):
                    await obj.close()

# LLM 연결 풀
class LLMConnectionPool:
    """LLM 연결 풀"""
    
    def __init__(self, model: str, max_connections: int = 5):
        self.pool = ObjectPool(
            factory=lambda: ChatOpenAI(model=model),
            max_size=max_connections
        )
    
    @contextlib.asynccontextmanager
    async def get_connection(self):
        """연결 컨텍스트 매니저"""
        conn = await self.pool.acquire()
        try:
            yield conn
        finally:
            await self.pool.release(conn)
```

## 토큰 최적화

### 프롬프트 압축

```python
class PromptOptimizer:
    """프롬프트 최적화기"""
    
    def __init__(self, model: str = "gpt-3.5-turbo"):
        self.encoding = tiktoken.encoding_for_model(model)
        self.token_limit = 4000
    
    def compress_prompt(self, prompt: str, preserve_ratio: float = 0.8) -> str:
        """프롬프트 압축"""
        tokens = self.encoding.encode(prompt)
        
        if len(tokens) <= self.token_limit:
            return prompt
        
        # 문장 단위로 분리
        sentences = prompt.split('.')
        sentence_tokens = [
            (s, len(self.encoding.encode(s))) for s in sentences
        ]
        
        # 중요도 점수 계산
        scored_sentences = self._score_sentences(sentence_tokens)
        
        # 토큰 한계 내에서 중요한 문장 선택
        selected = []
        current_tokens = 0
        target_tokens = int(self.token_limit * preserve_ratio)
        
        for sentence, score, tokens in scored_sentences:
            if current_tokens + tokens <= target_tokens:
                selected.append(sentence)
                current_tokens += tokens
        
        return '. '.join(selected)
    
    def _score_sentences(self, sentence_tokens: List[Tuple[str, int]]) -> List[Tuple[str, float, int]]:
        """문장 중요도 점수 계산"""
        scored = []
        
        for i, (sentence, tokens) in enumerate(sentence_tokens):
            # 위치 기반 점수 (처음과 끝이 중요)
            position_score = 1.0 if i < 2 or i >= len(sentence_tokens) - 2 else 0.5
            
            # 길이 기반 점수 (너무 짧거나 긴 문장은 제외)
            length_score = 1.0 if 10 < tokens < 50 else 0.5
            
            # 키워드 기반 점수
            keyword_score = self._calculate_keyword_score(sentence)
            
            total_score = position_score * 0.3 + length_score * 0.2 + keyword_score * 0.5
            scored.append((sentence, total_score, tokens))
        
        return sorted(scored, key=lambda x: x[1], reverse=True)
```

### 동적 컨텍스트 관리

```python
class DynamicContextManager:
    """동적 컨텍스트 관리자"""
    
    def __init__(self, max_context_length: int = 3000):
        self.max_context_length = max_context_length
        self.context_buffer = deque()
        self.importance_scores = {}
    
    def add_to_context(self, content: str, importance: float = 1.0):
        """컨텍스트에 추가"""
        entry = {
            "content": content,
            "importance": importance,
            "timestamp": time.time(),
            "tokens": len(tiktoken.get_encoding("cl100k_base").encode(content))
        }
        
        self.context_buffer.append(entry)
        self._optimize_context()
    
    def _optimize_context(self):
        """컨텍스트 최적화"""
        total_tokens = sum(entry["tokens"] for entry in self.context_buffer)
        
        while total_tokens > self.max_context_length and len(self.context_buffer) > 1:
            # 가장 덜 중요한 항목 제거
            min_importance_idx = min(
                range(len(self.context_buffer)),
                key=lambda i: self._calculate_priority(self.context_buffer[i])
            )
            
            removed = self.context_buffer[min_importance_idx]
            del self.context_buffer[min_importance_idx]
            total_tokens -= removed["tokens"]
    
    def _calculate_priority(self, entry: Dict) -> float:
        """우선순위 계산"""
        # 중요도와 최신성을 고려
        age = time.time() - entry["timestamp"]
        recency_score = 1.0 / (1.0 + age / 3600)  # 1시간 기준
        
        return entry["importance"] * recency_score
    
    def get_context(self) -> str:
        """현재 컨텍스트 반환"""
        return "\n".join(entry["content"] for entry in self.context_buffer)
```

## 모델 최적화

### 모델 양자화

```python
class ModelQuantizer:
    """모델 양자화"""
    
    def __init__(self):
        self.quantization_levels = {
            "int8": self._quantize_int8,
            "int4": self._quantize_int4,
            "dynamic": self._dynamic_quantization
        }
    
    async def quantize_model(
        self,
        model_path: str,
        quantization: str = "int8"
    ) -> Any:
        """모델 양자화"""
        if quantization not in self.quantization_levels:
            raise ValueError(f"Unsupported quantization: {quantization}")
        
        return await self.quantization_levels[quantization](model_path)
    
    async def _quantize_int8(self, model_path: str):
        """INT8 양자화"""
        # 실제 구현은 사용하는 프레임워크에 따라 다름
        # 예: PyTorch, TensorFlow, ONNX 등
        pass
    
    def benchmark_quantized_model(
        self,
        original_model,
        quantized_model,
        test_inputs: List[str]
    ) -> Dict[str, Any]:
        """양자화된 모델 벤치마크"""
        results = {
            "size_reduction": self._calculate_size_reduction(original_model, quantized_model),
            "speed_improvement": 0,
            "accuracy_loss": 0
        }
        
        # 속도 테스트
        original_times = []
        quantized_times = []
        
        for input_text in test_inputs:
            # 원본 모델
            start = time.perf_counter()
            original_output = original_model(input_text)
            original_times.append(time.perf_counter() - start)
            
            # 양자화 모델
            start = time.perf_counter()
            quantized_output = quantized_model(input_text)
            quantized_times.append(time.perf_counter() - start)
        
        results["speed_improvement"] = (
            sum(original_times) / sum(quantized_times) - 1
        ) * 100
        
        return results
```

### 모델 캐싱과 사전 로딩

```python
class ModelCache:
    """모델 캐시"""
    
    def __init__(self, cache_dir: str = "./model_cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self.loaded_models = {}
        self.model_usage = defaultdict(int)
        self.last_used = {}
    
    async def get_model(
        self,
        model_name: str,
        auto_unload: bool = True,
        max_loaded: int = 3
    ) -> Any:
        """모델 가져오기"""
        # 이미 로드된 경우
        if model_name in self.loaded_models:
            self.model_usage[model_name] += 1
            self.last_used[model_name] = time.time()
            return self.loaded_models[model_name]
        
        # 메모리 관리
        if auto_unload and len(self.loaded_models) >= max_loaded:
            await self._unload_least_used()
        
        # 모델 로드
        model = await self._load_model(model_name)
        self.loaded_models[model_name] = model
        self.model_usage[model_name] = 1
        self.last_used[model_name] = time.time()
        
        return model
    
    async def _unload_least_used(self):
        """가장 적게 사용된 모델 언로드"""
        if not self.loaded_models:
            return
        
        # LRU 정책
        least_used = min(
            self.loaded_models.keys(),
            key=lambda k: self.last_used.get(k, 0)
        )
        
        del self.loaded_models[least_used]
        del self.model_usage[least_used]
        del self.last_used[least_used]
        
        # 메모리 정리
        import gc
        gc.collect()
```

## 실전 최적화 예제

```python
class OptimizedLangGraphWorkflow:
    """최적화된 LangGraph 워크플로우"""
    
    def __init__(self):
        # 성능 관련 설정
        self.cache = MultiLayerCache([
            MemoryCache(max_size=1000),
            RedisCache(redis.Redis())
        ])
        self.profiler = PerformanceProfiler()
        self.parallelizer = DynamicParallelizer(max_workers=10)
        self.context_manager = DynamicContextManager()
        self.model_cache = ModelCache()
        
        # 워크플로우 구성
        self.workflow = self._build_workflow()
    
    def _build_workflow(self) -> StateGraph:
        workflow = StateGraph(OptimizedState)
        
        # 최적화된 노드들
        workflow.add_node("preprocess", self._optimized_preprocess)
        workflow.add_node("process", self._optimized_process)
        workflow.add_node("postprocess", self._optimized_postprocess)
        
        # 엣지 설정
        workflow.set_entry_point("preprocess")
        workflow.add_edge("preprocess", "process")
        workflow.add_edge("process", "postprocess")
        workflow.add_edge("postprocess", END)
        
        return workflow.compile()
    
    @profiler.profile
    async def _optimized_preprocess(self, state: OptimizedState) -> Dict:
        """최적화된 전처리"""
        # 캐시 확인
        cache_key = self.cache.cache_key(state["input"])
        cached = await self.cache.get(cache_key)
        if cached:
            return {"preprocessed": cached}
        
        # 병렬 전처리
        items = state["input"].split("\n")
        results = await self.parallelizer.parallel_map(
            self._preprocess_item,
            items
        )
        
        # 결과 캐싱
        await self.cache.set(cache_key, results, ttl=3600)
        
        return {"preprocessed": results}
    
    @profiler.profile
    async def _optimized_process(self, state: OptimizedState) -> Dict:
        """최적화된 처리"""
        # 동적 컨텍스트 관리
        for item in state["preprocessed"]:
            self.context_manager.add_to_context(
                item,
                importance=self._calculate_importance(item)
            )
        
        # 최적화된 프롬프트
        context = self.context_manager.get_context()
        optimizer = PromptOptimizer()
        optimized_prompt = optimizer.compress_prompt(context)
        
        # 모델 선택 및 실행
        model = await self.model_cache.get_model("gpt-3.5-turbo")
        
        # 스트리밍 처리
        results = []
        async for chunk in model.astream(optimized_prompt):
            results.append(chunk.content)
        
        return {"processed": "".join(results)}
    
    def get_performance_report(self) -> Dict[str, Any]:
        """성능 리포트"""
        return {
            "profiling": self.profiler.get_report(),
            "cache_stats": self.cache.get_cache_stats(),
            "model_usage": dict(self.model_cache.model_usage)
        }
```

## 모니터링과 알림

```python
class PerformanceMonitor:
    """성능 모니터"""
    
    def __init__(self):
        self.metrics = defaultdict(list)
        self.alerts = []
        self.thresholds = {
            "response_time": 5.0,  # 초
            "memory_usage": 0.8,   # 80%
            "error_rate": 0.05     # 5%
        }
    
    async def monitor(self, metric_name: str, value: float):
        """메트릭 모니터링"""
        self.metrics[metric_name].append({
            "value": value,
            "timestamp": time.time()
        })
        
        # 임계값 확인
        if metric_name in self.thresholds:
            if value > self.thresholds[metric_name]:
                await self._trigger_alert(metric_name, value)
    
    async def _trigger_alert(self, metric_name: str, value: float):
        """알림 트리거"""
        alert = {
            "metric": metric_name,
            "value": value,
            "threshold": self.thresholds[metric_name],
            "timestamp": time.time()
        }
        
        self.alerts.append(alert)
        
        # 알림 발송 (이메일, Slack 등)
        await self._send_notification(alert)
```

## 모범 사례

### 1. 측정 가능한 목표 설정

```python
PERFORMANCE_TARGETS = {
    "response_time_p95": 2.0,      # 95 퍼센타일 2초 이내
    "throughput": 100,             # 초당 100 요청
    "memory_usage": 4 * 1024,      # 4GB 이내
    "cost_per_request": 0.01       # 요청당 $0.01 이내
}
```

### 2. 점진적 최적화

```python
def optimization_stages():
    """단계별 최적화"""
    return [
        ("캐싱 구현", implement_caching),
        ("병렬 처리", enable_parallelization),
        ("프롬프트 최적화", optimize_prompts),
        ("모델 선택", optimize_model_selection),
        ("인프라 스케일링", scale_infrastructure)
    ]
```

### 3. 지속적인 모니터링

```python
async def continuous_optimization():
    """지속적인 최적화"""
    monitor = PerformanceMonitor()
    
    while True:
        # 성능 메트릭 수집
        metrics = await collect_metrics()
        
        # 모니터링
        for name, value in metrics.items():
            await monitor.monitor(name, value)
        
        # 자동 최적화
        if metrics["response_time"] > PERFORMANCE_TARGETS["response_time_p95"]:
            await auto_scale_resources()
        
        await asyncio.sleep(60)  # 1분마다
```

## 요약

- 프로파일링으로 병목 지점 식별
- 다층 캐싱으로 응답 시간 단축
- 병렬 처리로 처리량 향상
- 메모리 최적화로 대규모 처리 가능
- 토큰 최적화로 비용 절감
- 지속적인 모니터링과 개선

---

[← 메인으로](../README.md)