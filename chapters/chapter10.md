# Chapter 10: 프로덕션 배포

## 학습 목표

이 장을 마치면 다음을 할 수 있게 됩니다:
- LangChain/LangGraph 애플리케이션을 프로덕션에 배포하기
- 확장성과 성능 최적화 구현하기
- 모니터링과 로깅 시스템 구축하기
- 보안 및 비용 관리 전략 수립하기

## 10.1 프로덕션 준비

### 배포 전 체크리스트

```python
class ProductionReadinessChecker:
    """프로덕션 준비 상태 검사"""
    
    def __init__(self):
        self.checks = {
            "code_quality": self.check_code_quality,
            "error_handling": self.check_error_handling,
            "performance": self.check_performance,
            "security": self.check_security,
            "monitoring": self.check_monitoring,
            "documentation": self.check_documentation
        }
        
    def run_all_checks(self) -> Dict[str, bool]:
        """모든 검사 실행"""
        results = {}
        
        for check_name, check_func in self.checks.items():
            try:
                results[check_name] = check_func()
            except Exception as e:
                results[check_name] = False
                print(f"Check {check_name} failed: {e}")
        
        return results
    
    def check_code_quality(self) -> bool:
        """코드 품질 검사"""
        checks = []
        
        # 타입 힌트 검사
        checks.append(self._has_type_hints())
        
        # 테스트 커버리지
        checks.append(self._test_coverage() > 80)
        
        # 린팅 통과
        checks.append(self._passes_linting())
        
        return all(checks)
    
    def check_error_handling(self) -> bool:
        """에러 처리 검사"""
        # 모든 노드에 try-except 구현 확인
        # 재시도 로직 확인
        # 폴백 메커니즘 확인
        return True
    
    def check_performance(self) -> bool:
        """성능 검사"""
        # 응답 시간 테스트
        # 동시 요청 처리 테스트
        # 메모리 사용량 테스트
        return True
```

### 환경 설정

```python
# config/settings.py
import os
from pydantic import BaseSettings, Field
from typing import Optional

class Settings(BaseSettings):
    """애플리케이션 설정"""
    
    # API Keys
    openai_api_key: str = Field(..., env="OPENAI_API_KEY")
    anthropic_api_key: Optional[str] = Field(None, env="ANTHROPIC_API_KEY")
    
    # Database
    database_url: str = Field(..., env="DATABASE_URL")
    redis_url: str = Field("redis://localhost:6379", env="REDIS_URL")
    
    # Application
    app_name: str = "LangChain Production App"
    environment: str = Field("development", env="ENVIRONMENT")
    debug: bool = Field(False, env="DEBUG")
    
    # Performance
    max_concurrent_requests: int = Field(100, env="MAX_CONCURRENT_REQUESTS")
    request_timeout: int = Field(30, env="REQUEST_TIMEOUT")
    
    # Security
    api_key_header: str = "X-API-Key"
    allowed_origins: list = ["*"]
    
    # Monitoring
    sentry_dsn: Optional[str] = Field(None, env="SENTRY_DSN")
    log_level: str = Field("INFO", env="LOG_LEVEL")
    
    class Config:
        env_file = ".env"
        case_sensitive = False

settings = Settings()
```

## 10.2 API 서버 구축

### FastAPI 서버

```python
# app/main.py
from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import asyncio
from typing import Optional
import uuid

from .models import ChatRequest, ChatResponse, TaskRequest, TaskResponse
from .dependencies import get_langchain_app, get_rate_limiter
from .middleware import LoggingMiddleware, AuthMiddleware

# FastAPI 앱 초기화
app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    docs_url="/docs" if settings.debug else None
)

# 미들웨어 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(LoggingMiddleware)
app.add_middleware(AuthMiddleware)

# 상태 저장소
task_store = {}

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(
    request: ChatRequest,
    langchain_app = Depends(get_langchain_app),
    rate_limiter = Depends(get_rate_limiter)
):
    """채팅 엔드포인트"""
    # 속도 제한 확인
    if not await rate_limiter.check_rate_limit(request.user_id):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    
    try:
        # LangChain 앱 실행
        result = await langchain_app.ainvoke({
            "messages": request.messages,
            "user_id": request.user_id,
            "session_id": request.session_id
        })
        
        return ChatResponse(
            message=result["response"],
            session_id=request.session_id,
            metadata=result.get("metadata", {})
        )
        
    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.post("/chat/stream")
async def chat_stream_endpoint(
    request: ChatRequest,
    langchain_app = Depends(get_langchain_app)
):
    """스트리밍 채팅 엔드포인트"""
    async def generate():
        try:
            async for chunk in langchain_app.astream({
                "messages": request.messages,
                "user_id": request.user_id
            }):
                yield f"data: {json.dumps(chunk)}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
    
    return StreamingResponse(
        generate(),
        media_type="text/event-stream"
    )

@app.post("/task", response_model=TaskResponse)
async def create_task(
    request: TaskRequest,
    background_tasks: BackgroundTasks,
    langchain_app = Depends(get_langchain_app)
):
    """비동기 작업 생성"""
    task_id = str(uuid.uuid4())
    
    # 백그라운드 작업 추가
    background_tasks.add_task(
        process_task,
        task_id,
        request,
        langchain_app
    )
    
    # 작업 상태 초기화
    task_store[task_id] = {
        "status": "pending",
        "created_at": datetime.now(),
        "request": request.dict()
    }
    
    return TaskResponse(
        task_id=task_id,
        status="pending",
        message="Task created successfully"
    )

@app.get("/task/{task_id}")
async def get_task_status(task_id: str):
    """작업 상태 조회"""
    if task_id not in task_store:
        raise HTTPException(status_code=404, detail="Task not found")
    
    return task_store[task_id]

async def process_task(task_id: str, request: TaskRequest, langchain_app):
    """백그라운드 작업 처리"""
    try:
        # 상태 업데이트
        task_store[task_id]["status"] = "processing"
        
        # 작업 실행
        result = await langchain_app.ainvoke({
            "task": request.task,
            "parameters": request.parameters
        })
        
        # 완료 상태 업데이트
        task_store[task_id].update({
            "status": "completed",
            "result": result,
            "completed_at": datetime.now()
        })
        
    except Exception as e:
        task_store[task_id].update({
            "status": "failed",
            "error": str(e),
            "failed_at": datetime.now()
        })
```

### 웹소켓 지원

```python
from fastapi import WebSocket, WebSocketDisconnect
from typing import Dict, Set
import json

# 연결 관리
class ConnectionManager:
    def __init__(self):
        self.active_connections: Dict[str, Set[WebSocket]] = {}
    
    async def connect(self, websocket: WebSocket, session_id: str):
        await websocket.accept()
        if session_id not in self.active_connections:
            self.active_connections[session_id] = set()
        self.active_connections[session_id].add(websocket)
    
    def disconnect(self, websocket: WebSocket, session_id: str):
        self.active_connections[session_id].discard(websocket)
        if not self.active_connections[session_id]:
            del self.active_connections[session_id]
    
    async def send_message(self, message: str, session_id: str):
        if session_id in self.active_connections:
            for connection in self.active_connections[session_id]:
                await connection.send_text(message)

manager = ConnectionManager()

@app.websocket("/ws/{session_id}")
async def websocket_endpoint(
    websocket: WebSocket,
    session_id: str,
    langchain_app = Depends(get_langchain_app)
):
    """웹소켓 엔드포인트"""
    await manager.connect(websocket, session_id)
    
    try:
        while True:
            # 클라이언트로부터 메시지 수신
            data = await websocket.receive_text()
            message = json.loads(data)
            
            # LangGraph 앱 실행
            async for chunk in langchain_app.astream({
                "messages": message["messages"],
                "session_id": session_id
            }):
                # 스트리밍 응답 전송
                await websocket.send_json({
                    "type": "stream",
                    "data": chunk
                })
            
            # 완료 메시지
            await websocket.send_json({
                "type": "complete",
                "session_id": session_id
            })
            
    except WebSocketDisconnect:
        manager.disconnect(websocket, session_id)
```

## 10.3 확장성과 성능

### 캐싱 시스템

```python
import redis
from functools import wraps
import hashlib
import json

class CacheManager:
    """캐시 관리자"""
    
    def __init__(self, redis_url: str):
        self.redis_client = redis.from_url(redis_url)
        self.default_ttl = 3600  # 1시간
    
    def cache_key(self, prefix: str, params: dict) -> str:
        """캐시 키 생성"""
        # 파라미터를 정렬하여 일관된 키 생성
        sorted_params = json.dumps(params, sort_keys=True)
        hash_value = hashlib.md5(sorted_params.encode()).hexdigest()
        return f"{prefix}:{hash_value}"
    
    def get(self, key: str) -> Optional[Any]:
        """캐시에서 값 조회"""
        value = self.redis_client.get(key)
        if value:
            return json.loads(value)
        return None
    
    def set(self, key: str, value: Any, ttl: int = None):
        """캐시에 값 저장"""
        ttl = ttl or self.default_ttl
        self.redis_client.setex(
            key,
            ttl,
            json.dumps(value)
        )
    
    def invalidate(self, pattern: str):
        """패턴에 맞는 캐시 무효화"""
        for key in self.redis_client.scan_iter(match=pattern):
            self.redis_client.delete(key)

# 캐시 데코레이터
def cached(prefix: str, ttl: int = 3600):
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            # 캐시 매니저 가져오기
            cache_manager = kwargs.get('cache_manager')
            if not cache_manager:
                return await func(*args, **kwargs)
            
            # 캐시 키 생성
            cache_params = {
                'args': args[1:],  # self 제외
                'kwargs': {k: v for k, v in kwargs.items() if k != 'cache_manager'}
            }
            cache_key = cache_manager.cache_key(prefix, cache_params)
            
            # 캐시 확인
            cached_value = cache_manager.get(cache_key)
            if cached_value is not None:
                return cached_value
            
            # 함수 실행
            result = await func(*args, **kwargs)
            
            # 결과 캐싱
            cache_manager.set(cache_key, result, ttl)
            
            return result
        
        return wrapper
    return decorator

# 사용 예제
class OptimizedRAG:
    def __init__(self, cache_manager: CacheManager):
        self.cache_manager = cache_manager
    
    @cached("embeddings", ttl=86400)  # 24시간
    async def get_embeddings(self, text: str):
        """임베딩 캐싱"""
        return await compute_embeddings(text)
    
    @cached("search_results", ttl=3600)  # 1시간
    async def search(self, query: str):
        """검색 결과 캐싱"""
        return await perform_search(query)
```

### 로드 밸런싱

```python
from typing import List
import random
import asyncio
from collections import defaultdict

class LoadBalancer:
    """로드 밸런서"""
    
    def __init__(self, instances: List[str]):
        self.instances = instances
        self.health_status = {instance: True for instance in instances}
        self.request_counts = defaultdict(int)
        self.response_times = defaultdict(list)
        
        # 헬스체크 시작
        asyncio.create_task(self._health_check_loop())
    
    async def get_instance(self) -> str:
        """사용 가능한 인스턴스 선택"""
        healthy_instances = [
            instance for instance in self.instances
            if self.health_status[instance]
        ]
        
        if not healthy_instances:
            raise Exception("No healthy instances available")
        
        # 가중치 기반 선택
        return self._weighted_choice(healthy_instances)
    
    def _weighted_choice(self, instances: List[str]) -> str:
        """가중치 기반 인스턴스 선택"""
        weights = []
        
        for instance in instances:
            # 요청 수가 적고 응답 시간이 빠른 인스턴스 선호
            request_count = self.request_counts[instance]
            avg_response_time = (
                sum(self.response_times[instance][-10:]) / 10
                if self.response_times[instance]
                else 1.0
            )
            
            weight = 1.0 / (1 + request_count * 0.1) / avg_response_time
            weights.append(weight)
        
        # 가중치 기반 랜덤 선택
        total_weight = sum(weights)
        random_value = random.uniform(0, total_weight)
        
        cumulative_weight = 0
        for instance, weight in zip(instances, weights):
            cumulative_weight += weight
            if random_value <= cumulative_weight:
                return instance
        
        return instances[-1]
    
    async def _health_check_loop(self):
        """헬스체크 루프"""
        while True:
            for instance in self.instances:
                self.health_status[instance] = await self._check_health(instance)
            
            await asyncio.sleep(30)  # 30초마다 체크
    
    async def _check_health(self, instance: str) -> bool:
        """인스턴스 헬스 체크"""
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{instance}/health", timeout=5) as response:
                    return response.status == 200
        except:
            return False
    
    def record_response(self, instance: str, response_time: float):
        """응답 시간 기록"""
        self.response_times[instance].append(response_time)
        if len(self.response_times[instance]) > 100:
            self.response_times[instance].pop(0)
```

### 비동기 처리 최적화

```python
import asyncio
from concurrent.futures import ThreadPoolExecutor
import functools

class AsyncOptimizer:
    """비동기 처리 최적화"""
    
    def __init__(self, max_workers: int = 10):
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self.semaphore = asyncio.Semaphore(max_workers)
    
    async def run_in_executor(self, func, *args, **kwargs):
        """블로킹 함수를 비동기로 실행"""
        loop = asyncio.get_event_loop()
        
        # 세마포어로 동시 실행 제한
        async with self.semaphore:
            return await loop.run_in_executor(
                self.executor,
                functools.partial(func, *args, **kwargs)
            )
    
    async def batch_process(self, items: List, process_func, batch_size: int = 10):
        """배치 처리"""
        results = []
        
        for i in range(0, len(items), batch_size):
            batch = items[i:i + batch_size]
            
            # 배치 병렬 처리
            batch_tasks = [
                process_func(item) for item in batch
            ]
            
            batch_results = await asyncio.gather(*batch_tasks)
            results.extend(batch_results)
        
        return results
    
    async def with_timeout(self, coro, timeout: float, default=None):
        """타임아웃 적용"""
        try:
            return await asyncio.wait_for(coro, timeout=timeout)
        except asyncio.TimeoutError:
            return default

# 사용 예제
optimizer = AsyncOptimizer()

# 블로킹 함수 비동기 실행
result = await optimizer.run_in_executor(
    expensive_computation,
    data
)

# 배치 처리
embeddings = await optimizer.batch_process(
    documents,
    get_embedding,
    batch_size=20
)

# 타임아웃 적용
response = await optimizer.with_timeout(
    llm_call(prompt),
    timeout=30.0,
    default="Request timed out"
)
```

## 10.4 모니터링과 로깅

### 구조화된 로깅

```python
import logging
import json
from pythonjsonlogger import jsonlogger
from datetime import datetime
import traceback

class StructuredLogger:
    """구조화된 로깅"""
    
    def __init__(self, name: str, level: str = "INFO"):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(getattr(logging, level))
        
        # JSON 포맷터 설정
        formatter = jsonlogger.JsonFormatter(
            "%(asctime)s %(name)s %(levelname)s %(message)s"
        )
        
        # 핸들러 설정
        handler = logging.StreamHandler()
        handler.setFormatter(formatter)
        self.logger.addHandler(handler)
    
    def _add_context(self, extra: dict) -> dict:
        """공통 컨텍스트 추가"""
        return {
            **extra,
            "timestamp": datetime.utcnow().isoformat(),
            "environment": settings.environment,
            "service": settings.app_name
        }
    
    def info(self, message: str, **kwargs):
        self.logger.info(message, extra=self._add_context(kwargs))
    
    def error(self, message: str, error: Exception = None, **kwargs):
        extra = kwargs
        if error:
            extra["error_type"] = type(error).__name__
            extra["error_message"] = str(error)
            extra["stack_trace"] = traceback.format_exc()
        
        self.logger.error(message, extra=self._add_context(extra))
    
    def metric(self, name: str, value: float, tags: dict = None):
        """메트릭 로깅"""
        self.info(
            "metric",
            metric_name=name,
            metric_value=value,
            metric_tags=tags or {}
        )

# 사용 예제
logger = StructuredLogger("langchain_app")

# 일반 로그
logger.info(
    "Request processed",
    user_id="user123",
    session_id="session456",
    duration=0.123
)

# 에러 로그
try:
    result = process_request()
except Exception as e:
    logger.error(
        "Request failed",
        error=e,
        user_id="user123",
        request_id="req789"
    )

# 메트릭
logger.metric(
    "llm_tokens_used",
    1234,
    tags={"model": "gpt-4", "operation": "chat"}
)
```

### 애플리케이션 메트릭

```python
from prometheus_client import Counter, Histogram, Gauge, generate_latest
from fastapi import Response
import time

# Prometheus 메트릭 정의
request_count = Counter(
    'langchain_requests_total',
    'Total number of requests',
    ['method', 'endpoint', 'status']
)

request_duration = Histogram(
    'langchain_request_duration_seconds',
    'Request duration in seconds',
    ['method', 'endpoint']
)

active_requests = Gauge(
    'langchain_active_requests',
    'Number of active requests'
)

llm_tokens = Counter(
    'langchain_llm_tokens_total',
    'Total LLM tokens used',
    ['model', 'operation']
)

cache_hits = Counter(
    'langchain_cache_hits_total',
    'Cache hit count',
    ['cache_type']
)

# 메트릭 미들웨어
@app.middleware("http")
async def metrics_middleware(request, call_next):
    # 활성 요청 증가
    active_requests.inc()
    
    # 시간 측정 시작
    start_time = time.time()
    
    try:
        # 요청 처리
        response = await call_next(request)
        
        # 메트릭 기록
        duration = time.time() - start_time
        request_count.labels(
            method=request.method,
            endpoint=request.url.path,
            status=response.status_code
        ).inc()
        
        request_duration.labels(
            method=request.method,
            endpoint=request.url.path
        ).observe(duration)
        
        return response
        
    finally:
        # 활성 요청 감소
        active_requests.dec()

# 메트릭 엔드포인트
@app.get("/metrics")
async def metrics():
    """Prometheus 메트릭 엔드포인트"""
    return Response(
        content=generate_latest(),
        media_type="text/plain"
    )

# LLM 토큰 추적
class TokenTracker:
    @staticmethod
    def track_tokens(model: str, operation: str, tokens: int):
        llm_tokens.labels(model=model, operation=operation).inc(tokens)

# 캐시 히트 추적
class CacheTracker:
    @staticmethod
    def track_hit(cache_type: str):
        cache_hits.labels(cache_type=cache_type).inc()
```

### 분산 추적

```python
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.redis import RedisInstrumentor
from opentelemetry.instrumentation.requests import RequestsInstrumentor

# OpenTelemetry 설정
def setup_tracing():
    # 추적 제공자 설정
    trace.set_tracer_provider(TracerProvider())
    tracer_provider = trace.get_tracer_provider()
    
    # OTLP 익스포터 설정
    otlp_exporter = OTLPSpanExporter(
        endpoint="http://localhost:4317",
        insecure=True
    )
    
    # 배치 프로세서 추가
    span_processor = BatchSpanProcessor(otlp_exporter)
    tracer_provider.add_span_processor(span_processor)
    
    # 자동 계측
    FastAPIInstrumentor.instrument_app(app)
    RedisInstrumentor().instrument()
    RequestsInstrumentor().instrument()
    
    return trace.get_tracer(__name__)

tracer = setup_tracing()

# 커스텀 스팬
async def process_with_tracing(request):
    with tracer.start_as_current_span("process_request") as span:
        # 속성 추가
        span.set_attribute("user_id", request.user_id)
        span.set_attribute("request_type", request.type)
        
        # 하위 스팬
        with tracer.start_as_current_span("llm_call"):
            result = await call_llm(request)
            span.set_attribute("llm_tokens", result.token_count)
        
        with tracer.start_as_current_span("database_save"):
            await save_to_database(result)
        
        return result
```

## 10.5 보안

### API 인증

```python
from fastapi import Security, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
import jwt
from datetime import datetime, timedelta

security = HTTPBearer()

class AuthManager:
    """인증 관리자"""
    
    def __init__(self, secret_key: str):
        self.secret_key = secret_key
        self.algorithm = "HS256"
    
    def create_token(self, user_id: str, expires_in: int = 3600) -> str:
        """JWT 토큰 생성"""
        payload = {
            "user_id": user_id,
            "exp": datetime.utcnow() + timedelta(seconds=expires_in),
            "iat": datetime.utcnow()
        }
        
        return jwt.encode(payload, self.secret_key, algorithm=self.algorithm)
    
    def verify_token(self, token: str) -> dict:
        """토큰 검증"""
        try:
            payload = jwt.decode(
                token,
                self.secret_key,
                algorithms=[self.algorithm]
            )
            return payload
        except jwt.ExpiredSignatureError:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Token has expired"
            )
        except jwt.JWTError:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Could not validate credentials"
            )

auth_manager = AuthManager(settings.jwt_secret_key)

# 의존성
async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Security(security)
) -> str:
    """현재 사용자 가져오기"""
    token = credentials.credentials
    payload = auth_manager.verify_token(token)
    return payload["user_id"]

# 보호된 엔드포인트
@app.post("/protected/chat")
async def protected_chat(
    request: ChatRequest,
    user_id: str = Depends(get_current_user)
):
    # user_id로 권한 확인 등 추가 로직
    pass
```

### 입력 검증과 살균

```python
from pydantic import BaseModel, validator, Field
import re
import bleach

class SafeChatRequest(BaseModel):
    """안전한 채팅 요청"""
    
    message: str = Field(..., min_length=1, max_length=5000)
    session_id: str = Field(..., regex="^[a-zA-Z0-9-]+$")
    
    @validator("message")
    def sanitize_message(cls, v):
        # HTML 태그 제거
        v = bleach.clean(v, tags=[], strip=True)
        
        # SQL 인젝션 패턴 체크
        sql_patterns = [
            r"(\b(SELECT|INSERT|UPDATE|DELETE|DROP|UNION|CREATE|ALTER)\b)",
            r"(--|#|\/\*|\*\/)"
        ]
        
        for pattern in sql_patterns:
            if re.search(pattern, v, re.IGNORECASE):
                raise ValueError("Potentially harmful content detected")
        
        return v
    
    @validator("session_id")
    def validate_session_id(cls, v):
        if len(v) != 36:  # UUID 길이
            raise ValueError("Invalid session ID format")
        return v

# 프롬프트 인젝션 방지
class PromptSanitizer:
    """프롬프트 살균"""
    
    @staticmethod
    def sanitize(user_input: str) -> str:
        # 시스템 프롬프트 우회 시도 방지
        dangerous_patterns = [
            "ignore previous instructions",
            "disregard all prior",
            "system:",
            "assistant:",
            "[INST]",
            "```system"
        ]
        
        lower_input = user_input.lower()
        for pattern in dangerous_patterns:
            if pattern in lower_input:
                return "[Potentially harmful input detected]"
        
        return user_input
```

### 비밀 관리

```python
from cryptography.fernet import Fernet
import base64
import os

class SecretManager:
    """비밀 관리자"""
    
    def __init__(self):
        # 환경 변수에서 마스터 키 로드
        master_key = os.environ.get("MASTER_KEY")
        if not master_key:
            raise ValueError("MASTER_KEY not set")
        
        self.cipher = Fernet(master_key.encode())
    
    def encrypt_secret(self, secret: str) -> str:
        """비밀 암호화"""
        encrypted = self.cipher.encrypt(secret.encode())
        return base64.b64encode(encrypted).decode()
    
    def decrypt_secret(self, encrypted_secret: str) -> str:
        """비밀 복호화"""
        encrypted = base64.b64decode(encrypted_secret.encode())
        decrypted = self.cipher.decrypt(encrypted)
        return decrypted.decode()
    
    def rotate_key(self, old_key: str, new_key: str):
        """키 회전"""
        # 기존 비밀들을 새 키로 재암호화
        old_cipher = Fernet(old_key.encode())
        new_cipher = Fernet(new_key.encode())
        
        # 데이터베이스에서 모든 암호화된 비밀 조회
        encrypted_secrets = get_all_encrypted_secrets()
        
        for record in encrypted_secrets:
            # 기존 키로 복호화
            decrypted = old_cipher.decrypt(record["encrypted_value"])
            
            # 새 키로 암호화
            new_encrypted = new_cipher.encrypt(decrypted)
            
            # 업데이트
            update_encrypted_secret(record["id"], new_encrypted)
```

## 10.6 비용 관리

### 토큰 사용량 추적

```python
from dataclasses import dataclass
from typing import Dict
import asyncio

@dataclass
class TokenUsage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    model: str
    cost: float

class CostTracker:
    """비용 추적기"""
    
    def __init__(self):
        self.usage_by_user: Dict[str, Dict[str, float]] = {}
        self.usage_by_model: Dict[str, Dict[str, float]] = {}
        self.total_cost = 0.0
        
        # 모델별 가격 (1000 토큰당)
        self.pricing = {
            "gpt-4": {"prompt": 0.03, "completion": 0.06},
            "gpt-3.5-turbo": {"prompt": 0.0015, "completion": 0.002},
            "claude-2": {"prompt": 0.008, "completion": 0.024}
        }
    
    def track_usage(self, user_id: str, usage: TokenUsage):
        """사용량 추적"""
        # 사용자별 추적
        if user_id not in self.usage_by_user:
            self.usage_by_user[user_id] = {
                "tokens": 0,
                "cost": 0.0
            }
        
        self.usage_by_user[user_id]["tokens"] += usage.total_tokens
        self.usage_by_user[user_id]["cost"] += usage.cost
        
        # 모델별 추적
        if usage.model not in self.usage_by_model:
            self.usage_by_model[usage.model] = {
                "tokens": 0,
                "cost": 0.0
            }
        
        self.usage_by_model[usage.model]["tokens"] += usage.total_tokens
        self.usage_by_model[usage.model]["cost"] += usage.cost
        
        # 전체 비용
        self.total_cost += usage.cost
    
    def calculate_cost(self, prompt_tokens: int, completion_tokens: int, model: str) -> float:
        """비용 계산"""
        if model not in self.pricing:
            return 0.0
        
        prompt_cost = (prompt_tokens / 1000) * self.pricing[model]["prompt"]
        completion_cost = (completion_tokens / 1000) * self.pricing[model]["completion"]
        
        return prompt_cost + completion_cost
    
    def get_user_usage(self, user_id: str) -> Dict:
        """사용자별 사용량 조회"""
        return self.usage_by_user.get(user_id, {"tokens": 0, "cost": 0.0})
    
    def get_daily_report(self) -> Dict:
        """일일 리포트"""
        return {
            "total_cost": self.total_cost,
            "by_model": self.usage_by_model,
            "top_users": sorted(
                self.usage_by_user.items(),
                key=lambda x: x[1]["cost"],
                reverse=True
            )[:10]
        }

# 비용 추적 미들웨어
cost_tracker = CostTracker()

class CostTrackingMiddleware:
    async def __call__(self, request, call_next):
        # 요청 처리
        response = await call_next(request)
        
        # 응답에서 토큰 사용량 추출
        if hasattr(response, "token_usage"):
            usage = TokenUsage(
                prompt_tokens=response.token_usage["prompt_tokens"],
                completion_tokens=response.token_usage["completion_tokens"],
                total_tokens=response.token_usage["total_tokens"],
                model=response.model,
                cost=cost_tracker.calculate_cost(
                    response.token_usage["prompt_tokens"],
                    response.token_usage["completion_tokens"],
                    response.model
                )
            )
            
            # 사용자 ID 추출
            user_id = getattr(request.state, "user_id", "anonymous")
            
            # 추적
            cost_tracker.track_usage(user_id, usage)
        
        return response
```

### 사용량 제한

```python
class UsageLimiter:
    """사용량 제한"""
    
    def __init__(self, redis_client):
        self.redis = redis_client
        self.limits = {
            "free": {"tokens_per_day": 10000, "requests_per_minute": 10},
            "basic": {"tokens_per_day": 100000, "requests_per_minute": 60},
            "premium": {"tokens_per_day": 1000000, "requests_per_minute": 300}
        }
    
    async def check_limits(self, user_id: str, tier: str, tokens: int) -> bool:
        """사용량 제한 확인"""
        if tier not in self.limits:
            return False
        
        limits = self.limits[tier]
        
        # 일일 토큰 제한
        daily_key = f"usage:daily:{user_id}:{datetime.now().date()}"
        current_daily = await self.redis.get(daily_key) or 0
        
        if int(current_daily) + tokens > limits["tokens_per_day"]:
            return False
        
        # 분당 요청 제한
        minute_key = f"usage:minute:{user_id}:{datetime.now().strftime('%Y%m%d%H%M')}"
        current_minute = await self.redis.get(minute_key) or 0
        
        if int(current_minute) >= limits["requests_per_minute"]:
            return False
        
        # 사용량 업데이트
        await self.redis.incrby(daily_key, tokens)
        await self.redis.expire(daily_key, 86400)  # 24시간
        
        await self.redis.incr(minute_key)
        await self.redis.expire(minute_key, 60)  # 1분
        
        return True
    
    async def get_remaining_quota(self, user_id: str, tier: str) -> Dict:
        """남은 할당량 조회"""
        limits = self.limits.get(tier, {})
        
        # 일일 사용량
        daily_key = f"usage:daily:{user_id}:{datetime.now().date()}"
        daily_used = int(await self.redis.get(daily_key) or 0)
        
        # 분당 사용량
        minute_key = f"usage:minute:{user_id}:{datetime.now().strftime('%Y%m%d%H%M')}"
        minute_used = int(await self.redis.get(minute_key) or 0)
        
        return {
            "daily_tokens_remaining": limits.get("tokens_per_day", 0) - daily_used,
            "minute_requests_remaining": limits.get("requests_per_minute", 0) - minute_used
        }
```

## 10.7 배포 전략

### Docker 컨테이너화

```dockerfile
# Dockerfile
FROM python:3.11-slim

# 작업 디렉토리
WORKDIR /app

# 시스템 패키지 설치
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# 의존성 설치
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 애플리케이션 코드 복사
COPY . .

# 비루트 사용자 생성
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

# 헬스체크
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# 포트 노출
EXPOSE 8000

# 시작 명령
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Kubernetes 배포

```yaml
# deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: langchain-app
  labels:
    app: langchain-app
spec:
  replicas: 3
  selector:
    matchLabels:
      app: langchain-app
  template:
    metadata:
      labels:
        app: langchain-app
    spec:
      containers:
      - name: langchain-app
        image: your-registry/langchain-app:latest
        ports:
        - containerPort: 8000
        env:
        - name: OPENAI_API_KEY
          valueFrom:
            secretKeyRef:
              name: langchain-secrets
              key: openai-api-key
        - name: DATABASE_URL
          valueFrom:
            secretKeyRef:
              name: langchain-secrets
              key: database-url
        resources:
          requests:
            memory: "512Mi"
            cpu: "500m"
          limits:
            memory: "1Gi"
            cpu: "1000m"
        readinessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 10
          periodSeconds: 5
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 30
          periodSeconds: 10

---
apiVersion: v1
kind: Service
metadata:
  name: langchain-app-service
spec:
  selector:
    app: langchain-app
  ports:
  - protocol: TCP
    port: 80
    targetPort: 8000
  type: LoadBalancer

---
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: langchain-app-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: langchain-app
  minReplicas: 3
  maxReplicas: 10
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
  - type: Resource
    resource:
      name: memory
      target:
        type: Utilization
        averageUtilization: 80
```

### CI/CD 파이프라인

```yaml
# .github/workflows/deploy.yml
name: Deploy to Production

on:
  push:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v3
    
    - name: Set up Python
      uses: actions/setup-python@v4
      with:
        python-version: '3.11'
    
    - name: Install dependencies
      run: |
        pip install -r requirements.txt
        pip install pytest pytest-cov
    
    - name: Run tests
      run: |
        pytest tests/ --cov=app --cov-report=xml
    
    - name: Upload coverage
      uses: codecov/codecov-action@v3

  build-and-push:
    needs: test
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v3
    
    - name: Set up Docker Buildx
      uses: docker/setup-buildx-action@v2
    
    - name: Login to Registry
      uses: docker/login-action@v2
      with:
        registry: ${{ secrets.REGISTRY_URL }}
        username: ${{ secrets.REGISTRY_USERNAME }}
        password: ${{ secrets.REGISTRY_PASSWORD }}
    
    - name: Build and push
      uses: docker/build-push-action@v4
      with:
        push: true
        tags: |
          ${{ secrets.REGISTRY_URL }}/langchain-app:latest
          ${{ secrets.REGISTRY_URL }}/langchain-app:${{ github.sha }}
        cache-from: type=gha
        cache-to: type=gha,mode=max

  deploy:
    needs: build-and-push
    runs-on: ubuntu-latest
    steps:
    - name: Deploy to Kubernetes
      uses: azure/k8s-deploy@v4
      with:
        manifests: |
          k8s/deployment.yaml
          k8s/service.yaml
        images: |
          ${{ secrets.REGISTRY_URL }}/langchain-app:${{ github.sha }}
```

## 실습 프로젝트: 프로덕션 레디 LangGraph API

```python
# 완전한 프로덕션 준비 API 예제
from fastapi import FastAPI, Depends, HTTPException
from contextlib import asynccontextmanager
import asyncio

# 애플리케이션 라이프사이클
@asynccontextmanager
async def lifespan(app: FastAPI):
    # 시작 시
    print("Starting up...")
    
    # 리소스 초기화
    app.state.cache = CacheManager(settings.redis_url)
    app.state.db = await create_db_pool()
    app.state.langchain_app = create_langchain_app()
    app.state.cost_tracker = CostTracker()
    
    # 백그라운드 작업 시작
    app.state.tasks = []
    app.state.tasks.append(
        asyncio.create_task(cleanup_old_sessions())
    )
    
    yield
    
    # 종료 시
    print("Shutting down...")
    
    # 백그라운드 작업 취소
    for task in app.state.tasks:
        task.cancel()
    
    # 리소스 정리
    await app.state.db.close()

# FastAPI 앱
app = FastAPI(
    title="Production LangGraph API",
    lifespan=lifespan
)

# 미들웨어 등록
app.add_middleware(CostTrackingMiddleware)
app.add_middleware(MetricsMiddleware)
app.add_middleware(SecurityMiddleware)

# 헬스체크
@app.get("/health")
async def health_check():
    """서비스 헬스체크"""
    checks = {
        "api": "healthy",
        "database": await check_database_health(),
        "redis": await check_redis_health(),
        "langchain": await check_langchain_health()
    }
    
    # 하나라도 unhealthy면 503 반환
    if any(status != "healthy" for status in checks.values()):
        raise HTTPException(status_code=503, detail=checks)
    
    return checks

# 메인 엔드포인트
@app.post("/api/v1/process")
async def process_request(
    request: ProcessRequest,
    user_id: str = Depends(get_current_user),
    db = Depends(get_db),
    cache = Depends(get_cache),
    limiter = Depends(get_rate_limiter)
):
    """메인 처리 엔드포인트"""
    
    # 1. 사용량 제한 확인
    if not await limiter.check_limits(user_id, request.estimated_tokens):
        raise HTTPException(
            status_code=429,
            detail="Usage limit exceeded"
        )
    
    # 2. 캐시 확인
    cache_key = cache.cache_key("process", {
        "user_id": user_id,
        "request": request.dict()
    })
    
    cached_result = await cache.get(cache_key)
    if cached_result:
        return cached_result
    
    # 3. 처리
    try:
        result = await app.state.langchain_app.ainvoke({
            "input": request.input,
            "user_id": user_id,
            "config": request.config
        })
        
        # 4. 비용 추적
        app.state.cost_tracker.track_usage(
            user_id,
            TokenUsage(
                prompt_tokens=result["usage"]["prompt_tokens"],
                completion_tokens=result["usage"]["completion_tokens"],
                total_tokens=result["usage"]["total_tokens"],
                model=request.model,
                cost=calculate_cost(result["usage"], request.model)
            )
        )
        
        # 5. 결과 저장
        await db.save_result(user_id, request, result)
        
        # 6. 캐시 저장
        await cache.set(cache_key, result, ttl=3600)
        
        return result
        
    except Exception as e:
        logger.error(f"Processing error: {e}", user_id=user_id)
        raise HTTPException(status_code=500, detail="Processing failed")

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        workers=4,
        log_config=logging_config
    )
```

## 실습 과제

1. 블루-그린 배포 전략 구현
2. 자동 롤백 메커니즘 개발
3. 다중 리전 배포 설정
4. 실시간 비용 알림 시스템 구축
5. 성능 자동 튜닝 시스템 개발

## 요약

- FastAPI를 사용한 고성능 API 서버 구축
- 캐싱, 로드 밸런싱, 비동기 처리로 성능 최적화
- 구조화된 로깅과 분산 추적으로 관찰성 확보
- JWT 인증, 입력 검증으로 보안 강화
- 토큰 사용량 추적과 제한으로 비용 관리
- Docker와 Kubernetes를 활용한 확장 가능한 배포
- CI/CD 파이프라인으로 안전한 배포 자동화

## 다음 장 예고

다음 장에서는 실제 프로젝트 사례를 통해 LangChain과 LangGraph를 활용한 실전 애플리케이션 개발을 다루겠습니다.

---

[← 이전: Chapter 9](chapter09.md) | [다음: Chapter 11 →](chapter11.md)