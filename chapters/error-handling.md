# 에러 처리와 복구 전략

## 개요

LangChain과 LangGraph 애플리케이션에서 안정적인 에러 처리는 프로덕션 환경에서 필수적입니다. 이 장에서는 다양한 에러 유형과 복구 전략을 다룹니다.

## 에러 유형과 분류

### 에러 분류 체계

```python
from enum import Enum
from typing import Optional, Dict, Any
import traceback

class ErrorSeverity(Enum):
    """에러 심각도"""
    LOW = "low"          # 무시 가능
    MEDIUM = "medium"    # 재시도 필요
    HIGH = "high"        # 즉시 처리 필요
    CRITICAL = "critical" # 시스템 중단

class ErrorCategory(Enum):
    """에러 카테고리"""
    NETWORK = "network"           # 네트워크 관련
    API = "api"                   # API 호출 관련
    PARSING = "parsing"           # 파싱 관련
    VALIDATION = "validation"     # 검증 관련
    RESOURCE = "resource"         # 리소스 관련
    PERMISSION = "permission"     # 권한 관련
    BUSINESS = "business"         # 비즈니스 로직
    UNKNOWN = "unknown"          # 알 수 없음

class CustomError(Exception):
    """커스텀 에러 클래스"""
    
    def __init__(
        self,
        message: str,
        category: ErrorCategory,
        severity: ErrorSeverity,
        context: Optional[Dict[str, Any]] = None,
        cause: Optional[Exception] = None
    ):
        super().__init__(message)
        self.category = category
        self.severity = severity
        self.context = context or {}
        self.cause = cause
        self.timestamp = datetime.now()
        self.traceback = traceback.format_exc() if cause else None
    
    def to_dict(self) -> Dict[str, Any]:
        """에러를 딕셔너리로 변환"""
        return {
            "message": str(self),
            "category": self.category.value,
            "severity": self.severity.value,
            "context": self.context,
            "timestamp": self.timestamp.isoformat(),
            "cause": str(self.cause) if self.cause else None,
            "traceback": self.traceback
        }
```

### LLM 특화 에러

```python
class LLMError(CustomError):
    """LLM 관련 에러"""
    pass

class TokenLimitError(LLMError):
    """토큰 한계 초과"""
    def __init__(self, actual_tokens: int, max_tokens: int):
        super().__init__(
            f"Token limit exceeded: {actual_tokens} > {max_tokens}",
            ErrorCategory.RESOURCE,
            ErrorSeverity.MEDIUM,
            context={
                "actual_tokens": actual_tokens,
                "max_tokens": max_tokens,
                "overflow": actual_tokens - max_tokens
            }
        )

class RateLimitError(LLMError):
    """API 속도 제한"""
    def __init__(self, retry_after: Optional[int] = None):
        super().__init__(
            "API rate limit exceeded",
            ErrorCategory.API,
            ErrorSeverity.MEDIUM,
            context={"retry_after": retry_after}
        )

class ContentFilterError(LLMError):
    """콘텐츠 필터 에러"""
    def __init__(self, reason: str):
        super().__init__(
            f"Content filtered: {reason}",
            ErrorCategory.VALIDATION,
            ErrorSeverity.HIGH,
            context={"filter_reason": reason}
        )
```

## 에러 처리 패턴

### 재시도 메커니즘

```python
import asyncio
from typing import TypeVar, Callable, Optional, Union, Type
import random

T = TypeVar('T')

class RetryStrategy:
    """재시도 전략"""
    
    def __init__(
        self,
        max_attempts: int = 3,
        initial_delay: float = 1.0,
        max_delay: float = 60.0,
        exponential_base: float = 2.0,
        jitter: bool = True,
        retry_on: Optional[Union[Type[Exception], Tuple[Type[Exception], ...]]] = None
    ):
        self.max_attempts = max_attempts
        self.initial_delay = initial_delay
        self.max_delay = max_delay
        self.exponential_base = exponential_base
        self.jitter = jitter
        self.retry_on = retry_on or Exception
    
    def calculate_delay(self, attempt: int) -> float:
        """재시도 지연 시간 계산"""
        delay = min(
            self.initial_delay * (self.exponential_base ** (attempt - 1)),
            self.max_delay
        )
        
        if self.jitter:
            delay *= (0.5 + random.random())
        
        return delay
    
    def should_retry(self, exception: Exception) -> bool:
        """재시도 여부 결정"""
        return isinstance(exception, self.retry_on)

async def retry_with_strategy(
    func: Callable[..., T],
    strategy: RetryStrategy,
    *args,
    **kwargs
) -> T:
    """전략에 따른 재시도"""
    last_exception = None
    
    for attempt in range(1, strategy.max_attempts + 1):
        try:
            return await func(*args, **kwargs)
        
        except Exception as e:
            last_exception = e
            
            if not strategy.should_retry(e) or attempt == strategy.max_attempts:
                raise
            
            delay = strategy.calculate_delay(attempt)
            await asyncio.sleep(delay)
    
    raise last_exception

# 사용 예제
async def unreliable_api_call():
    # 불안정한 API 호출
    pass

strategy = RetryStrategy(
    max_attempts=5,
    retry_on=(RateLimitError, ConnectionError)
)

result = await retry_with_strategy(unreliable_api_call, strategy)
```

### 회로 차단기 패턴

```python
from enum import Enum
import time
from typing import Callable, Optional

class CircuitState(Enum):
    """회로 상태"""
    CLOSED = "closed"      # 정상 작동
    OPEN = "open"          # 차단됨
    HALF_OPEN = "half_open" # 테스트 중

class CircuitBreaker:
    """회로 차단기"""
    
    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: float = 60.0,
        expected_exception: Type[Exception] = Exception,
        success_threshold: int = 2
    ):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.expected_exception = expected_exception
        self.success_threshold = success_threshold
        
        self.failure_count = 0
        self.success_count = 0
        self.last_failure_time = None
        self.state = CircuitState.CLOSED
    
    async def call(self, func: Callable, *args, **kwargs):
        """회로 차단기를 통한 호출"""
        if self.state == CircuitState.OPEN:
            if self._should_attempt_reset():
                self.state = CircuitState.HALF_OPEN
                self.success_count = 0
            else:
                raise CircuitOpenError(
                    f"Circuit breaker is OPEN. Retry after {self._time_until_reset():.1f} seconds"
                )
        
        try:
            result = await func(*args, **kwargs)
            self._on_success()
            return result
        
        except self.expected_exception as e:
            self._on_failure()
            raise

    def _should_attempt_reset(self) -> bool:
        """리셋 시도 여부"""
        return (
            self.last_failure_time and
            time.time() - self.last_failure_time >= self.recovery_timeout
        )
    
    def _time_until_reset(self) -> float:
        """리셋까지 남은 시간"""
        if self.last_failure_time:
            return max(0, self.recovery_timeout - (time.time() - self.last_failure_time))
        return 0
    
    def _on_success(self):
        """성공 시 처리"""
        self.failure_count = 0
        
        if self.state == CircuitState.HALF_OPEN:
            self.success_count += 1
            if self.success_count >= self.success_threshold:
                self.state = CircuitState.CLOSED
    
    def _on_failure(self):
        """실패 시 처리"""
        self.failure_count += 1
        self.last_failure_time = time.time()
        self.success_count = 0
        
        if self.failure_count >= self.failure_threshold:
            self.state = CircuitState.OPEN

class CircuitOpenError(Exception):
    """회로가 열려있음"""
    pass
```

### 폴백 메커니즘

```python
from typing import List, Callable, Any, Optional

class FallbackChain:
    """폴백 체인"""
    
    def __init__(self):
        self.handlers = []
    
    def add_handler(
        self,
        handler: Callable,
        condition: Optional[Callable[[Exception], bool]] = None
    ):
        """핸들러 추가"""
        self.handlers.append({
            "handler": handler,
            "condition": condition or (lambda e: True)
        })
        return self
    
    async def execute(self, *args, **kwargs) -> Any:
        """폴백 체인 실행"""
        exceptions = []
        
        for i, handler_info in enumerate(self.handlers):
            try:
                return await handler_info["handler"](*args, **kwargs)
            
            except Exception as e:
                exceptions.append(e)
                
                # 마지막 핸들러이거나 조건을 만족하지 않으면 다음으로
                if i == len(self.handlers) - 1 or not handler_info["condition"](e):
                    continue
        
        # 모든 핸들러 실패
        raise FallbackExhaustedError(
            "All fallback handlers failed",
            exceptions=exceptions
        )

class FallbackExhaustedError(Exception):
    """모든 폴백 실패"""
    def __init__(self, message: str, exceptions: List[Exception]):
        super().__init__(message)
        self.exceptions = exceptions

# 사용 예제
fallback = FallbackChain()

# 주 핸들러
fallback.add_handler(
    lambda prompt: expensive_llm_call(prompt),
    condition=lambda e: not isinstance(e, RateLimitError)
)

# 폴백 핸들러 1: 저렴한 모델
fallback.add_handler(
    lambda prompt: cheaper_llm_call(prompt),
    condition=lambda e: not isinstance(e, ContentFilterError)
)

# 폴백 핸들러 2: 캐시된 응답
fallback.add_handler(
    lambda prompt: get_cached_response(prompt)
)

# 실행
result = await fallback.execute(prompt="Explain quantum computing")
```

## LangGraph에서의 에러 처리

### 상태 기반 에러 처리

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, Optional, List, Literal

class ErrorHandlingState(TypedDict):
    input: str
    output: Optional[str]
    error: Optional[Dict[str, Any]]
    retry_count: int
    recovery_strategy: Literal["retry", "fallback", "skip", "fail"]
    error_log: List[Dict[str, Any]]

class ErrorHandlingWorkflow:
    """에러 처리가 포함된 워크플로우"""
    
    def __init__(self):
        self.workflow = StateGraph(ErrorHandlingState)
        self.circuit_breakers = {}
        self._setup_workflow()
    
    def _setup_workflow(self):
        # 노드 추가
        self.workflow.add_node("process", self.process_with_error_handling)
        self.workflow.add_node("error_handler", self.handle_error)
        self.workflow.add_node("recovery", self.recover_from_error)
        self.workflow.add_node("finalize", self.finalize_result)
        
        # 엣지 설정
        self.workflow.set_entry_point("process")
        
        # 조건부 엣지
        self.workflow.add_conditional_edges(
            "process",
            self.check_process_result,
            {
                "success": "finalize",
                "error": "error_handler"
            }
        )
        
        self.workflow.add_conditional_edges(
            "error_handler",
            self.determine_recovery_strategy,
            {
                "retry": "process",
                "fallback": "recovery",
                "skip": "finalize",
                "fail": END
            }
        )
        
        self.workflow.add_edge("recovery", "finalize")
        self.workflow.add_edge("finalize", END)
    
    async def process_with_error_handling(self, state: ErrorHandlingState) -> Dict:
        """에러 처리가 포함된 처리"""
        try:
            # 회로 차단기 확인
            node_name = "process"
            if node_name not in self.circuit_breakers:
                self.circuit_breakers[node_name] = CircuitBreaker()
            
            circuit_breaker = self.circuit_breakers[node_name]
            
            # 처리 실행
            result = await circuit_breaker.call(
                self._actual_process,
                state["input"]
            )
            
            return {
                "output": result,
                "error": None
            }
        
        except Exception as e:
            # 에러 로깅
            error_info = {
                "timestamp": datetime.now().isoformat(),
                "error_type": type(e).__name__,
                "error_message": str(e),
                "retry_count": state.get("retry_count", 0)
            }
            
            return {
                "error": error_info,
                "error_log": [error_info]
            }
    
    def check_process_result(self, state: ErrorHandlingState) -> str:
        """처리 결과 확인"""
        if state.get("error") is None:
            return "success"
        return "error"
    
    async def handle_error(self, state: ErrorHandlingState) -> Dict:
        """에러 처리"""
        error = state["error"]
        retry_count = state.get("retry_count", 0)
        
        # 에러 분석
        error_type = error["error_type"]
        
        # 복구 전략 결정
        if error_type in ["RateLimitError", "ConnectionError"] and retry_count < 3:
            strategy = "retry"
            retry_count += 1
        elif error_type == "ContentFilterError":
            strategy = "fallback"
        elif error_type == "TokenLimitError":
            strategy = "fallback"
        else:
            strategy = "fail" if retry_count >= 3 else "retry"
        
        return {
            "recovery_strategy": strategy,
            "retry_count": retry_count
        }
    
    def determine_recovery_strategy(self, state: ErrorHandlingState) -> str:
        """복구 전략 결정"""
        return state["recovery_strategy"]
    
    async def recover_from_error(self, state: ErrorHandlingState) -> Dict:
        """에러 복구"""
        error_type = state["error"]["error_type"]
        
        if error_type == "TokenLimitError":
            # 프롬프트 압축
            compressed_input = self.compress_prompt(state["input"])
            return {"input": compressed_input}
        
        elif error_type == "ContentFilterError":
            # 안전한 대체 응답
            return {"output": "I apologize, but I cannot process this request."}
        
        else:
            # 기본 폴백
            return {"output": "An error occurred. Please try again later."}
```

### 에러 전파와 격리

```python
class ErrorIsolationWorkflow:
    """에러 격리 워크플로우"""
    
    def __init__(self):
        self.workflow = StateGraph(Dict[str, Any])
        self.error_boundaries = {}
    
    def add_error_boundary(
        self,
        node_name: str,
        error_handler: Callable,
        propagate: bool = False
    ):
        """에러 경계 추가"""
        self.error_boundaries[node_name] = {
            "handler": error_handler,
            "propagate": propagate
        }
    
    def wrapped_node(self, node_name: str, node_func: Callable):
        """에러 경계로 감싼 노드"""
        async def wrapper(state: Dict[str, Any]) -> Dict[str, Any]:
            try:
                return await node_func(state)
            
            except Exception as e:
                if node_name in self.error_boundaries:
                    boundary = self.error_boundaries[node_name]
                    
                    # 에러 처리
                    handled_state = await boundary["handler"](state, e)
                    
                    # 전파 여부
                    if boundary["propagate"]:
                        handled_state["_error_propagated"] = True
                    
                    return handled_state
                else:
                    # 에러 경계가 없으면 전파
                    raise
        
        return wrapper
```

## 로깅과 모니터링

### 구조화된 로깅

```python
import logging
import json
from pythonjsonlogger import jsonlogger

class StructuredErrorLogger:
    """구조화된 에러 로거"""
    
    def __init__(self, name: str = __name__):
        self.logger = logging.getLogger(name)
        
        # JSON 포맷터 설정
        handler = logging.StreamHandler()
        formatter = jsonlogger.JsonFormatter(
            fmt="%(timestamp)s %(level)s %(name)s %(message)s"
        )
        handler.setFormatter(formatter)
        self.logger.addHandler(handler)
        self.logger.setLevel(logging.INFO)
    
    def log_error(
        self,
        error: Exception,
        context: Dict[str, Any],
        severity: ErrorSeverity = ErrorSeverity.MEDIUM
    ):
        """에러 로깅"""
        error_data = {
            "error_type": type(error).__name__,
            "error_message": str(error),
            "severity": severity.value,
            "context": context,
            "stack_trace": traceback.format_exc()
        }
        
        if severity == ErrorSeverity.CRITICAL:
            self.logger.critical("Critical error occurred", extra=error_data)
        elif severity == ErrorSeverity.HIGH:
            self.logger.error("Error occurred", extra=error_data)
        else:
            self.logger.warning("Warning", extra=error_data)
    
    def log_recovery(
        self,
        error: Exception,
        strategy: str,
        success: bool
    ):
        """복구 시도 로깅"""
        self.logger.info(
            "Error recovery attempted",
            extra={
                "error_type": type(error).__name__,
                "strategy": strategy,
                "success": success
            }
        )
```

### 에러 메트릭 수집

```python
from prometheus_client import Counter, Histogram, Gauge

class ErrorMetrics:
    """에러 메트릭"""
    
    def __init__(self):
        # 카운터
        self.error_counter = Counter(
            'app_errors_total',
            'Total number of errors',
            ['error_type', 'severity']
        )
        
        self.recovery_counter = Counter(
            'app_error_recoveries_total',
            'Total number of error recoveries',
            ['strategy', 'success']
        )
        
        # 히스토그램
        self.error_duration = Histogram(
            'app_error_duration_seconds',
            'Time spent handling errors'
        )
        
        # 게이지
        self.circuit_breaker_state = Gauge(
            'app_circuit_breaker_state',
            'Circuit breaker state (0=closed, 1=open, 2=half-open)',
            ['circuit_name']
        )
    
    def record_error(self, error: Exception, severity: ErrorSeverity):
        """에러 기록"""
        self.error_counter.labels(
            error_type=type(error).__name__,
            severity=severity.value
        ).inc()
    
    def record_recovery(self, strategy: str, success: bool, duration: float):
        """복구 기록"""
        self.recovery_counter.labels(
            strategy=strategy,
            success=str(success)
        ).inc()
        
        self.error_duration.observe(duration)
    
    def update_circuit_state(self, name: str, state: CircuitState):
        """회로 차단기 상태 업데이트"""
        state_value = {
            CircuitState.CLOSED: 0,
            CircuitState.OPEN: 1,
            CircuitState.HALF_OPEN: 2
        }[state]
        
        self.circuit_breaker_state.labels(circuit_name=name).set(state_value)
```

## 실전 에러 처리 예제

```python
class RobustLangChainApplication:
    """견고한 LangChain 애플리케이션"""
    
    def __init__(self):
        # 에러 처리 컴포넌트
        self.logger = StructuredErrorLogger()
        self.metrics = ErrorMetrics()
        self.circuit_breakers = {}
        
        # 재시도 전략
        self.retry_strategies = {
            "rate_limit": RetryStrategy(
                max_attempts=5,
                exponential_base=2,
                retry_on=RateLimitError
            ),
            "network": RetryStrategy(
                max_attempts=3,
                initial_delay=0.5,
                retry_on=(ConnectionError, TimeoutError)
            )
        }
        
        # LLM 설정
        self.primary_llm = ChatOpenAI(model="gpt-4")
        self.fallback_llm = ChatOpenAI(model="gpt-3.5-turbo")
        
        # 워크플로우
        self.workflow = self._build_workflow()
    
    def _build_workflow(self):
        """워크플로우 구성"""
        workflow = StateGraph(Dict[str, Any])
        
        # 에러 처리가 포함된 노드들
        workflow.add_node(
            "input_validation",
            self._with_error_handling(self.validate_input)
        )
        workflow.add_node(
            "llm_processing",
            self._with_error_handling(self.process_with_llm)
        )
        workflow.add_node(
            "output_formatting",
            self._with_error_handling(self.format_output)
        )
        
        # 플로우 설정
        workflow.set_entry_point("input_validation")
        workflow.add_edge("input_validation", "llm_processing")
        workflow.add_edge("llm_processing", "output_formatting")
        workflow.add_edge("output_formatting", END)
        
        return workflow.compile()
    
    def _with_error_handling(self, func: Callable):
        """에러 처리 래퍼"""
        async def wrapper(state: Dict[str, Any]) -> Dict[str, Any]:
            start_time = time.time()
            
            try:
                # 회로 차단기 가져오기
                func_name = func.__name__
                if func_name not in self.circuit_breakers:
                    self.circuit_breakers[func_name] = CircuitBreaker()
                
                circuit = self.circuit_breakers[func_name]
                
                # 함수 실행
                result = await circuit.call(func, state)
                
                return result
            
            except Exception as e:
                duration = time.time() - start_time
                
                # 에러 로깅
                self.logger.log_error(
                    e,
                    context={"function": func.__name__, "state": state},
                    severity=self._determine_severity(e)
                )
                
                # 메트릭 기록
                self.metrics.record_error(e, self._determine_severity(e))
                
                # 복구 시도
                recovery_result = await self._attempt_recovery(
                    func, state, e
                )
                
                if recovery_result["success"]:
                    self.metrics.record_recovery(
                        recovery_result["strategy"],
                        True,
                        duration
                    )
                    return recovery_result["result"]
                else:
                    self.metrics.record_recovery(
                        recovery_result["strategy"],
                        False,
                        duration
                    )
                    raise
        
        return wrapper
    
    async def _attempt_recovery(
        self,
        func: Callable,
        state: Dict[str, Any],
        error: Exception
    ) -> Dict[str, Any]:
        """복구 시도"""
        
        # 에러 유형별 복구 전략
        if isinstance(error, RateLimitError):
            # 재시도 전략 사용
            try:
                result = await retry_with_strategy(
                    func,
                    self.retry_strategies["rate_limit"],
                    state
                )
                return {"success": True, "strategy": "retry", "result": result}
            except:
                pass
        
        elif isinstance(error, TokenLimitError):
            # 프롬프트 압축 시도
            try:
                compressed_state = self._compress_state(state)
                result = await func(compressed_state)
                return {"success": True, "strategy": "compress", "result": result}
            except:
                pass
        
        elif isinstance(error, ContentFilterError):
            # 폴백 LLM 사용
            try:
                result = await self._use_fallback_llm(state)
                return {"success": True, "strategy": "fallback", "result": result}
            except:
                pass
        
        return {"success": False, "strategy": "none", "result": None}
    
    async def process_with_llm(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """LLM 처리"""
        prompt = state["prompt"]
        
        # 토큰 수 확인
        token_count = len(tiktoken.encoding_for_model("gpt-4").encode(prompt))
        if token_count > 8000:
            raise TokenLimitError(token_count, 8000)
        
        # LLM 호출
        response = await self.primary_llm.ainvoke(prompt)
        
        return {"response": response.content}
    
    def _determine_severity(self, error: Exception) -> ErrorSeverity:
        """에러 심각도 결정"""
        if isinstance(error, (TokenLimitError, RateLimitError)):
            return ErrorSeverity.MEDIUM
        elif isinstance(error, ContentFilterError):
            return ErrorSeverity.HIGH
        elif isinstance(error, (ConnectionError, TimeoutError)):
            return ErrorSeverity.LOW
        else:
            return ErrorSeverity.HIGH
```

## 모범 사례

### 1. 에러 분류와 우선순위

```python
ERROR_PRIORITY = {
    # 즉시 처리 필요
    "CRITICAL": [
        "AuthenticationError",
        "DataCorruptionError",
        "SecurityViolationError"
    ],
    
    # 재시도 가능
    "RETRIABLE": [
        "RateLimitError",
        "ConnectionError",
        "TimeoutError"
    ],
    
    # 폴백 필요
    "FALLBACK": [
        "TokenLimitError",
        "ModelUnavailableError",
        "ContentFilterError"
    ],
    
    # 무시 가능
    "IGNORABLE": [
        "DeprecationWarning",
        "PerformanceWarning"
    ]
}
```

### 2. 에러 문서화

```python
class DocumentedError(Exception):
    """문서화된 에러"""
    
    # 에러 문서
    ERROR_DOCS = {
        "E001": {
            "description": "Token limit exceeded",
            "cause": "Input prompt is too long",
            "solution": "Reduce prompt size or use compression",
            "reference": "https://docs.example.com/errors/E001"
        }
    }
    
    def __init__(self, error_code: str, **kwargs):
        self.error_code = error_code
        self.doc = self.ERROR_DOCS.get(error_code, {})
        
        message = self.doc.get("description", "Unknown error")
        super().__init__(message)
```

### 3. 에러 보고서

```python
class ErrorReporter:
    """에러 보고서 생성"""
    
    def generate_report(
        self,
        start_date: datetime,
        end_date: datetime
    ) -> Dict[str, Any]:
        """에러 보고서 생성"""
        return {
            "summary": {
                "total_errors": self.get_total_errors(start_date, end_date),
                "error_rate": self.get_error_rate(start_date, end_date),
                "mttr": self.get_mean_time_to_recovery(start_date, end_date)
            },
            "top_errors": self.get_top_errors(start_date, end_date),
            "recovery_success_rate": self.get_recovery_success_rate(start_date, end_date),
            "recommendations": self.generate_recommendations()
        }
```

## 요약

- 체계적인 에러 분류로 적절한 처리 전략 적용
- 재시도, 회로 차단기, 폴백 등 다양한 패턴 활용
- LangGraph의 상태 관리로 복잡한 에러 처리 구현
- 구조화된 로깅과 메트릭으로 모니터링 강화
- 에러 문서화와 보고서로 지속적인 개선

---

[← 메인으로](../README.md)