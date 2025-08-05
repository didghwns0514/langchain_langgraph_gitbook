# Chapter 5: 노드와 엣지

## 학습 목표

이 장을 마치면 다음을 마스터하게 됩니다:
- 노드의 역할과 구현 방법
- 다양한 엣지 타입과 활용법
- 조건부 라우팅의 구현
- 병렬 처리와 동기화

## 5.1 노드(Node)의 이해

### 노드란 무엇인가?

노드는 그래프에서 실제 작업을 수행하는 단위입니다. 각 노드는 상태를 받아서 처리하고, 업데이트된 상태를 반환합니다.

```python
from langgraph.graph import StateGraph
from typing import TypedDict, Dict

class State(TypedDict):
    input: str
    output: str
    step_count: int

def simple_node(state: State) -> Dict:
    """가장 기본적인 노드"""
    # 상태에서 데이터 읽기
    current_input = state["input"]
    
    # 처리 로직
    processed = current_input.upper()
    
    # 상태 업데이트 반환
    return {
        "output": processed,
        "step_count": state.get("step_count", 0) + 1
    }
```

### 노드의 종류

```python
# 1. 처리 노드
def processing_node(state: State) -> Dict:
    """데이터를 변환하는 노드"""
    result = transform_data(state["input"])
    return {"output": result}

# 2. 결정 노드
def decision_node(state: State) -> Dict:
    """다음 경로를 결정하는 노드"""
    if len(state["input"]) > 100:
        return {"next_step": "summarize"}
    else:
        return {"next_step": "expand"}

# 3. 검증 노드
def validation_node(state: State) -> Dict:
    """상태를 검증하는 노드"""
    if not state.get("output"):
        return {"error": "Output is empty", "valid": False}
    return {"valid": True}

# 4. 집계 노드
def aggregation_node(state: State) -> Dict:
    """여러 결과를 집계하는 노드"""
    results = state.get("partial_results", [])
    final_result = aggregate_results(results)
    return {"final_result": final_result}
```

### 노드 구현 패턴

```python
class NodePatterns:
    """다양한 노드 구현 패턴"""
    
    @staticmethod
    def with_error_handling(state: State) -> Dict:
        """에러 처리가 포함된 노드"""
        try:
            result = risky_operation(state["input"])
            return {"output": result, "status": "success"}
        except Exception as e:
            return {
                "error": str(e),
                "status": "failed",
                "should_retry": True
            }
    
    @staticmethod
    def with_logging(state: State) -> Dict:
        """로깅이 포함된 노드"""
        import logging
        
        logger = logging.getLogger(__name__)
        logger.info(f"Processing input: {state['input'][:50]}...")
        
        result = process_with_monitoring(state["input"])
        
        logger.info(f"Processing complete. Output size: {len(result)}")
        return {"output": result}
    
    @staticmethod
    async def async_node(state: State) -> Dict:
        """비동기 노드"""
        result = await async_api_call(state["input"])
        return {"output": result}
```

## 5.2 엣지(Edge)의 종류와 활용

### 기본 엣지

```python
from langgraph.graph import StateGraph, END

workflow = StateGraph(State)

# 노드 추가
workflow.add_node("start", start_node)
workflow.add_node("process", process_node)
workflow.add_node("end", end_node)

# 1. 단순 엣지: A -> B
workflow.add_edge("start", "process")
workflow.add_edge("process", "end")
workflow.add_edge("end", END)

# 시작점 설정
workflow.set_entry_point("start")
```

### 조건부 엣지

```python
def routing_function(state: State) -> str:
    """상태에 따라 다음 노드 결정"""
    if state.get("error"):
        return "error_handler"
    elif state.get("needs_review"):
        return "review"
    elif state.get("completed"):
        return "finalize"
    else:
        return "continue_processing"

# 조건부 엣지 추가
workflow.add_conditional_edges(
    "process",  # 소스 노드
    routing_function,  # 라우팅 함수
    {
        "error_handler": "handle_error",
        "review": "human_review",
        "finalize": "final_node",
        "continue_processing": "next_process"
    }
)
```

### 복잡한 라우팅 로직

```python
from typing import Literal

def complex_router(state: State) -> Literal["path_a", "path_b", "path_c", "end"]:
    """복잡한 라우팅 로직"""
    score = calculate_score(state)
    priority = state.get("priority", "normal")
    
    if score > 0.9 and priority == "high":
        return "path_a"  # 빠른 처리 경로
    elif score > 0.5:
        return "path_b"  # 일반 처리 경로
    elif score > 0:
        return "path_c"  # 상세 검토 경로
    else:
        return "end"  # 종료

# 다중 조건 라우팅
workflow.add_conditional_edges(
    "analyzer",
    complex_router,
    {
        "path_a": "fast_track",
        "path_b": "normal_process",
        "path_c": "detailed_review",
        "end": END
    }
)
```

## 5.3 시작점과 종료점

### 시작점 설정

```python
# 단일 시작점
workflow.set_entry_point("initialization")

# 조건부 시작점 (초기 상태에 따라)
def entry_router(state: State) -> str:
    if state.get("resume_from"):
        return state["resume_from"]
    return "start"

workflow.set_conditional_entry_point(
    entry_router,
    {
        "start": "initialization",
        "middle": "processing",
        "review": "human_review"
    }
)
```

### 다양한 종료 패턴

```python
# 1. 명시적 종료
workflow.add_edge("final_node", END)

# 2. 조건부 종료
def should_end(state: State) -> str:
    if state.get("iterations", 0) > 10:
        return "end"
    return "continue"

workflow.add_conditional_edges(
    "check_node",
    should_end,
    {
        "end": END,
        "continue": "process_more"
    }
)

# 3. 다중 종료점
workflow.add_edge("success_node", END)
workflow.add_edge("failure_node", END)
workflow.add_edge("timeout_node", END)
```

## 5.4 병렬 처리

### 병렬 노드 실행

```python
from langgraph.graph import StateGraph
from typing import List, Dict

class ParallelState(TypedDict):
    input_data: str
    results: Dict[str, str]
    processed_by: List[str]

# 병렬로 실행될 노드들
def analyzer_a(state: ParallelState) -> Dict:
    result = analyze_method_a(state["input_data"])
    return {
        "results": {"method_a": result},
        "processed_by": ["analyzer_a"]
    }

def analyzer_b(state: ParallelState) -> Dict:
    result = analyze_method_b(state["input_data"])
    return {
        "results": {"method_b": result},
        "processed_by": ["analyzer_b"]
    }

def analyzer_c(state: ParallelState) -> Dict:
    result = analyze_method_c(state["input_data"])
    return {
        "results": {"method_c": result},
        "processed_by": ["analyzer_c"]
    }

# 병렬 처리 설정
workflow = StateGraph(ParallelState)

# 분기점
workflow.add_node("splitter", lambda x: x)

# 병렬 노드들
workflow.add_node("analyzer_a", analyzer_a)
workflow.add_node("analyzer_b", analyzer_b)
workflow.add_node("analyzer_c", analyzer_c)

# 집계 노드
def aggregator(state: ParallelState) -> Dict:
    # 모든 결과가 도착했는지 확인
    if len(state.get("results", {})) >= 3:
        final_result = combine_results(state["results"])
        return {"final_result": final_result}
    return {}

workflow.add_node("aggregator", aggregator)

# 병렬 실행 설정
workflow.add_edge("splitter", "analyzer_a")
workflow.add_edge("splitter", "analyzer_b")
workflow.add_edge("splitter", "analyzer_c")

# 모든 분석기가 집계기로
workflow.add_edge("analyzer_a", "aggregator")
workflow.add_edge("analyzer_b", "aggregator")
workflow.add_edge("analyzer_c", "aggregator")
```

### 동적 병렬 처리

```python
def create_dynamic_parallel_workflow(tasks: List[str]):
    """동적으로 병렬 워크플로우 생성"""
    workflow = StateGraph(Dict)
    
    # 작업 분배 노드
    def distributor(state: Dict) -> Dict:
        return {"tasks": tasks, "status": "distributed"}
    
    workflow.add_node("distributor", distributor)
    workflow.set_entry_point("distributor")
    
    # 각 작업에 대한 노드 생성
    for i, task in enumerate(tasks):
        node_name = f"worker_{i}"
        
        def create_worker(task_name):
            def worker(state: Dict) -> Dict:
                result = process_task(task_name, state)
                return {
                    f"result_{task_name}": result,
                    "completed_tasks": [task_name]
                }
            return worker
        
        workflow.add_node(node_name, create_worker(task))
        workflow.add_edge("distributor", node_name)
        workflow.add_edge(node_name, "collector")
    
    # 수집 노드
    def collector(state: Dict) -> Dict:
        completed = len(state.get("completed_tasks", []))
        if completed >= len(tasks):
            return {"all_complete": True}
        return {}
    
    workflow.add_node("collector", collector)
    workflow.add_edge("collector", END)
    
    return workflow.compile()
```

## 5.5 순환 구조와 루프

### 기본 루프 구조

```python
class LoopState(TypedDict):
    counter: int
    data: str
    max_iterations: int
    results: List[str]

def process_loop_node(state: LoopState) -> Dict:
    """반복 처리 노드"""
    current = state["counter"]
    processed = f"Iteration {current}: {state['data']}"
    
    return {
        "counter": current + 1,
        "results": [processed]
    }

def should_continue(state: LoopState) -> str:
    """루프 계속 여부 결정"""
    if state["counter"] >= state["max_iterations"]:
        return "exit"
    
    # 조건부 종료
    if "STOP" in state.get("data", ""):
        return "exit"
    
    return "continue"

# 루프 구성
workflow = StateGraph(LoopState)
workflow.add_node("process", process_loop_node)
workflow.add_node("finalize", lambda x: {"status": "completed"})

workflow.set_entry_point("process")

workflow.add_conditional_edges(
    "process",
    should_continue,
    {
        "continue": "process",  # 자기 자신으로 되돌아감
        "exit": "finalize"
    }
)

workflow.add_edge("finalize", END)
```

### 중첩 루프

```python
class NestedLoopState(TypedDict):
    outer_counter: int
    inner_counter: int
    matrix: List[List[int]]
    current_row: int
    current_col: int

def outer_loop_node(state: NestedLoopState) -> Dict:
    """외부 루프 노드"""
    return {
        "current_row": state["outer_counter"],
        "inner_counter": 0  # 내부 루프 초기화
    }

def inner_loop_node(state: NestedLoopState) -> Dict:
    """내부 루프 노드"""
    row = state["current_row"]
    col = state["inner_counter"]
    
    # 매트릭스 처리
    value = process_cell(state["matrix"][row][col])
    
    return {
        "matrix": update_matrix(state["matrix"], row, col, value),
        "inner_counter": col + 1
    }

def inner_loop_condition(state: NestedLoopState) -> str:
    if state["inner_counter"] >= len(state["matrix"][0]):
        return "outer_loop"
    return "inner_loop"

def outer_loop_condition(state: NestedLoopState) -> str:
    if state["outer_counter"] >= len(state["matrix"]) - 1:
        return "end"
    return {
        "outer_counter": state["outer_counter"] + 1
    }
```

## 5.6 고급 노드 패턴

### 재시도 가능한 노드

```python
class RetryableState(TypedDict):
    data: str
    retry_count: int
    max_retries: int
    last_error: Optional[str]

def retryable_node(state: RetryableState) -> Dict:
    """재시도 가능한 노드"""
    try:
        # 실패할 수 있는 작업
        result = unreliable_operation(state["data"])
        return {
            "output": result,
            "retry_count": 0,  # 성공 시 초기화
            "last_error": None
        }
    except Exception as e:
        return {
            "retry_count": state["retry_count"] + 1,
            "last_error": str(e)
        }

def retry_router(state: RetryableState) -> str:
    """재시도 라우팅"""
    if state.get("output"):
        return "success"
    elif state["retry_count"] < state["max_retries"]:
        return "retry"
    else:
        return "failure"

workflow.add_conditional_edges(
    "retryable",
    retry_router,
    {
        "retry": "retryable",  # 자기 자신으로
        "success": "next_step",
        "failure": "error_handler"
    }
)
```

### 캐싱 노드

```python
class CachedState(TypedDict):
    input_key: str
    cache: Dict[str, Any]
    result: Optional[Any]

def cached_node(state: CachedState) -> Dict:
    """캐싱이 적용된 노드"""
    cache_key = state["input_key"]
    cache = state.get("cache", {})
    
    # 캐시 확인
    if cache_key in cache:
        print(f"Cache hit for {cache_key}")
        return {"result": cache[cache_key]}
    
    # 캐시 미스 - 계산 수행
    print(f"Cache miss for {cache_key}")
    result = expensive_computation(cache_key)
    
    # 캐시 업데이트
    new_cache = cache.copy()
    new_cache[cache_key] = result
    
    return {
        "result": result,
        "cache": new_cache
    }
```

### 타임아웃 노드

```python
import asyncio
from concurrent.futures import TimeoutError

def timeout_node(timeout_seconds: int = 30):
    """타임아웃이 있는 노드 생성"""
    def node_with_timeout(state: Dict) -> Dict:
        import signal
        
        def timeout_handler(signum, frame):
            raise TimeoutError("Operation timed out")
        
        # 타임아웃 설정
        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(timeout_seconds)
        
        try:
            # 시간이 오래 걸릴 수 있는 작업
            result = long_running_operation(state)
            signal.alarm(0)  # 타임아웃 해제
            return {"result": result}
        except TimeoutError:
            signal.alarm(0)
            return {"error": "Operation timed out", "timeout": True}
    
    return node_with_timeout
```

## 5.7 노드 간 통신 패턴

### 메시지 패싱

```python
class MessagePassingState(TypedDict):
    messages: List[Dict[str, Any]]
    node_outputs: Dict[str, Any]

def sender_node(state: MessagePassingState) -> Dict:
    """메시지를 보내는 노드"""
    message = {
        "from": "sender",
        "to": "receiver",
        "content": "Important data",
        "timestamp": datetime.now()
    }
    
    return {"messages": [message]}

def receiver_node(state: MessagePassingState) -> Dict:
    """메시지를 받는 노드"""
    # 자신에게 온 메시지 필터링
    my_messages = [
        msg for msg in state["messages"]
        if msg.get("to") == "receiver"
    ]
    
    if my_messages:
        # 메시지 처리
        response = process_messages(my_messages)
        return {"node_outputs": {"receiver": response}}
    
    return {}
```

### 공유 상태 패턴

```python
class SharedState(TypedDict):
    shared_data: Dict[str, Any]
    locks: Dict[str, bool]

def writer_node(node_id: str):
    """공유 데이터를 쓰는 노드"""
    def write(state: SharedState) -> Dict:
        # 락 확인
        if state.get("locks", {}).get("shared_data", False):
            return {"error": "Resource locked"}
        
        # 락 획득
        locks = state.get("locks", {}).copy()
        locks["shared_data"] = True
        
        # 데이터 쓰기
        shared_data = state.get("shared_data", {}).copy()
        shared_data[node_id] = generate_data()
        
        # 락 해제
        locks["shared_data"] = False
        
        return {
            "shared_data": shared_data,
            "locks": locks
        }
    
    return write
```

## 실습 프로젝트: 복잡한 워크플로우 구현

```python
# 문서 처리 파이프라인
from enum import Enum
from typing import List, Dict, Optional

class DocumentType(Enum):
    PDF = "pdf"
    TEXT = "text"
    IMAGE = "image"

class ProcessingStage(Enum):
    UPLOAD = "upload"
    CLASSIFY = "classify"
    EXTRACT = "extract"
    ANALYZE = "analyze"
    SUMMARIZE = "summarize"
    COMPLETE = "complete"

class DocumentState(TypedDict):
    document_id: str
    document_type: Optional[DocumentType]
    raw_content: bytes
    extracted_text: Optional[str]
    analysis_results: Dict[str, Any]
    summary: Optional[str]
    stage: ProcessingStage
    error: Optional[str]
    metadata: Dict[str, Any]

class DocumentProcessor:
    def __init__(self):
        self.workflow = StateGraph(DocumentState)
        self._build_workflow()
    
    def _build_workflow(self):
        # 노드 추가
        self.workflow.add_node("upload", self.upload_node)
        self.workflow.add_node("classifier", self.classify_node)
        self.workflow.add_node("pdf_extractor", self.pdf_extractor_node)
        self.workflow.add_node("text_processor", self.text_processor_node)
        self.workflow.add_node("image_analyzer", self.image_analyzer_node)
        self.workflow.add_node("content_analyzer", self.analyze_node)
        self.workflow.add_node("summarizer", self.summarize_node)
        self.workflow.add_node("error_handler", self.error_handler_node)
        
        # 시작점
        self.workflow.set_entry_point("upload")
        
        # 기본 플로우
        self.workflow.add_edge("upload", "classifier")
        
        # 문서 타입별 라우팅
        self.workflow.add_conditional_edges(
            "classifier",
            self.route_by_type,
            {
                "pdf": "pdf_extractor",
                "text": "text_processor",
                "image": "image_analyzer",
                "error": "error_handler"
            }
        )
        
        # 추출 후 분석으로
        self.workflow.add_edge("pdf_extractor", "content_analyzer")
        self.workflow.add_edge("text_processor", "content_analyzer")
        self.workflow.add_edge("image_analyzer", "content_analyzer")
        
        # 분석 후 요약
        self.workflow.add_edge("content_analyzer", "summarizer")
        
        # 완료
        self.workflow.add_edge("summarizer", END)
        self.workflow.add_edge("error_handler", END)
    
    def upload_node(self, state: DocumentState) -> Dict:
        """문서 업로드 처리"""
        return {
            "stage": ProcessingStage.CLASSIFY,
            "metadata": {
                "upload_time": datetime.now().isoformat(),
                "size": len(state["raw_content"])
            }
        }
    
    def classify_node(self, state: DocumentState) -> Dict:
        """문서 타입 분류"""
        try:
            doc_type = detect_document_type(state["raw_content"])
            return {
                "document_type": doc_type,
                "stage": ProcessingStage.EXTRACT
            }
        except Exception as e:
            return {"error": f"Classification failed: {str(e)}"}
    
    def route_by_type(self, state: DocumentState) -> str:
        """문서 타입에 따른 라우팅"""
        if state.get("error"):
            return "error"
        
        doc_type = state.get("document_type")
        if doc_type == DocumentType.PDF:
            return "pdf"
        elif doc_type == DocumentType.TEXT:
            return "text"
        elif doc_type == DocumentType.IMAGE:
            return "image"
        else:
            return "error"
    
    def pdf_extractor_node(self, state: DocumentState) -> Dict:
        """PDF 텍스트 추출"""
        try:
            text = extract_pdf_text(state["raw_content"])
            return {
                "extracted_text": text,
                "stage": ProcessingStage.ANALYZE
            }
        except Exception as e:
            return {"error": f"PDF extraction failed: {str(e)}"}
    
    def analyze_node(self, state: DocumentState) -> Dict:
        """콘텐츠 분석"""
        text = state.get("extracted_text", "")
        
        # 다양한 분석 수행
        analysis = {
            "sentiment": analyze_sentiment(text),
            "entities": extract_entities(text),
            "topics": extract_topics(text),
            "language": detect_language(text)
        }
        
        return {
            "analysis_results": analysis,
            "stage": ProcessingStage.SUMMARIZE
        }
    
    def summarize_node(self, state: DocumentState) -> Dict:
        """문서 요약 생성"""
        text = state.get("extracted_text", "")
        analysis = state.get("analysis_results", {})
        
        summary = generate_summary(text, analysis)
        
        return {
            "summary": summary,
            "stage": ProcessingStage.COMPLETE
        }
    
    def error_handler_node(self, state: DocumentState) -> Dict:
        """에러 처리"""
        error_msg = state.get("error", "Unknown error")
        
        # 에러 로깅
        log_error(state["document_id"], error_msg)
        
        # 복구 시도 또는 사용자 알림
        return {
            "stage": ProcessingStage.COMPLETE,
            "metadata": {
                **state.get("metadata", {}),
                "error_handled": True,
                "error_message": error_msg
            }
        }

# 사용 예제
processor = DocumentProcessor()
app = processor.workflow.compile()

# 문서 처리
result = app.invoke({
    "document_id": "doc_123",
    "raw_content": read_file("document.pdf"),
    "stage": ProcessingStage.UPLOAD
})

print(f"Summary: {result.get('summary')}")
print(f"Analysis: {result.get('analysis_results')}")
```

## 실습 과제

1. 재시도 로직이 포함된 API 호출 워크플로우 구현
2. 병렬 데이터 처리 파이프라인 구축
3. 조건부 승인 워크플로우 만들기
4. 순환 참조가 있는 그래프 구현
5. 동적 노드 생성 시스템 개발

## 요약

- 노드는 상태를 받아 처리하고 업데이트를 반환
- 엣지는 노드 간 연결을 정의 (단순, 조건부)
- 조건부 라우팅으로 동적 워크플로우 구현
- 병렬 처리로 성능 향상
- 루프와 순환 구조로 반복 작업 처리
- 다양한 노드 패턴으로 견고한 시스템 구축

## 다음 장 예고

다음 장에서는 LangChain의 메모리 시스템과 대화 관리에 대해 알아보겠습니다. 다양한 메모리 타입과 LangGraph에서의 활용법을 다룰 예정입니다.

---

[← 이전: Chapter 4](chapter04.md) | [다음: Chapter 6 →](chapter06.md)