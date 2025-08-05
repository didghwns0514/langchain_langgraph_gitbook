# Chapter 4: 상태관리의 이해

## 학습 목표

이 장을 마치면 다음을 완벽히 이해하게 됩니다:
- Dictionary와 TypedDict를 사용한 상태 정의
- Annotated를 활용한 상태 업데이트 메커니즘
- 상태 reducer의 동작 원리
- 실전에서의 상태 관리 패턴

## 4.1 왜 상태 관리가 중요한가?

### 상태 관리의 필요성

LangGraph에서 상태는 워크플로우의 중심입니다. 각 노드는 상태를 읽고, 처리하고, 업데이트합니다.

```python
# 상태 없이는...
def process_without_state(input_text):
    # 이전 처리 결과를 알 수 없음
    # 다음 노드에 정보 전달 불가
    result = llm.invoke(input_text)
    return result  # 어디로 갈까?

# 상태가 있으면...
def process_with_state(state: dict):
    # 이전 노드의 결과 활용 가능
    previous_result = state.get("previous_result")
    
    # 처리
    new_result = llm.invoke(f"{previous_result} {state['input']}")
    
    # 다음 노드를 위한 상태 업데이트
    return {
        "previous_result": new_result,
        "step_count": state.get("step_count", 0) + 1
    }
```

## 4.2 Dictionary 기반 상태 관리

### 기본 Dictionary 상태

```python
from langgraph.graph import StateGraph

# 가장 간단한 형태
workflow = StateGraph(dict)

def node_a(state: dict) -> dict:
    # 상태 읽기
    current_value = state.get("counter", 0)
    
    # 상태 업데이트
    return {
        "counter": current_value + 1,
        "messages": ["Node A processed"]
    }

# 문제점: 타입 안정성 없음, 자동완성 없음, 실수 가능성 높음
```

### Dictionary 상태의 한계

```python
def problematic_node(state: dict) -> dict:
    # 오타 - 런타임에서만 발견 가능
    mesages = state.get("mesages", [])  # 'messages' 오타
    
    # 타입 불일치 - 예상치 못한 에러
    counter = state["counter"]
    return {
        "counter": counter + "1"  # 문자열 더하기 시도
    }
```

## 4.3 TypedDict로 타입 안전성 확보

### TypedDict 기본 사용법

```python
from typing import TypedDict, List

class GraphState(TypedDict):
    """그래프 상태 스키마 정의"""
    messages: List[str]
    counter: int
    user_input: str
    processing_complete: bool

# 이제 타입 체크 가능
workflow = StateGraph(GraphState)

def safe_node(state: GraphState) -> GraphState:
    # IDE 자동완성 지원
    messages = state["messages"]  # List[str] 타입
    counter = state["counter"]    # int 타입
    
    # 타입 체크로 오류 방지
    return {
        "messages": messages + ["New message"],
        "counter": counter + 1,
        "user_input": state["user_input"],
        "processing_complete": False
    }
```

### Optional 필드와 기본값

```python
from typing import Optional, Dict, Any

class AdvancedState(TypedDict, total=False):
    """일부 필드는 선택적"""
    # 필수 필드
    messages: List[str]
    
    # 선택적 필드
    metadata: Optional[Dict[str, Any]]
    error_message: Optional[str]
    retry_count: int  # total=False로 인해 선택적

def handle_optional_fields(state: AdvancedState) -> AdvancedState:
    # 안전한 접근
    retry_count = state.get("retry_count", 0)
    metadata = state.get("metadata", {})
    
    if retry_count > 3:
        return {
            "messages": state["messages"],
            "error_message": "Max retries exceeded",
            "retry_count": retry_count
        }
    
    return {
        "messages": state["messages"],
        "retry_count": retry_count + 1,
        "metadata": {**metadata, "last_attempt": "timestamp"}
    }
```

## 4.4 Annotated와 Reducer 패턴

### Annotated의 마법

```python
from typing import Annotated
import operator

class StateWithReducers(TypedDict):
    # operator.add를 reducer로 사용
    messages: Annotated[List[str], operator.add]
    
    # 커스텀 reducer
    counter: Annotated[int, lambda x, y: x + y]
    
    # 최신 값으로 대체
    current_user: Annotated[str, lambda x, y: y]
    
    # 최대값 유지
    max_score: Annotated[int, max]

# 동작 원리
def understanding_reducers(state: StateWithReducers) -> dict:
    # 이 반환값이 기존 상태와 어떻게 병합되는가?
    return {
        "messages": ["New message"],  # 기존 messages 리스트에 추가됨
        "counter": 5,                 # 기존 counter에 5가 더해짐
        "current_user": "Alice",      # 기존 값을 대체
        "max_score": 95              # 기존 값과 95 중 큰 값 선택
    }
```

### Reducer 동작 상세 분석

```python
# 초기 상태
initial_state = {
    "messages": ["Hello"],
    "counter": 10,
    "current_user": "Bob",
    "max_score": 90
}

# 노드 실행 후 반환값
node_output = {
    "messages": ["World"],
    "counter": 5,
    "current_user": "Alice",
    "max_score": 95
}

# Reducer 적용 후 최종 상태
final_state = {
    "messages": ["Hello", "World"],  # operator.add 적용
    "counter": 15,                   # 10 + 5
    "current_user": "Alice",         # 최신 값으로 대체
    "max_score": 95                  # max(90, 95)
}
```

### 커스텀 Reducer 만들기

```python
from typing import Sequence
from langchain_core.messages import BaseMessage

# 메시지 병합 reducer
def add_messages(left: Sequence[BaseMessage], right: Sequence[BaseMessage]) -> Sequence[BaseMessage]:
    """메시지를 지능적으로 병합"""
    result = list(left)
    
    for msg in right:
        # 중복 제거 로직
        if msg not in result:
            result.append(msg)
    
    # 최대 메시지 수 제한
    if len(result) > 100:
        # 오래된 메시지 요약
        summary = summarize_messages(result[:50])
        result = [summary] + result[50:]
    
    return result

# 사용자 정의 집계 reducer
def aggregate_scores(current: dict, new: dict) -> dict:
    """점수를 카테고리별로 집계"""
    result = current.copy()
    
    for category, score in new.items():
        if category in result:
            result[category] = (result[category] + score) / 2  # 평균
        else:
            result[category] = score
    
    return result

class CustomState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    scores: Annotated[dict, aggregate_scores]
```

## 4.5 실전 상태 관리 패턴

### 패턴 1: 대화 상태 관리

```python
from datetime import datetime
from enum import Enum

class ConversationStage(str, Enum):
    GREETING = "greeting"
    GATHERING_INFO = "gathering_info"
    PROCESSING = "processing"
    COMPLETE = "complete"

class ConversationState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]
    stage: ConversationStage
    user_info: Dict[str, Any]
    context: Dict[str, Any]
    created_at: datetime
    updated_at: datetime

def conversation_node(state: ConversationState) -> Dict:
    current_stage = state["stage"]
    
    if current_stage == ConversationStage.GREETING:
        # 인사 처리
        response = "안녕하세요! 무엇을 도와드릴까요?"
        next_stage = ConversationStage.GATHERING_INFO
    
    elif current_stage == ConversationStage.GATHERING_INFO:
        # 정보 수집
        last_message = state["messages"][-1].content
        user_info = extract_user_info(last_message)
        
        return {
            "messages": [AIMessage(content="정보를 확인했습니다.")],
            "stage": ConversationStage.PROCESSING,
            "user_info": user_info,
            "updated_at": datetime.now()
        }
    
    # ... 다른 단계들
```

### 패턴 2: 작업 추적 상태

```python
class TaskStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"

class TaskTrackingState(TypedDict):
    tasks: Annotated[List[Dict], operator.add]
    current_task_id: Optional[str]
    completed_tasks: Annotated[List[str], operator.add]
    failed_tasks: Annotated[List[str], operator.add]
    metrics: Annotated[Dict[str, float], lambda x, y: {**x, **y}]

def task_processor(state: TaskTrackingState) -> Dict:
    # 대기 중인 작업 찾기
    pending_tasks = [
        t for t in state["tasks"] 
        if t["id"] not in state["completed_tasks"] 
        and t["id"] not in state["failed_tasks"]
    ]
    
    if not pending_tasks:
        return {"current_task_id": None}
    
    # 다음 작업 선택
    next_task = pending_tasks[0]
    
    try:
        # 작업 처리
        result = process_task(next_task)
        
        return {
            "completed_tasks": [next_task["id"]],
            "current_task_id": None,
            "metrics": {
                "completion_rate": len(state["completed_tasks"]) / len(state["tasks"]),
                "last_completion_time": time.time()
            }
        }
    except Exception as e:
        return {
            "failed_tasks": [next_task["id"]],
            "current_task_id": None,
            "metrics": {"last_error": str(e)}
        }
```

### 패턴 3: 중첩된 상태 구조

```python
class DocumentMetadata(TypedDict):
    title: str
    author: str
    created_date: str
    word_count: int

class ProcessingResult(TypedDict):
    summary: str
    key_points: List[str]
    sentiment: float

class NestedState(TypedDict):
    documents: Annotated[List[DocumentMetadata], operator.add]
    processing_results: Annotated[Dict[str, ProcessingResult], lambda x, y: {**x, **y}]
    global_summary: str
    total_processed: Annotated[int, operator.add]

def document_processor(state: NestedState) -> Dict:
    # 처리되지 않은 문서 찾기
    processed_ids = set(state["processing_results"].keys())
    unprocessed = [
        doc for doc in state["documents"]
        if doc["title"] not in processed_ids
    ]
    
    if not unprocessed:
        # 모든 문서 처리 완료 - 전체 요약 생성
        all_summaries = [
            result["summary"] 
            for result in state["processing_results"].values()
        ]
        global_summary = generate_global_summary(all_summaries)
        
        return {"global_summary": global_summary}
    
    # 다음 문서 처리
    doc = unprocessed[0]
    result = process_document(doc)
    
    return {
        "processing_results": {doc["title"]: result},
        "total_processed": 1
    }
```

## 4.6 상태 검증과 유효성 확인

### 상태 검증 데코레이터

```python
from functools import wraps

def validate_state(required_fields: List[str]):
    """상태 유효성 검증 데코레이터"""
    def decorator(func):
        @wraps(func)
        def wrapper(state: dict) -> dict:
            # 필수 필드 확인
            for field in required_fields:
                if field not in state:
                    raise ValueError(f"Required field '{field}' missing in state")
            
            # 타입 검증 (TypedDict 사용 시)
            if hasattr(state.__class__, "__annotations__"):
                for field, expected_type in state.__class__.__annotations__.items():
                    if field in state:
                        actual_value = state[field]
                        # 기본적인 타입 체크
                        if not isinstance(actual_value, expected_type):
                            raise TypeError(
                                f"Field '{field}' expected {expected_type}, "
                                f"got {type(actual_value)}"
                            )
            
            return func(state)
        return wrapper
    return decorator

@validate_state(["messages", "user_input"])
def validated_node(state: GraphState) -> Dict:
    # 이제 messages와 user_input이 있음이 보장됨
    return process_safely(state)
```

### 상태 마이그레이션

```python
def migrate_state_v1_to_v2(old_state: dict) -> dict:
    """구 버전 상태를 새 버전으로 마이그레이션"""
    new_state = old_state.copy()
    
    # 필드 이름 변경
    if "user_name" in new_state:
        new_state["user_info"] = {"name": new_state.pop("user_name")}
    
    # 새 필드 추가
    if "version" not in new_state:
        new_state["version"] = "2.0"
    
    # 타입 변환
    if isinstance(new_state.get("messages"), str):
        new_state["messages"] = [new_state["messages"]]
    
    return new_state
```

## 4.7 고급 상태 관리 기법

### 상태 스냅샷과 롤백

```python
class VersionedState(TypedDict):
    data: Dict[str, Any]
    version: int
    snapshots: Annotated[List[Dict], operator.add]

def create_snapshot(state: VersionedState) -> Dict:
    """현재 상태의 스냅샷 생성"""
    snapshot = {
        "data": state["data"].copy(),
        "version": state["version"],
        "timestamp": datetime.now().isoformat()
    }
    
    return {
        "snapshots": [snapshot],
        "version": state["version"] + 1
    }

def rollback_to_version(state: VersionedState, target_version: int) -> Dict:
    """특정 버전으로 롤백"""
    for snapshot in reversed(state["snapshots"]):
        if snapshot["version"] == target_version:
            return {
                "data": snapshot["data"],
                "version": target_version
            }
    
    raise ValueError(f"Version {target_version} not found")
```

### 상태 압축과 최적화

```python
def compress_messages(messages: List[BaseMessage], max_tokens: int = 2000) -> List[BaseMessage]:
    """메시지 리스트 압축"""
    from tiktoken import encoding_for_model
    
    enc = encoding_for_model("gpt-3.5-turbo")
    total_tokens = 0
    compressed = []
    
    # 최근 메시지부터 확인
    for msg in reversed(messages):
        msg_tokens = len(enc.encode(msg.content))
        
        if total_tokens + msg_tokens > max_tokens:
            # 한계 도달 - 이전 메시지들 요약
            if compressed:
                summary = summarize_messages(messages[:-len(compressed)])
                compressed = [summary] + compressed
            break
        
        compressed.insert(0, msg)
        total_tokens += msg_tokens
    
    return compressed

class OptimizedState(TypedDict):
    messages: Annotated[List[BaseMessage], lambda x, y: compress_messages(x + y)]
    cache: Dict[str, Any]
    
def memory_efficient_node(state: OptimizedState) -> Dict:
    """메모리 효율적인 노드"""
    # 캐시 활용
    cache_key = generate_cache_key(state["messages"][-1])
    
    if cache_key in state["cache"]:
        return {"messages": [AIMessage(content=state["cache"][cache_key])]}
    
    # 처리 및 캐싱
    result = expensive_operation(state["messages"])
    
    return {
        "messages": [AIMessage(content=result)],
        "cache": {cache_key: result}
    }
```

## 실습 프로젝트: 상태 관리 마스터하기

```python
# 복잡한 워크플로우의 상태 관리
from enum import Enum
from datetime import datetime
from typing import List, Dict, Optional, Annotated
import operator

class WorkflowStage(str, Enum):
    INITIALIZATION = "initialization"
    DATA_COLLECTION = "data_collection"
    PROCESSING = "processing"
    VALIDATION = "validation"
    COMPLETION = "completion"

class DataItem(TypedDict):
    id: str
    content: str
    processed: bool
    result: Optional[str]

class ComplexWorkflowState(TypedDict):
    # 기본 추적
    workflow_id: str
    stage: WorkflowStage
    
    # 메시지와 로그
    messages: Annotated[List[BaseMessage], operator.add]
    logs: Annotated[List[str], operator.add]
    
    # 데이터 관리
    data_items: Annotated[List[DataItem], operator.add]
    processed_count: Annotated[int, operator.add]
    
    # 결과와 메트릭
    results: Annotated[Dict[str, Any], lambda x, y: {**x, **y}]
    metrics: Annotated[Dict[str, float], lambda x, y: {**x, **y}]
    
    # 메타데이터
    created_at: datetime
    updated_at: datetime
    error_count: Annotated[int, operator.add]

# 워크플로우 구현
class ComplexWorkflow:
    def __init__(self):
        self.workflow = StateGraph(ComplexWorkflowState)
        self._setup_nodes()
        self._setup_edges()
    
    def _setup_nodes(self):
        self.workflow.add_node("init", self.initialization_node)
        self.workflow.add_node("collect", self.data_collection_node)
        self.workflow.add_node("process", self.processing_node)
        self.workflow.add_node("validate", self.validation_node)
        self.workflow.add_node("complete", self.completion_node)
    
    def initialization_node(self, state: ComplexWorkflowState) -> Dict:
        return {
            "stage": WorkflowStage.DATA_COLLECTION,
            "logs": [f"Workflow {state['workflow_id']} initialized"],
            "messages": [SystemMessage(content="Workflow started")],
            "updated_at": datetime.now()
        }
    
    def data_collection_node(self, state: ComplexWorkflowState) -> Dict:
        # 데이터 수집 로직
        new_data = fetch_data_from_source()
        
        return {
            "stage": WorkflowStage.PROCESSING,
            "data_items": new_data,
            "logs": [f"Collected {len(new_data)} items"],
            "updated_at": datetime.now()
        }
    
    def processing_node(self, state: ComplexWorkflowState) -> Dict:
        # 미처리 항목 찾기
        unprocessed = [
            item for item in state["data_items"]
            if not item["processed"]
        ]
        
        if not unprocessed:
            return {"stage": WorkflowStage.VALIDATION}
        
        # 배치 처리
        batch_size = min(10, len(unprocessed))
        batch = unprocessed[:batch_size]
        
        results = {}
        processed_items = []
        
        for item in batch:
            try:
                result = process_item(item)
                item["processed"] = True
                item["result"] = result
                processed_items.append(item)
                results[item["id"]] = result
            except Exception as e:
                return {
                    "error_count": 1,
                    "logs": [f"Error processing {item['id']}: {str(e)}"]
                }
        
        return {
            "data_items": processed_items,
            "processed_count": len(processed_items),
            "results": results,
            "metrics": {
                "processing_rate": len(processed_items) / batch_size,
                "success_rate": len(processed_items) / len(batch)
            },
            "updated_at": datetime.now()
        }
    
    def validation_node(self, state: ComplexWorkflowState) -> Dict:
        # 결과 검증
        all_results = state["results"]
        validation_passed = all(
            validate_result(result) for result in all_results.values()
        )
        
        if validation_passed:
            return {
                "stage": WorkflowStage.COMPLETION,
                "logs": ["Validation passed"]
            }
        else:
            return {
                "stage": WorkflowStage.PROCESSING,
                "logs": ["Validation failed, reprocessing"],
                "error_count": 1
            }
    
    def completion_node(self, state: ComplexWorkflowState) -> Dict:
        # 최종 보고서 생성
        summary = generate_summary(state)
        
        return {
            "messages": [AIMessage(content=f"Workflow completed: {summary}")],
            "logs": ["Workflow completed successfully"],
            "metrics": {
                "total_duration": (datetime.now() - state["created_at"]).total_seconds(),
                "total_processed": state["processed_count"],
                "error_rate": state["error_count"] / max(state["processed_count"], 1)
            },
            "updated_at": datetime.now()
        }

# 사용
workflow = ComplexWorkflow()
app = workflow.workflow.compile()

initial_state = {
    "workflow_id": "wf_123",
    "stage": WorkflowStage.INITIALIZATION,
    "messages": [],
    "logs": [],
    "data_items": [],
    "processed_count": 0,
    "results": {},
    "metrics": {},
    "created_at": datetime.now(),
    "updated_at": datetime.now(),
    "error_count": 0
}

result = app.invoke(initial_state)
```

## 실습 과제

1. 채팅봇을 위한 상태 스키마 설계
2. 커스텀 reducer 구현 (메시지 중복 제거)
3. 상태 버전 관리 시스템 구현
4. 상태 압축 알고리즘 개발
5. 복잡한 워크플로우 상태 관리 구현

## 요약

- TypedDict는 타입 안전성과 자동완성을 제공
- Annotated와 reducer로 지능적인 상태 업데이트 구현
- operator.add는 리스트 병합, 정수 덧셈 등에 활용
- 커스텀 reducer로 복잡한 병합 로직 구현 가능
- 상태 검증, 압축, 버전 관리 등 고급 기법 활용

## 다음 장 예고

다음 장에서는 LangGraph의 노드와 엣지에 대해 자세히 알아보겠습니다. 조건부 라우팅, 병렬 처리, 서브그래프 등 고급 그래프 구조를 다룰 예정입니다.

---

[← 이전: Chapter 3](chapter03.md) | [다음: Chapter 5 →](chapter05.md)