# LangChain & LangGraph 고급 주제와 추가 내용

## 목차
1. **Human-in-the-Loop 패턴**
2. **스트리밍과 실시간 처리**
3. **서브그래프와 중첩 워크플로우**
4. **영구 저장소와 체크포인트 고급 활용**
5. **LCEL (LangChain Expression Language) 심화**
6. **도구(Tools) 개발과 통합**
7. **보안과 접근 제어**
8. **테스팅 전략**

---

## 1. Human-in-the-Loop 패턴

### 1.1 승인 워크플로우
```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, Literal

class ApprovalState(TypedDict):
    task: str
    result: str
    approved: bool
    human_feedback: str

def ai_process(state: ApprovalState):
    """AI가 작업 수행"""
    task = state["task"]
    
    # AI 처리
    result = llm.invoke(f"다음 작업을 수행하세요: {task}").content
    
    return {
        "result": result,
        "approved": False  # 승인 대기
    }

def human_approval(state: ApprovalState):
    """인간의 승인 대기"""
    print(f"검토 요청: {state['result']}")
    
    # 실제로는 웹 인터페이스나 API를 통해 입력 받음
    approval = input("승인하시겠습니까? (y/n): ")
    feedback = input("피드백을 입력하세요: ")
    
    return {
        "approved": approval.lower() == 'y',
        "human_feedback": feedback
    }

def revise_based_on_feedback(state: ApprovalState):
    """피드백 기반 수정"""
    original = state["result"]
    feedback = state["human_feedback"]
    
    revised = llm.invoke(
        f"원본: {original}\n피드백: {feedback}\n수정된 버전을 작성하세요."
    ).content
    
    return {"result": revised}

# 워크플로우 구성
approval_workflow = StateGraph(ApprovalState)

approval_workflow.add_node("process", ai_process)
approval_workflow.add_node("review", human_approval)
approval_workflow.add_node("revise", revise_based_on_feedback)

approval_workflow.set_entry_point("process")
approval_workflow.add_edge("process", "review")

# 조건부 라우팅
approval_workflow.add_conditional_edges(
    "review",
    lambda x: "finish" if x["approved"] else "revise",
    {
        "finish": END,
        "revise": "revise"
    }
)

approval_workflow.add_edge("revise", "review")
```

### 1.2 중단점(Breakpoint) 설정
```python
from langgraph.checkpoint import Checkpoint

class DebugState(TypedDict):
    messages: list
    breakpoint: bool
    debug_info: dict

def add_breakpoint(node_name: str):
    """브레이크포인트 데코레이터"""
    def decorator(func):
        def wrapper(state):
            # 브레이크포인트 확인
            if state.get("breakpoint", False):
                print(f"\n=== 브레이크포인트: {node_name} ===")
                print(f"현재 상태: {state}")
                input("계속하려면 Enter를 누르세요...")
            
            # 원래 함수 실행
            result = func(state)
            
            # 디버그 정보 추가
            debug_info = state.get("debug_info", {})
            debug_info[node_name] = {
                "input": state,
                "output": result,
                "timestamp": datetime.now().isoformat()
            }
            result["debug_info"] = debug_info
            
            return result
        return wrapper
    return decorator

@add_breakpoint("critical_decision")
def critical_decision_node(state: DebugState):
    """중요한 결정을 내리는 노드"""
    # 중요한 로직
    return {"messages": state["messages"] + ["중요한 결정이 내려졌습니다."]}
```

---

## 2. 스트리밍과 실시간 처리

### 2.1 스트리밍 응답
```python
async def stream_tokens(prompt: str):
    """토큰 단위 스트리밍"""
    async for chunk in llm.astream(prompt):
        yield chunk.content

class StreamingState(TypedDict):
    messages: list
    stream_buffer: str
    stream_complete: bool

async def streaming_node(state: StreamingState):
    """스트리밍 처리 노드"""
    prompt = state["messages"][-1].content
    buffer = ""
    
    async for token in stream_tokens(prompt):
        buffer += token
        # 실시간으로 클라이언트에 전송
        await send_to_client(token)
    
    return {
        "stream_buffer": buffer,
        "stream_complete": True
    }
```

### 2.2 이벤트 스트림
```python
from langgraph.graph import StateGraph
from typing import AsyncIterator

async def stream_graph_events(app, initial_state):
    """그래프 실행 이벤트 스트리밍"""
    async for event in app.astream_events(initial_state, version="v1"):
        if event["event"] == "on_chain_start":
            yield {"type": "start", "node": event["name"]}
        
        elif event["event"] == "on_chain_stream":
            yield {"type": "stream", "data": event["data"]}
        
        elif event["event"] == "on_chain_end":
            yield {"type": "end", "node": event["name"]}
        
        elif event["event"] == "on_chain_error":
            yield {"type": "error", "error": str(event["error"])}

# 사용 예
async def handle_streaming_request(request):
    initial_state = {"messages": [request.message]}
    
    async for event in stream_graph_events(app, initial_state):
        if event["type"] == "stream":
            # 클라이언트에 실시간 전송
            await websocket.send_json(event)
```

---

## 3. 서브그래프와 중첩 워크플로우

### 3.1 서브그래프 패턴
```python
def create_research_subgraph():
    """연구 서브그래프 생성"""
    subgraph = StateGraph(ResearchState)
    
    subgraph.add_node("search", web_search_node)
    subgraph.add_node("analyze", analyze_results_node)
    subgraph.add_node("summarize", summarize_node)
    
    subgraph.set_entry_point("search")
    subgraph.add_edge("search", "analyze")
    subgraph.add_edge("analyze", "summarize")
    subgraph.add_edge("summarize", END)
    
    return subgraph.compile()

class MainState(TypedDict):
    query: str
    research_needed: bool
    research_result: str
    final_answer: str

def research_router(state: MainState):
    """연구가 필요한지 판단"""
    if "연구" in state["query"] or "조사" in state["query"]:
        return "research"
    return "direct_answer"

# 메인 워크플로우
main_workflow = StateGraph(MainState)

# 서브그래프를 노드로 추가
research_subgraph = create_research_subgraph()
main_workflow.add_node("research", research_subgraph)
main_workflow.add_node("direct_answer", direct_answer_node)
main_workflow.add_node("final_answer", final_answer_node)

# 라우팅 설정
main_workflow.add_conditional_edges(
    START,
    research_router,
    {
        "research": "research",
        "direct_answer": "direct_answer"
    }
)

main_workflow.add_edge("research", "final_answer")
main_workflow.add_edge("direct_answer", "final_answer")
main_workflow.add_edge("final_answer", END)
```

### 3.2 동적 서브그래프
```python
def create_dynamic_subgraph(task_type: str):
    """작업 유형에 따른 동적 서브그래프 생성"""
    subgraph = StateGraph(DynamicState)
    
    # 작업 유형별 노드 구성
    if task_type == "analysis":
        subgraph.add_node("collect_data", collect_data_node)
        subgraph.add_node("statistical_analysis", stats_node)
        subgraph.add_node("visualization", viz_node)
        
    elif task_type == "generation":
        subgraph.add_node("brainstorm", brainstorm_node)
        subgraph.add_node("draft", draft_node)
        subgraph.add_node("refine", refine_node)
    
    # 공통 설정
    nodes = list(subgraph.nodes.keys())
    if nodes:
        subgraph.set_entry_point(nodes[0])
        for i in range(len(nodes) - 1):
            subgraph.add_edge(nodes[i], nodes[i + 1])
        subgraph.add_edge(nodes[-1], END)
    
    return subgraph.compile()
```

---

## 4. 영구 저장소와 체크포인트 고급 활용

### 4.1 커스텀 체크포인터
```python
from langgraph.checkpoint.base import BaseCheckpointSaver
import json
import redis

class RedisCheckpointer(BaseCheckpointSaver):
    """Redis 기반 체크포인터"""
    
    def __init__(self, redis_client: redis.Redis):
        self.client = redis_client
    
    def put(self, config: dict, checkpoint: dict) -> None:
        """체크포인트 저장"""
        thread_id = config["configurable"]["thread_id"]
        checkpoint_id = checkpoint["id"]
        
        key = f"checkpoint:{thread_id}:{checkpoint_id}"
        value = json.dumps(checkpoint)
        
        self.client.set(key, value)
        
        # 최신 체크포인트 ID 업데이트
        self.client.set(f"latest:{thread_id}", checkpoint_id)
    
    def get(self, config: dict) -> dict:
        """체크포인트 로드"""
        thread_id = config["configurable"]["thread_id"]
        
        # 특정 체크포인트 ID가 있으면 사용
        checkpoint_id = config["configurable"].get(
            "checkpoint_id",
            self.client.get(f"latest:{thread_id}")
        )
        
        if checkpoint_id:
            key = f"checkpoint:{thread_id}:{checkpoint_id}"
            data = self.client.get(key)
            if data:
                return json.loads(data)
        
        return None
    
    def list(self, config: dict) -> list:
        """체크포인트 목록"""
        thread_id = config["configurable"]["thread_id"]
        pattern = f"checkpoint:{thread_id}:*"
        
        checkpoints = []
        for key in self.client.scan_iter(match=pattern):
            data = self.client.get(key)
            if data:
                checkpoints.append(json.loads(data))
        
        return sorted(checkpoints, key=lambda x: x["ts"], reverse=True)
```

### 4.2 체크포인트 관리
```python
class CheckpointManager:
    """체크포인트 관리 도구"""
    
    def __init__(self, checkpointer: BaseCheckpointSaver):
        self.checkpointer = checkpointer
    
    def create_snapshot(self, app, config: dict, name: str):
        """명명된 스냅샷 생성"""
        state = app.get_state(config)
        
        snapshot_config = {
            **config,
            "configurable": {
                **config["configurable"],
                "snapshot_name": name,
                "snapshot_time": datetime.now().isoformat()
            }
        }
        
        self.checkpointer.put(snapshot_config, state)
    
    def restore_snapshot(self, app, config: dict, name: str):
        """스냅샷으로 복원"""
        snapshots = self.list_snapshots(config)
        
        for snapshot in snapshots:
            if snapshot.get("snapshot_name") == name:
                return app.update_state(
                    config,
                    snapshot["values"]
                )
        
        raise ValueError(f"Snapshot '{name}' not found")
    
    def list_snapshots(self, config: dict) -> list:
        """스냅샷 목록"""
        all_checkpoints = self.checkpointer.list(config)
        
        return [
            cp for cp in all_checkpoints
            if "snapshot_name" in cp.get("config", {}).get("configurable", {})
        ]
```

---

## 5. LCEL (LangChain Expression Language) 심화

### 5.1 고급 체인 조합
```python
from langchain.schema.runnable import (
    RunnablePassthrough,
    RunnableParallel,
    RunnableLambda
)

# 복잡한 체인 구성
complex_chain = (
    RunnableParallel(
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
            "chat_history": RunnableLambda(lambda x: x.get("chat_history", []))
        }
    )
    | RunnableParallel(
        {
            "answer": answer_chain,
            "sources": RunnableLambda(lambda x: extract_sources(x["context"])),
            "confidence": confidence_chain
        }
    )
    | RunnableLambda(format_final_response)
)
```

### 5.2 동적 라우팅
```python
from langchain.schema.runnable import RunnableConfig

def create_dynamic_router():
    """동적 라우터 생성"""
    
    def route(x: dict, config: RunnableConfig) -> Runnable:
        # 설정에서 모델 선택
        model_name = config.get("configurable", {}).get("model", "gpt-4")
        
        if model_name == "gpt-4":
            return gpt4_chain
        elif model_name == "claude":
            return claude_chain
        else:
            return default_chain
    
    return RunnableLambda(route)

# 사용
dynamic_chain = (
    preprocessing_chain
    | create_dynamic_router()
    | postprocessing_chain
)

# 런타임에 모델 선택
result = dynamic_chain.invoke(
    {"query": "test"},
    config={"configurable": {"model": "claude"}}
)
```

### 5.3 캐싱과 최적화
```python
from langchain.cache import SQLiteCache
from functools import lru_cache

# LCEL 체인 캐싱
@lru_cache(maxsize=100)
def get_cached_chain(chain_type: str):
    """체인 인스턴스 캐싱"""
    if chain_type == "qa":
        return create_qa_chain()
    elif chain_type == "summary":
        return create_summary_chain()
    # ...

# 결과 캐싱
class CachedChain:
    def __init__(self, chain, cache_ttl: int = 3600):
        self.chain = chain
        self.cache = {}
        self.cache_ttl = cache_ttl
    
    def invoke(self, input_data: dict):
        cache_key = json.dumps(input_data, sort_keys=True)
        
        # 캐시 확인
        if cache_key in self.cache:
            cached_result, timestamp = self.cache[cache_key]
            if time.time() - timestamp < self.cache_ttl:
                return cached_result
        
        # 실행 및 캐싱
        result = self.chain.invoke(input_data)
        self.cache[cache_key] = (result, time.time())
        
        return result
```

---

## 6. 도구(Tools) 개발과 통합

### 6.1 커스텀 도구 개발
```python
from langchain.tools import BaseTool
from pydantic import BaseModel, Field

class DatabaseQueryInput(BaseModel):
    """데이터베이스 쿼리 입력 스키마"""
    query: str = Field(description="SQL 쿼리")
    database: str = Field(description="데이터베이스 이름")

class DatabaseQueryTool(BaseTool):
    """데이터베이스 쿼리 도구"""
    name = "database_query"
    description = "데이터베이스에 SQL 쿼리를 실행합니다"
    args_schema = DatabaseQueryInput
    
    def _run(self, query: str, database: str) -> str:
        """동기 실행"""
        try:
            conn = get_db_connection(database)
            cursor = conn.cursor()
            cursor.execute(query)
            
            results = cursor.fetchall()
            return format_query_results(results)
            
        except Exception as e:
            return f"쿼리 실행 오류: {str(e)}"
    
    async def _arun(self, query: str, database: str) -> str:
        """비동기 실행"""
        try:
            conn = await get_async_db_connection(database)
            results = await conn.fetch(query)
            return format_query_results(results)
            
        except Exception as e:
            return f"쿼리 실행 오류: {str(e)}"
```

### 6.2 도구 조합과 파이프라인
```python
class ToolPipeline:
    """도구 파이프라인"""
    
    def __init__(self, tools: list):
        self.tools = tools
    
    def create_sequential_pipeline(self):
        """순차 실행 파이프라인"""
        def pipeline(input_data: dict):
            result = input_data
            
            for tool in self.tools:
                result = tool.run(result)
                
                # 에러 체크
                if "error" in str(result).lower():
                    return {"error": result, "failed_at": tool.name}
            
            return result
        
        return pipeline
    
    def create_parallel_pipeline(self):
        """병렬 실행 파이프라인"""
        async def pipeline(input_data: dict):
            tasks = [
                tool.arun(input_data) for tool in self.tools
            ]
            
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            return {
                tool.name: result 
                for tool, result in zip(self.tools, results)
            }
        
        return pipeline
```

### 6.3 도구 검증과 안전성
```python
class SafeToolWrapper:
    """안전한 도구 래퍼"""
    
    def __init__(self, tool: BaseTool, 
                 max_retries: int = 3,
                 timeout: int = 30,
                 rate_limit: int = 10):
        self.tool = tool
        self.max_retries = max_retries
        self.timeout = timeout
        self.rate_limit = rate_limit
        self.call_history = []
    
    def validate_input(self, input_data: dict) -> bool:
        """입력 검증"""
        # 스키마 검증
        if hasattr(self.tool, 'args_schema'):
            try:
                self.tool.args_schema(**input_data)
            except Exception as e:
                raise ValueError(f"입력 검증 실패: {e}")
        
        # 보안 검증 (SQL 인젝션 등)
        if any(dangerous in str(input_data) for dangerous in 
               ["DROP", "DELETE", "TRUNCATE"]):
            raise ValueError("위험한 명령어가 포함되어 있습니다")
        
        return True
    
    def check_rate_limit(self) -> bool:
        """속도 제한 확인"""
        now = time.time()
        recent_calls = [
            call for call in self.call_history 
            if now - call < 60  # 1분 이내
        ]
        
        if len(recent_calls) >= self.rate_limit:
            raise Exception("속도 제한을 초과했습니다")
        
        self.call_history.append(now)
        return True
    
    def run_with_timeout(self, *args, **kwargs):
        """타임아웃 적용 실행"""
        import signal
        
        def timeout_handler(signum, frame):
            raise TimeoutError("도구 실행 시간 초과")
        
        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(self.timeout)
        
        try:
            result = self.tool.run(*args, **kwargs)
            signal.alarm(0)
            return result
        except TimeoutError:
            signal.alarm(0)
            raise
```

---

## 7. 보안과 접근 제어

### 7.1 사용자 권한 관리
```python
from enum import Enum
from typing import Set

class Permission(Enum):
    READ = "read"
    WRITE = "write"
    EXECUTE = "execute"
    ADMIN = "admin"

class SecurityContext:
    """보안 컨텍스트"""
    
    def __init__(self, user_id: str, roles: Set[str], permissions: Set[Permission]):
        self.user_id = user_id
        self.roles = roles
        self.permissions = permissions
    
    def has_permission(self, required_permission: Permission) -> bool:
        return required_permission in self.permissions
    
    def has_role(self, role: str) -> bool:
        return role in self.roles

def secure_node(required_permission: Permission):
    """보안 노드 데코레이터"""
    def decorator(func):
        def wrapper(state: dict):
            # 보안 컨텍스트 확인
            security_context = state.get("security_context")
            
            if not security_context:
                raise PermissionError("보안 컨텍스트가 없습니다")
            
            if not security_context.has_permission(required_permission):
                raise PermissionError(
                    f"{required_permission.value} 권한이 필요합니다"
                )
            
            # 원래 함수 실행
            return func(state)
        
        return wrapper
    return decorator

@secure_node(Permission.ADMIN)
def admin_only_node(state: dict):
    """관리자 전용 노드"""
    return {"result": "관리자 작업 완료"}
```

### 7.2 데이터 암호화
```python
from cryptography.fernet import Fernet
import base64

class EncryptedState:
    """암호화된 상태 관리"""
    
    def __init__(self, key: bytes = None):
        if key is None:
            key = Fernet.generate_key()
        self.cipher = Fernet(key)
    
    def encrypt_field(self, data: dict, field: str):
        """특정 필드 암호화"""
        if field in data:
            value = json.dumps(data[field])
            encrypted = self.cipher.encrypt(value.encode())
            data[field] = base64.b64encode(encrypted).decode()
        
        return data
    
    def decrypt_field(self, data: dict, field: str):
        """특정 필드 복호화"""
        if field in data:
            encrypted = base64.b64decode(data[field].encode())
            decrypted = self.cipher.decrypt(encrypted)
            data[field] = json.loads(decrypted.decode())
        
        return data
    
    def secure_node_wrapper(self, sensitive_fields: list):
        """보안 노드 래퍼"""
        def decorator(func):
            def wrapper(state: dict):
                # 민감한 필드 복호화
                for field in sensitive_fields:
                    state = self.decrypt_field(state, field)
                
                # 노드 실행
                result = func(state)
                
                # 결과에서 민감한 필드 암호화
                for field in sensitive_fields:
                    result = self.encrypt_field(result, field)
                
                return result
            
            return wrapper
        return decorator
```

### 7.3 감사 로깅
```python
import hashlib
from datetime import datetime

class AuditLogger:
    """감사 로거"""
    
    def __init__(self, log_store):
        self.log_store = log_store
    
    def create_audit_entry(self, event_type: str, 
                          user_id: str,
                          details: dict,
                          state_hash: str = None):
        """감사 로그 항목 생성"""
        entry = {
            "id": str(uuid.uuid4()),
            "timestamp": datetime.now().isoformat(),
            "event_type": event_type,
            "user_id": user_id,
            "details": details,
            "state_hash": state_hash,
            "ip_address": get_client_ip(),
            "user_agent": get_user_agent()
        }
        
        # 무결성을 위한 해시
        entry["hash"] = self.calculate_hash(entry)
        
        # 로그 저장
        self.log_store.save(entry)
        
        return entry
    
    def calculate_hash(self, entry: dict) -> str:
        """항목 해시 계산"""
        content = json.dumps(entry, sort_keys=True)
        return hashlib.sha256(content.encode()).hexdigest()
    
    def audit_node(self, event_type: str):
        """감사 노드 데코레이터"""
        def decorator(func):
            def wrapper(state: dict):
                # 상태 해시
                state_hash = hashlib.sha256(
                    json.dumps(state, sort_keys=True).encode()
                ).hexdigest()
                
                # 시작 로그
                self.create_audit_entry(
                    f"{event_type}_start",
                    state.get("user_id", "system"),
                    {"node": func.__name__},
                    state_hash
                )
                
                try:
                    # 노드 실행
                    result = func(state)
                    
                    # 성공 로그
                    self.create_audit_entry(
                        f"{event_type}_success",
                        state.get("user_id", "system"),
                        {"node": func.__name__},
                        hashlib.sha256(
                            json.dumps(result, sort_keys=True).encode()
                        ).hexdigest()
                    )
                    
                    return result
                    
                except Exception as e:
                    # 실패 로그
                    self.create_audit_entry(
                        f"{event_type}_failure",
                        state.get("user_id", "system"),
                        {
                            "node": func.__name__,
                            "error": str(e)
                        },
                        state_hash
                    )
                    raise
            
            return wrapper
        return decorator
```

---

## 8. 테스팅 전략

### 8.1 단위 테스트
```python
import pytest
from unittest.mock import Mock, patch

class TestGraphNodes:
    """그래프 노드 테스트"""
    
    @pytest.fixture
    def mock_llm(self):
        """Mock LLM"""
        llm = Mock()
        llm.invoke.return_value.content = "테스트 응답"
        return llm
    
    def test_process_node(self, mock_llm):
        """프로세스 노드 테스트"""
        # 입력 상태
        input_state = {
            "messages": [HumanMessage(content="테스트")],
            "context": {}
        }
        
        # 노드 실행
        with patch("module.llm", mock_llm):
            result = process_node(input_state)
        
        # 검증
        assert "messages" in result
        assert len(result["messages"]) > len(input_state["messages"])
        mock_llm.invoke.assert_called_once()
    
    def test_conditional_routing(self):
        """조건부 라우팅 테스트"""
        # 성공 케이스
        success_state = {"status": "success", "error": None}
        assert routing_function(success_state) == "continue"
        
        # 실패 케이스
        error_state = {"status": "error", "error": "테스트 오류"}
        assert routing_function(error_state) == "error_handler"
```

### 8.2 통합 테스트
```python
class TestGraphIntegration:
    """그래프 통합 테스트"""
    
    @pytest.fixture
    def test_graph(self):
        """테스트용 그래프"""
        graph = create_test_workflow()
        return graph.compile()
    
    async def test_full_workflow(self, test_graph):
        """전체 워크플로우 테스트"""
        # 초기 상태
        initial_state = {
            "messages": [HumanMessage(content="테스트 작업")],
            "user_id": "test_user"
        }
        
        # 실행
        result = await test_graph.ainvoke(initial_state)
        
        # 결과 검증
        assert result["status"] == "completed"
        assert "final_result" in result
        assert len(result["messages"]) > 1
    
    def test_error_handling(self, test_graph):
        """에러 처리 테스트"""
        # 에러를 유발하는 입력
        error_state = {
            "messages": [HumanMessage(content="ERROR_TRIGGER")],
            "force_error": True
        }
        
        # 실행 및 에러 처리 확인
        result = test_graph.invoke(error_state)
        
        assert result["status"] == "error_handled"
        assert "error_message" in result
```

### 8.3 성능 테스트
```python
import time
from concurrent.futures import ThreadPoolExecutor

class TestPerformance:
    """성능 테스트"""
    
    def test_response_time(self, test_graph):
        """응답 시간 테스트"""
        start_time = time.time()
        
        result = test_graph.invoke({"messages": [HumanMessage(content="test")]})
        
        elapsed_time = time.time() - start_time
        
        # 5초 이내 응답
        assert elapsed_time < 5.0
        assert result is not None
    
    def test_concurrent_execution(self, test_graph):
        """동시 실행 테스트"""
        def run_graph(i):
            return test_graph.invoke({
                "messages": [HumanMessage(content=f"test {i}")],
                "thread_id": f"thread_{i}"
            })
        
        # 10개 동시 실행
        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(run_graph, i) for i in range(10)]
            results = [f.result() for f in futures]
        
        # 모든 실행이 성공했는지 확인
        assert len(results) == 10
        assert all(r["status"] == "completed" for r in results)
    
    def test_memory_usage(self, test_graph):
        """메모리 사용량 테스트"""
        import psutil
        import os
        
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss
        
        # 100회 실행
        for i in range(100):
            test_graph.invoke({
                "messages": [HumanMessage(content=f"test {i}")]
            })
        
        final_memory = process.memory_info().rss
        memory_increase = (final_memory - initial_memory) / 1024 / 1024  # MB
        
        # 메모리 증가가 100MB 미만
        assert memory_increase < 100
```

### 8.4 E2E 테스트
```python
from playwright.sync_api import sync_playwright

class TestE2E:
    """End-to-End 테스트"""
    
    def test_chat_interaction(self):
        """채팅 상호작용 테스트"""
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page()
            
            # 애플리케이션 접속
            page.goto("http://localhost:8000")
            
            # 메시지 입력
            page.fill("#chat-input", "안녕하세요")
            page.click("#send-button")
            
            # 응답 대기
            page.wait_for_selector(".ai-response", timeout=10000)
            
            # 응답 확인
            response = page.text_content(".ai-response")
            assert response is not None
            assert len(response) > 0
            
            browser.close()
    
    def test_workflow_completion(self):
        """워크플로우 완료 테스트"""
        # API 엔드포인트 테스트
        response = requests.post(
            "http://localhost:8000/workflow/start",
            json={
                "task": "복잡한 분석 작업",
                "config": {"timeout": 30}
            }
        )
        
        assert response.status_code == 200
        workflow_id = response.json()["workflow_id"]
        
        # 완료 대기
        max_attempts = 30
        for _ in range(max_attempts):
            status_response = requests.get(
                f"http://localhost:8000/workflow/{workflow_id}/status"
            )
            
            if status_response.json()["status"] == "completed":
                break
            
            time.sleep(1)
        
        # 결과 확인
        result_response = requests.get(
            f"http://localhost:8000/workflow/{workflow_id}/result"
        )
        
        assert result_response.status_code == 200
        assert "result" in result_response.json()
```

---

## 추가 리소스와 참고자료

### 공식 문서
- [LangChain Documentation](https://python.langchain.com/)
- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)

### 커뮤니티 리소스
- [LangChain Discord](https://discord.gg/langchain)
- [GitHub Discussions](https://github.com/langchain-ai/langchain/discussions)

### 학습 자료
- [LangChain University](https://github.com/langchain-ai/langchain/tree/master/docs/docs/tutorials)
- [Example Notebooks](https://github.com/langchain-ai/langchain/tree/master/docs/docs/integrations)

### 모범 사례
1. **상태 설계**: 최소한의 필요한 정보만 상태에 포함
2. **에러 처리**: 모든 노드에 try-except 구현
3. **테스트**: 단위 테스트와 통합 테스트 모두 작성
4. **문서화**: 복잡한 워크플로우는 다이어그램과 함께 문서화
5. **모니터링**: 프로덕션 환경에서는 항상 모니터링 구현
6. **버전 관리**: 상태 스키마 변경 시 마이그레이션 전략 수립