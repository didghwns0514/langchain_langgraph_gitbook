# 테스팅 전략

## 개요

LangChain과 LangGraph 애플리케이션의 테스팅은 일반적인 소프트웨어 테스팅과는 다른 고유한 과제를 가지고 있습니다. 비결정적인 LLM 출력, 외부 API 의존성, 복잡한 상태 관리 등을 고려해야 합니다.

## 테스트 유형과 전략

### 테스트 피라미드

```python
"""
LangChain/LangGraph 테스트 피라미드:

    E2E Tests (5%)
   Integration (20%)
  Component (30%)
 Unit Tests (45%)
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
import pytest
from unittest.mock import Mock, patch

class TestStrategy(ABC):
    """테스트 전략 베이스 클래스"""
    
    @abstractmethod
    def setup(self):
        """테스트 설정"""
        pass
    
    @abstractmethod
    def teardown(self):
        """테스트 정리"""
        pass
    
    @abstractmethod
    def execute(self, test_case: Dict[str, Any]) -> bool:
        """테스트 실행"""
        pass
```

## 단위 테스트

### LLM 모킹

```python
from langchain.schema import AIMessage, HumanMessage
from typing import List, Union
import json

class MockLLM:
    """LLM 모킹 클래스"""
    
    def __init__(self, responses: Optional[Dict[str, str]] = None):
        self.responses = responses or {}
        self.call_history = []
    
    async def ainvoke(self, prompt: Union[str, List]) -> AIMessage:
        """비동기 호출 모킹"""
        self.call_history.append(prompt)
        
        # 프롬프트 기반 응답 결정
        if isinstance(prompt, str):
            prompt_key = prompt
        else:
            prompt_key = str(prompt)
        
        # 매칭된 응답 반환
        for key, response in self.responses.items():
            if key in prompt_key:
                return AIMessage(content=response)
        
        # 기본 응답
        return AIMessage(content="Mocked response")
    
    def assert_called_with(self, expected_prompt: str):
        """호출 검증"""
        assert any(
            expected_prompt in str(call) 
            for call in self.call_history
        ), f"Expected prompt '{expected_prompt}' not found in call history"

# 사용 예제
@pytest.fixture
def mock_llm():
    """Mock LLM fixture"""
    return MockLLM({
        "summarize": "This is a summary",
        "translate": "Ceci est une traduction",
        "analyze": "Analysis result"
    })

async def test_summarization_chain(mock_llm):
    """요약 체인 테스트"""
    from langchain.chains import LLMChain
    from langchain.prompts import PromptTemplate
    
    prompt = PromptTemplate(
        input_variables=["text"],
        template="Please summarize: {text}"
    )
    
    chain = LLMChain(llm=mock_llm, prompt=prompt)
    
    result = await chain.ainvoke({"text": "Long text here"})
    
    assert result["text"] == "This is a summary"
    mock_llm.assert_called_with("summarize")
```

### 프롬프트 테스팅

```python
class PromptTester:
    """프롬프트 테스터"""
    
    def __init__(self):
        self.test_cases = []
    
    def add_test_case(
        self,
        inputs: Dict[str, Any],
        expected_contains: List[str],
        expected_not_contains: Optional[List[str]] = None
    ):
        """테스트 케이스 추가"""
        self.test_cases.append({
            "inputs": inputs,
            "expected_contains": expected_contains,
            "expected_not_contains": expected_not_contains or []
        })
    
    def test_prompt_template(self, template: PromptTemplate) -> List[Dict]:
        """프롬프트 템플릿 테스트"""
        results = []
        
        for test_case in self.test_cases:
            # 프롬프트 생성
            prompt = template.format(**test_case["inputs"])
            
            # 검증
            passed = True
            errors = []
            
            # 포함되어야 할 내용 확인
            for expected in test_case["expected_contains"]:
                if expected not in prompt:
                    passed = False
                    errors.append(f"Missing expected content: {expected}")
            
            # 포함되면 안 되는 내용 확인
            for not_expected in test_case["expected_not_contains"]:
                if not_expected in prompt:
                    passed = False
                    errors.append(f"Contains unexpected content: {not_expected}")
            
            results.append({
                "test_case": test_case,
                "prompt": prompt,
                "passed": passed,
                "errors": errors
            })
        
        return results

# 사용 예제
def test_prompt_template():
    """프롬프트 템플릿 테스트"""
    template = PromptTemplate(
        input_variables=["language", "topic"],
        template="""
        You are a helpful assistant that explains {topic} in {language}.
        
        Rules:
        - Be concise
        - Use simple language
        - Provide examples
        """
    )
    
    tester = PromptTester()
    tester.add_test_case(
        inputs={"language": "Korean", "topic": "AI"},
        expected_contains=["Korean", "AI", "Rules"],
        expected_not_contains=["error", "undefined"]
    )
    
    results = tester.test_prompt_template(template)
    
    for result in results:
        assert result["passed"], f"Test failed: {result['errors']}"
```

### 도구 테스팅

```python
from langchain.tools import Tool
import pytest

class ToolTester:
    """도구 테스터"""
    
    @staticmethod
    def create_mock_tool(
        name: str,
        return_value: Any,
        side_effect: Optional[Exception] = None
    ) -> Tool:
        """모의 도구 생성"""
        def mock_func(query: str) -> Any:
            if side_effect:
                raise side_effect
            return return_value
        
        return Tool(
            name=name,
            func=mock_func,
            description=f"Mock tool: {name}"
        )
    
    @staticmethod
    def test_tool_error_handling(tool: Tool, error_input: str):
        """도구 에러 처리 테스트"""
        try:
            result = tool.run(error_input)
            # 에러가 발생해야 하는데 발생하지 않음
            pytest.fail(f"Expected error for input: {error_input}")
        except Exception as e:
            # 에러가 적절히 처리되는지 확인
            assert str(e) != "", "Error message should not be empty"
            return e

# 사용 예제
def test_search_tool():
    """검색 도구 테스트"""
    # 성공 케이스
    mock_search = ToolTester.create_mock_tool(
        "search",
        return_value=["Result 1", "Result 2"]
    )
    
    results = mock_search.run("test query")
    assert len(results) == 2
    
    # 에러 케이스
    mock_search_error = ToolTester.create_mock_tool(
        "search",
        return_value=None,
        side_effect=ConnectionError("Network error")
    )
    
    error = ToolTester.test_tool_error_handling(
        mock_search_error,
        "test query"
    )
    assert isinstance(error, ConnectionError)
```

## 통합 테스트

### LangGraph 워크플로우 테스팅

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict
import asyncio

class TestableWorkflow:
    """테스트 가능한 워크플로우"""
    
    def __init__(self, workflow: StateGraph):
        self.workflow = workflow
        self.execution_trace = []
        self.node_mocks = {}
    
    def mock_node(self, node_name: str, mock_func: Callable):
        """노드 모킹"""
        self.node_mocks[node_name] = mock_func
        
        # 원본 노드 함수 래핑
        original_node = self.workflow.nodes[node_name]
        
        async def wrapped_node(state):
            # 실행 추적
            self.execution_trace.append({
                "node": node_name,
                "state_before": state.copy(),
                "timestamp": asyncio.get_event_loop().time()
            })
            
            # 모킹된 함수 사용
            if node_name in self.node_mocks:
                result = await self.node_mocks[node_name](state)
            else:
                result = await original_node(state)
            
            # 실행 후 상태 기록
            self.execution_trace.append({
                "node": node_name,
                "state_after": result,
                "timestamp": asyncio.get_event_loop().time()
            })
            
            return result
        
        self.workflow.nodes[node_name] = wrapped_node
    
    async def test_path(
        self,
        initial_state: Dict,
        expected_path: List[str],
        timeout: float = 5.0
    ) -> bool:
        """특정 경로 테스트"""
        compiled = self.workflow.compile()
        
        # 타임아웃과 함께 실행
        try:
            result = await asyncio.wait_for(
                compiled.ainvoke(initial_state),
                timeout=timeout
            )
        except asyncio.TimeoutError:
            pytest.fail(f"Workflow timed out after {timeout} seconds")
        
        # 실행 경로 추출
        actual_path = [
            trace["node"] 
            for trace in self.execution_trace 
            if "state_before" in trace
        ]
        
        # 경로 검증
        assert actual_path == expected_path, \
            f"Expected path {expected_path}, got {actual_path}"
        
        return True
    
    def get_execution_metrics(self) -> Dict[str, Any]:
        """실행 메트릭 반환"""
        if not self.execution_trace:
            return {}
        
        node_times = {}
        for i in range(0, len(self.execution_trace) - 1, 2):
            before = self.execution_trace[i]
            after = self.execution_trace[i + 1]
            
            node_name = before["node"]
            duration = after["timestamp"] - before["timestamp"]
            
            if node_name not in node_times:
                node_times[node_name] = []
            node_times[node_name].append(duration)
        
        return {
            "total_nodes_executed": len(node_times),
            "node_execution_times": {
                node: {
                    "count": len(times),
                    "total": sum(times),
                    "average": sum(times) / len(times)
                }
                for node, times in node_times.items()
            }
        }

# 사용 예제
async def test_workflow_integration():
    """워크플로우 통합 테스트"""
    # 워크플로우 정의
    workflow = StateGraph(Dict[str, Any])
    
    workflow.add_node("start", lambda s: {"status": "processing"})
    workflow.add_node("process", lambda s: {"result": "done"})
    workflow.add_node("end", lambda s: s)
    
    workflow.set_entry_point("start")
    workflow.add_edge("start", "process")
    workflow.add_edge("process", "end")
    workflow.add_edge("end", END)
    
    # 테스트 설정
    testable = TestableWorkflow(workflow)
    
    # 노드 모킹
    testable.mock_node(
        "process",
        lambda s: {"result": "mocked_result"}
    )
    
    # 경로 테스트
    await testable.test_path(
        initial_state={"input": "test"},
        expected_path=["start", "process", "end"]
    )
    
    # 메트릭 확인
    metrics = testable.get_execution_metrics()
    assert metrics["total_nodes_executed"] == 3
```

### 상태 검증

```python
class StateValidator:
    """상태 검증기"""
    
    def __init__(self):
        self.validators = []
    
    def add_validator(
        self,
        name: str,
        validator_func: Callable[[Dict], bool],
        error_message: str
    ):
        """검증기 추가"""
        self.validators.append({
            "name": name,
            "func": validator_func,
            "error_message": error_message
        })
    
    def validate(self, state: Dict) -> List[str]:
        """상태 검증"""
        errors = []
        
        for validator in self.validators:
            try:
                if not validator["func"](state):
                    errors.append(
                        f"{validator['name']}: {validator['error_message']}"
                    )
            except Exception as e:
                errors.append(
                    f"{validator['name']}: Validation error - {str(e)}"
                )
        
        return errors
    
    def assert_valid(self, state: Dict):
        """상태가 유효함을 단언"""
        errors = self.validate(state)
        if errors:
            pytest.fail(f"State validation failed:\n" + "\n".join(errors))

# 사용 예제
def test_state_transitions():
    """상태 전이 테스트"""
    validator = StateValidator()
    
    # 검증 규칙 추가
    validator.add_validator(
        "has_required_fields",
        lambda s: all(field in s for field in ["input", "output"]),
        "Missing required fields"
    )
    
    validator.add_validator(
        "output_not_empty",
        lambda s: s.get("output", "") != "",
        "Output cannot be empty"
    )
    
    validator.add_validator(
        "valid_status",
        lambda s: s.get("status") in ["pending", "processing", "completed"],
        "Invalid status value"
    )
    
    # 상태 테스트
    test_state = {
        "input": "test",
        "output": "result",
        "status": "completed"
    }
    
    validator.assert_valid(test_state)
```

## 엔드투엔드 테스트

### 시나리오 기반 테스팅

```python
class E2ETestScenario:
    """E2E 테스트 시나리오"""
    
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
        self.steps = []
        self.assertions = []
        self.cleanup_funcs = []
    
    def add_step(
        self,
        action: Callable,
        expected_result: Any = None,
        timeout: float = 30.0
    ):
        """테스트 단계 추가"""
        self.steps.append({
            "action": action,
            "expected_result": expected_result,
            "timeout": timeout
        })
        return self
    
    def add_assertion(self, assertion_func: Callable):
        """검증 추가"""
        self.assertions.append(assertion_func)
        return self
    
    def add_cleanup(self, cleanup_func: Callable):
        """정리 함수 추가"""
        self.cleanup_funcs.append(cleanup_func)
        return self
    
    async def execute(self) -> Dict[str, Any]:
        """시나리오 실행"""
        results = {
            "scenario": self.name,
            "steps_completed": 0,
            "steps_failed": 0,
            "assertions_passed": 0,
            "assertions_failed": 0,
            "errors": []
        }
        
        try:
            # 단계별 실행
            for i, step in enumerate(self.steps):
                try:
                    result = await asyncio.wait_for(
                        step["action"](),
                        timeout=step["timeout"]
                    )
                    
                    # 예상 결과 확인
                    if step["expected_result"] is not None:
                        assert result == step["expected_result"], \
                            f"Step {i} result mismatch"
                    
                    results["steps_completed"] += 1
                    
                except Exception as e:
                    results["steps_failed"] += 1
                    results["errors"].append(f"Step {i}: {str(e)}")
                    raise
            
            # 검증 실행
            for assertion in self.assertions:
                try:
                    assertion()
                    results["assertions_passed"] += 1
                except Exception as e:
                    results["assertions_failed"] += 1
                    results["errors"].append(f"Assertion: {str(e)}")
        
        finally:
            # 정리
            for cleanup in self.cleanup_funcs:
                try:
                    await cleanup()
                except Exception as e:
                    results["errors"].append(f"Cleanup: {str(e)}")
        
        return results

# 사용 예제
async def test_e2e_chat_scenario():
    """채팅 시나리오 E2E 테스트"""
    # 테스트 데이터
    test_conversation_id = "test_conv_123"
    
    scenario = E2ETestScenario(
        "Multi-turn Chat",
        "Test multi-turn conversation with context"
    )
    
    # 단계 1: 대화 시작
    scenario.add_step(
        action=lambda: start_conversation(test_conversation_id),
        expected_result={"status": "started"}
    )
    
    # 단계 2: 첫 번째 메시지
    scenario.add_step(
        action=lambda: send_message(
            test_conversation_id,
            "What is the capital of France?"
        ),
        expected_result={"response": "Paris"}
    )
    
    # 단계 3: 컨텍스트 유지 확인
    scenario.add_step(
        action=lambda: send_message(
            test_conversation_id,
            "What is its population?"
        )
    )
    
    # 검증
    scenario.add_assertion(
        lambda: verify_context_maintained(test_conversation_id)
    )
    
    # 정리
    scenario.add_cleanup(
        lambda: delete_conversation(test_conversation_id)
    )
    
    # 실행
    results = await scenario.execute()
    assert results["steps_failed"] == 0
    assert results["assertions_failed"] == 0
```

## 성능 테스트

### 부하 테스팅

```python
import asyncio
import time
from typing import List, Callable
import statistics

class LoadTester:
    """부하 테스터"""
    
    def __init__(self):
        self.results = []
    
    async def run_load_test(
        self,
        test_func: Callable,
        concurrent_users: int,
        duration_seconds: float,
        ramp_up_seconds: float = 0
    ) -> Dict[str, Any]:
        """부하 테스트 실행"""
        start_time = time.time()
        end_time = start_time + duration_seconds
        
        # 사용자 시뮬레이션
        async def simulate_user(user_id: int):
            # 램프업 대기
            if ramp_up_seconds > 0:
                delay = (user_id / concurrent_users) * ramp_up_seconds
                await asyncio.sleep(delay)
            
            while time.time() < end_time:
                request_start = time.time()
                
                try:
                    await test_func()
                    success = True
                    error = None
                except Exception as e:
                    success = False
                    error = str(e)
                
                request_end = time.time()
                
                self.results.append({
                    "user_id": user_id,
                    "start_time": request_start,
                    "end_time": request_end,
                    "duration": request_end - request_start,
                    "success": success,
                    "error": error
                })
        
        # 동시 사용자 실행
        tasks = [
            simulate_user(i) 
            for i in range(concurrent_users)
        ]
        await asyncio.gather(*tasks)
        
        # 결과 분석
        return self._analyze_results()
    
    def _analyze_results(self) -> Dict[str, Any]:
        """결과 분석"""
        if not self.results:
            return {}
        
        successful_requests = [r for r in self.results if r["success"]]
        failed_requests = [r for r in self.results if not r["success"]]
        
        durations = [r["duration"] for r in successful_requests]
        
        return {
            "total_requests": len(self.results),
            "successful_requests": len(successful_requests),
            "failed_requests": len(failed_requests),
            "success_rate": len(successful_requests) / len(self.results),
            "avg_response_time": statistics.mean(durations) if durations else 0,
            "min_response_time": min(durations) if durations else 0,
            "max_response_time": max(durations) if durations else 0,
            "p50_response_time": statistics.median(durations) if durations else 0,
            "p95_response_time": self._percentile(durations, 0.95) if durations else 0,
            "p99_response_time": self._percentile(durations, 0.99) if durations else 0,
            "requests_per_second": len(self.results) / (
                max(r["end_time"] for r in self.results) - 
                min(r["start_time"] for r in self.results)
            )
        }
    
    def _percentile(self, data: List[float], percentile: float) -> float:
        """백분위수 계산"""
        sorted_data = sorted(data)
        index = int(len(sorted_data) * percentile)
        return sorted_data[index] if index < len(sorted_data) else sorted_data[-1]

# 사용 예제
async def test_api_performance():
    """API 성능 테스트"""
    tester = LoadTester()
    
    # 테스트 함수
    async def api_call():
        # 실제 API 호출 시뮬레이션
        await asyncio.sleep(0.1)  # 100ms 응답 시간
        if random.random() < 0.05:  # 5% 실패율
            raise Exception("Random failure")
    
    # 부하 테스트 실행
    results = await tester.run_load_test(
        test_func=api_call,
        concurrent_users=50,
        duration_seconds=30,
        ramp_up_seconds=5
    )
    
    # 성능 기준 검증
    assert results["success_rate"] > 0.95, "Success rate too low"
    assert results["p95_response_time"] < 0.2, "P95 response time too high"
    assert results["requests_per_second"] > 100, "Throughput too low"
```

## 테스트 데이터 관리

### 테스트 데이터 생성

```python
from faker import Faker
import random

class TestDataGenerator:
    """테스트 데이터 생성기"""
    
    def __init__(self, seed: Optional[int] = None):
        self.fake = Faker()
        if seed:
            Faker.seed(seed)
            random.seed(seed)
    
    def generate_chat_messages(
        self,
        count: int,
        languages: List[str] = ["en"]
    ) -> List[Dict[str, str]]:
        """채팅 메시지 생성"""
        messages = []
        
        for _ in range(count):
            language = random.choice(languages)
            self.fake = Faker(language)
            
            message_type = random.choice(["question", "statement", "command"])
            
            if message_type == "question":
                content = self.fake.sentence(nb_words=10) + "?"
            elif message_type == "statement":
                content = self.fake.paragraph(nb_sentences=3)
            else:
                content = f"Please {self.fake.word()} the {self.fake.word()}"
            
            messages.append({
                "role": random.choice(["user", "assistant"]),
                "content": content,
                "language": language,
                "timestamp": self.fake.date_time_this_year().isoformat()
            })
        
        return messages
    
    def generate_documents(
        self,
        count: int,
        min_length: int = 100,
        max_length: int = 1000
    ) -> List[Dict[str, Any]]:
        """문서 생성"""
        documents = []
        
        for i in range(count):
            length = random.randint(min_length, max_length)
            
            document = {
                "id": f"doc_{i}",
                "title": self.fake.sentence(nb_words=6),
                "content": self.fake.text(max_nb_chars=length),
                "author": self.fake.name(),
                "category": random.choice(["tech", "science", "business", "health"]),
                "tags": [self.fake.word() for _ in range(random.randint(1, 5))],
                "created_at": self.fake.date_time_this_year().isoformat()
            }
            
            documents.append(document)
        
        return documents
```

### 테스트 픽스처

```python
@pytest.fixture
def test_llm():
    """테스트용 LLM 픽스처"""
    return MockLLM({
        "greeting": "Hello! How can I help you?",
        "farewell": "Goodbye! Have a great day!"
    })

@pytest.fixture
def test_workflow():
    """테스트용 워크플로우 픽스처"""
    workflow = StateGraph(Dict[str, Any])
    
    # 간단한 워크플로우 설정
    workflow.add_node("input", lambda s: {"processed": True})
    workflow.add_node("output", lambda s: s)
    
    workflow.set_entry_point("input")
    workflow.add_edge("input", "output")
    workflow.add_edge("output", END)
    
    return workflow.compile()

@pytest.fixture
async def test_database():
    """테스트용 데이터베이스 픽스처"""
    # 인메모리 데이터베이스 설정
    db = InMemoryDatabase()
    
    # 테스트 데이터 시딩
    generator = TestDataGenerator(seed=42)
    documents = generator.generate_documents(100)
    
    for doc in documents:
        await db.insert("documents", doc)
    
    yield db
    
    # 정리
    await db.clear()
```

## 모니터링과 리포팅

### 테스트 리포터

```python
class TestReporter:
    """테스트 리포터"""
    
    def __init__(self):
        self.results = []
        self.start_time = None
        self.end_time = None
    
    def start_session(self):
        """테스트 세션 시작"""
        self.start_time = time.time()
    
    def end_session(self):
        """테스트 세션 종료"""
        self.end_time = time.time()
    
    def add_result(self, test_result: Dict[str, Any]):
        """테스트 결과 추가"""
        self.results.append(test_result)
    
    def generate_report(self) -> Dict[str, Any]:
        """리포트 생성"""
        if not self.results:
            return {"error": "No test results"}
        
        passed = [r for r in self.results if r["passed"]]
        failed = [r for r in self.results if not r["passed"]]
        
        return {
            "summary": {
                "total_tests": len(self.results),
                "passed": len(passed),
                "failed": len(failed),
                "pass_rate": len(passed) / len(self.results),
                "duration": self.end_time - self.start_time if self.end_time else 0
            },
            "failed_tests": [
                {
                    "name": r["name"],
                    "error": r["error"],
                    "duration": r["duration"]
                }
                for r in failed
            ],
            "slow_tests": sorted(
                self.results,
                key=lambda x: x["duration"],
                reverse=True
            )[:10],
            "coverage": self._calculate_coverage()
        }
    
    def _calculate_coverage(self) -> Dict[str, float]:
        """커버리지 계산"""
        # 실제로는 coverage.py 등을 사용
        return {
            "line_coverage": 0.85,
            "branch_coverage": 0.75,
            "function_coverage": 0.90
        }
    
    def export_html(self, filepath: str):
        """HTML 리포트 내보내기"""
        report = self.generate_report()
        
        html_content = f"""
        <html>
        <head>
            <title>Test Report</title>
            <style>
                .passed {{ color: green; }}
                .failed {{ color: red; }}
            </style>
        </head>
        <body>
            <h1>Test Report</h1>
            <h2>Summary</h2>
            <p>Total: {report['summary']['total_tests']}</p>
            <p class="passed">Passed: {report['summary']['passed']}</p>
            <p class="failed">Failed: {report['summary']['failed']}</p>
            <p>Pass Rate: {report['summary']['pass_rate']:.2%}</p>
            
            <h2>Failed Tests</h2>
            <ul>
            {"".join(f"<li>{t['name']}: {t['error']}</li>" for t in report['failed_tests'])}
            </ul>
        </body>
        </html>
        """
        
        with open(filepath, 'w') as f:
            f.write(html_content)
```

## 모범 사례

### 1. 테스트 구조화

```python
# tests/
# ├── unit/
# │   ├── test_prompts.py
# │   ├── test_chains.py
# │   └── test_tools.py
# ├── integration/
# │   ├── test_workflows.py
# │   └── test_api.py
# ├── e2e/
# │   └── test_scenarios.py
# └── fixtures/
#     ├── llm_fixtures.py
#     └── data_fixtures.py
```

### 2. 테스트 네이밍 규칙

```python
def test_should_return_summary_when_given_valid_text():
    """명확한 테스트 이름"""
    pass

def test_should_raise_error_when_token_limit_exceeded():
    """예외 케이스 명시"""
    pass

def test_workflow_should_follow_happy_path():
    """정상 경로 테스트"""
    pass
```

### 3. 테스트 격리

```python
@pytest.fixture(autouse=True)
def reset_environment():
    """각 테스트 전 환경 리셋"""
    # 설정
    os.environ["TEST_MODE"] = "true"
    
    yield
    
    # 정리
    os.environ.pop("TEST_MODE", None)
```

## 요약

- 단위 테스트로 개별 컴포넌트 검증
- 통합 테스트로 워크플로우 동작 확인
- E2E 테스트로 실제 사용 시나리오 검증
- 성능 테스트로 부하와 응답 시간 측정
- 체계적인 테스트 데이터 관리와 리포팅

---

[← 메인으로](../README.md)