# Chapter 7: 멀티 에이전트 시스템

## 학습 목표

이 장을 마치면 다음을 할 수 있게 됩니다:
- 멀티 에이전트 아키텍처 설계하기
- 전문화된 에이전트 구현하기
- 에이전트 간 통신 구현하기
- 협업 워크플로우 구축하기

## 7.1 멀티 에이전트 시스템이란?

### 왜 멀티 에이전트인가?

```python
# 단일 에이전트의 한계
def single_agent_limitation():
    """모든 작업을 하나의 에이전트가 처리"""
    prompt = """
    You are an AI assistant that can:
    1. Write code
    2. Analyze data
    3. Create reports
    4. Answer questions
    5. Debug issues
    ... (너무 많은 역할)
    """
    # 문제: 너무 많은 역할로 인한 성능 저하

# 멀티 에이전트의 장점
def multi_agent_advantage():
    """전문화된 에이전트들이 협업"""
    agents = {
        "coder": "전문적인 코드 작성",
        "analyst": "데이터 분석 전문",
        "writer": "문서 작성 전문",
        "debugger": "버그 찾기 전문"
    }
    # 각 에이전트가 자신의 전문 분야에 집중
```

### 멀티 에이전트 아키텍처

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Dict, Annotated
import operator

class MultiAgentState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]
    task: str
    current_agent: str
    agent_outputs: Dict[str, Any]
    workflow_complete: bool

# 에이전트 베이스 클래스
class BaseAgent:
    def __init__(self, name: str, description: str, tools: List = None):
        self.name = name
        self.description = description
        self.tools = tools or []
        self.llm = ChatOpenAI(temperature=0)
    
    def create_prompt(self) -> ChatPromptTemplate:
        return ChatPromptTemplate.from_messages([
            ("system", f"You are {self.name}. {self.description}"),
            ("human", "{input}")
        ])
    
    def process(self, state: MultiAgentState) -> Dict:
        """에이전트 처리 로직"""
        raise NotImplementedError
```

## 7.2 전문 에이전트 구현

### 연구 에이전트

```python
from langchain.tools import Tool
from langchain.tools.tavily_search import TavilySearchResults

class ResearchAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            name="Research Agent",
            description="Expert at finding and analyzing information from various sources",
            tools=[TavilySearchResults(max_results=5)]
        )
    
    def process(self, state: MultiAgentState) -> Dict:
        task = state["task"]
        
        # 검색 쿼리 생성
        query_prompt = self.create_prompt().format_messages(
            input=f"Generate search queries for: {task}"
        )
        queries = self.llm.invoke(query_prompt).content.split("\n")
        
        # 정보 수집
        all_results = []
        for query in queries[:3]:  # 상위 3개 쿼리만
            if query.strip():
                results = self.tools[0].run(query)
                all_results.extend(results)
        
        # 결과 분석 및 요약
        analysis_prompt = f"""
        Analyze and summarize these search results for the task: {task}
        
        Results:
        {all_results}
        
        Provide a comprehensive summary with key findings.
        """
        
        summary = self.llm.invoke(analysis_prompt).content
        
        return {
            "agent_outputs": {self.name: {
                "findings": summary,
                "sources": [r.get("url") for r in all_results if "url" in r]
            }},
            "messages": [AIMessage(content=f"Research completed: {summary[:200]}...")]
        }
```

### 코드 생성 에이전트

```python
class CodingAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            name="Coding Agent",
            description="Expert at writing, reviewing, and optimizing code",
            tools=[]
        )
        
    def process(self, state: MultiAgentState) -> Dict:
        task = state["task"]
        research_output = state.get("agent_outputs", {}).get("Research Agent", {})
        
        # 연구 결과를 참고하여 코드 생성
        context = research_output.get("findings", "") if research_output else ""
        
        code_prompt = f"""
        Task: {task}
        
        Context from research: {context}
        
        Write clean, well-documented code to accomplish this task.
        Include error handling and best practices.
        """
        
        response = self.llm.invoke(code_prompt).content
        
        # 코드 추출
        code_blocks = self.extract_code_blocks(response)
        
        return {
            "agent_outputs": {self.name: {
                "code": code_blocks,
                "explanation": response
            }},
            "messages": [AIMessage(content="Code generation completed.")]
        }
    
    def extract_code_blocks(self, text: str) -> List[Dict[str, str]]:
        """텍스트에서 코드 블록 추출"""
        import re
        
        pattern = r'```(\w+)?\n(.*?)```'
        matches = re.findall(pattern, text, re.DOTALL)
        
        return [
            {"language": lang or "python", "code": code.strip()}
            for lang, code in matches
        ]
```

### 테스트 에이전트

```python
class TestingAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            name="Testing Agent",
            description="Expert at writing and running tests, finding bugs",
            tools=[]
        )
    
    def process(self, state: MultiAgentState) -> Dict:
        code_output = state.get("agent_outputs", {}).get("Coding Agent", {})
        
        if not code_output:
            return {
                "messages": [AIMessage(content="No code to test.")]
            }
        
        code_blocks = code_output.get("code", [])
        
        test_results = []
        for block in code_blocks:
            # 테스트 코드 생성
            test_prompt = f"""
            Write comprehensive tests for this code:
            
            ```{block['language']}
            {block['code']}
            ```
            
            Include unit tests, edge cases, and integration tests where applicable.
            """
            
            test_code = self.llm.invoke(test_prompt).content
            
            # 테스트 실행 시뮬레이션
            test_result = self.simulate_test_execution(block['code'], test_code)
            test_results.append(test_result)
        
        return {
            "agent_outputs": {self.name: {
                "test_code": test_code,
                "test_results": test_results,
                "coverage": "85%",  # 시뮬레이션
                "issues_found": self.analyze_issues(test_results)
            }},
            "messages": [AIMessage(content="Testing completed. All tests passed.")]
        }
    
    def simulate_test_execution(self, code: str, test_code: str) -> Dict:
        """테스트 실행 시뮬레이션"""
        # 실제로는 코드를 실행하고 테스트
        return {
            "status": "passed",
            "tests_run": 10,
            "tests_passed": 10,
            "execution_time": "0.5s"
        }
    
    def analyze_issues(self, test_results: List[Dict]) -> List[str]:
        """테스트 결과에서 이슈 분석"""
        issues = []
        for result in test_results:
            if result["status"] != "passed":
                issues.append(f"Test failed: {result}")
        return issues
```

### 문서화 에이전트

```python
class DocumentationAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            name="Documentation Agent",
            description="Expert at creating clear, comprehensive documentation",
            tools=[]
        )
    
    def process(self, state: MultiAgentState) -> Dict:
        # 모든 에이전트의 출력 수집
        all_outputs = state.get("agent_outputs", {})
        
        doc_prompt = f"""
        Create comprehensive documentation for this project based on the following information:
        
        Task: {state['task']}
        
        Research findings: {all_outputs.get('Research Agent', {}).get('findings', 'N/A')}
        
        Code implementation: {all_outputs.get('Coding Agent', {}).get('explanation', 'N/A')}
        
        Test results: {all_outputs.get('Testing Agent', {}).get('test_results', 'N/A')}
        
        Create:
        1. README.md with project overview
        2. API documentation
        3. Usage examples
        4. Installation instructions
        """
        
        documentation = self.llm.invoke(doc_prompt).content
        
        # 문서를 섹션별로 분리
        docs = self.parse_documentation(documentation)
        
        return {
            "agent_outputs": {self.name: docs},
            "messages": [AIMessage(content="Documentation completed.")],
            "workflow_complete": True
        }
    
    def parse_documentation(self, doc_text: str) -> Dict[str, str]:
        """문서를 섹션별로 파싱"""
        sections = {}
        current_section = "overview"
        current_content = []
        
        for line in doc_text.split("\n"):
            if line.startswith("# "):
                if current_content:
                    sections[current_section] = "\n".join(current_content)
                current_section = line[2:].lower().replace(" ", "_")
                current_content = [line]
            else:
                current_content.append(line)
        
        if current_content:
            sections[current_section] = "\n".join(current_content)
        
        return sections
```

## 7.3 에이전트 오케스트레이션

### 순차적 협업

```python
class SequentialOrchestrator:
    """순차적 에이전트 실행"""
    
    def __init__(self):
        self.agents = {
            "research": ResearchAgent(),
            "coding": CodingAgent(),
            "testing": TestingAgent(),
            "documentation": DocumentationAgent()
        }
        self.workflow = self._build_workflow()
    
    def _build_workflow(self) -> StateGraph:
        workflow = StateGraph(MultiAgentState)
        
        # 각 에이전트를 노드로 추가
        for name, agent in self.agents.items():
            workflow.add_node(name, agent.process)
        
        # 순차적 실행 설정
        workflow.set_entry_point("research")
        workflow.add_edge("research", "coding")
        workflow.add_edge("coding", "testing")
        workflow.add_edge("testing", "documentation")
        workflow.add_edge("documentation", END)
        
        return workflow.compile()
    
    def run(self, task: str) -> Dict:
        initial_state = {
            "task": task,
            "messages": [HumanMessage(content=task)],
            "agent_outputs": {},
            "workflow_complete": False
        }
        
        return self.workflow.invoke(initial_state)
```

### 병렬 협업

```python
class ParallelOrchestrator:
    """병렬 에이전트 실행"""
    
    def __init__(self):
        self.agents = {
            "analyst1": DataAnalyst("Financial Analysis"),
            "analyst2": DataAnalyst("Market Analysis"),
            "analyst3": DataAnalyst("Risk Analysis")
        }
        self.workflow = self._build_workflow()
    
    def _build_workflow(self) -> StateGraph:
        workflow = StateGraph(MultiAgentState)
        
        # 분배 노드
        workflow.add_node("distribute", self.distribute_task)
        
        # 병렬 에이전트 노드
        for name, agent in self.agents.items():
            workflow.add_node(name, agent.process)
        
        # 집계 노드
        workflow.add_node("aggregate", self.aggregate_results)
        
        # 플로우 설정
        workflow.set_entry_point("distribute")
        
        # 모든 분석가에게 병렬로 작업 분배
        for name in self.agents.keys():
            workflow.add_edge("distribute", name)
            workflow.add_edge(name, "aggregate")
        
        workflow.add_edge("aggregate", END)
        
        return workflow.compile()
    
    def distribute_task(self, state: MultiAgentState) -> Dict:
        """작업을 하위 작업으로 분배"""
        task = state["task"]
        
        subtasks = {
            "analyst1": f"Perform financial analysis for: {task}",
            "analyst2": f"Perform market analysis for: {task}",
            "analyst3": f"Perform risk analysis for: {task}"
        }
        
        return {"subtasks": subtasks}
    
    def aggregate_results(self, state: MultiAgentState) -> Dict:
        """병렬 실행 결과 집계"""
        all_outputs = state.get("agent_outputs", {})
        
        # 모든 분석 결과 통합
        combined_analysis = self.combine_analyses(all_outputs)
        
        return {
            "final_report": combined_analysis,
            "workflow_complete": True
        }
```

### 동적 에이전트 선택

```python
class DynamicOrchestrator:
    """작업에 따라 동적으로 에이전트 선택"""
    
    def __init__(self):
        self.agent_registry = {
            "research": ResearchAgent(),
            "coding": CodingAgent(),
            "testing": TestingAgent(),
            "data_analysis": DataAnalyst(),
            "ui_design": UIDesigner(),
            "security_audit": SecurityAuditor()
        }
        self.workflow = self._build_workflow()
    
    def _build_workflow(self) -> StateGraph:
        workflow = StateGraph(MultiAgentState)
        
        # 작업 분석 노드
        workflow.add_node("analyze_task", self.analyze_task)
        
        # 모든 에이전트 노드 추가
        for name, agent in self.agent_registry.items():
            workflow.add_node(name, agent.process)
        
        # 조정자 노드
        workflow.add_node("coordinator", self.coordinate)
        
        # 시작점
        workflow.set_entry_point("analyze_task")
        
        # 동적 라우팅
        workflow.add_conditional_edges(
            "analyze_task",
            self.route_to_agents,
            {name: name for name in self.agent_registry.keys()}
        )
        
        # 모든 에이전트는 조정자로
        for name in self.agent_registry.keys():
            workflow.add_edge(name, "coordinator")
        
        # 조정자의 결정에 따른 라우팅
        workflow.add_conditional_edges(
            "coordinator",
            self.coordinator_decision,
            {
                **{name: name for name in self.agent_registry.keys()},
                "end": END
            }
        )
        
        return workflow.compile()
    
    def analyze_task(self, state: MultiAgentState) -> Dict:
        """작업 분석 및 필요한 에이전트 식별"""
        task = state["task"]
        
        analysis_prompt = f"""
        Analyze this task and identify which agents are needed:
        Task: {task}
        
        Available agents: {list(self.agent_registry.keys())}
        
        Return the first agent that should handle this task.
        """
        
        first_agent = self.llm.invoke(analysis_prompt).content.strip()
        
        return {
            "current_agent": first_agent,
            "required_agents": self.identify_required_agents(task)
        }
    
    def route_to_agents(self, state: MultiAgentState) -> str:
        """첫 번째 에이전트로 라우팅"""
        return state.get("current_agent", "research")
    
    def coordinator_decision(self, state: MultiAgentState) -> str:
        """다음 에이전트 또는 종료 결정"""
        completed_agents = set(state.get("agent_outputs", {}).keys())
        required_agents = set(state.get("required_agents", []))
        
        remaining = required_agents - completed_agents
        
        if remaining:
            # 다음 에이전트 선택
            return list(remaining)[0]
        else:
            return "end"
```

## 7.4 에이전트 간 통신

### 메시지 기반 통신

```python
class MessageBus:
    """에이전트 간 메시지 전달"""
    
    def __init__(self):
        self.subscribers = {}
        self.message_queue = []
    
    def subscribe(self, agent_name: str, topics: List[str]):
        """특정 토픽 구독"""
        for topic in topics:
            if topic not in self.subscribers:
                self.subscribers[topic] = []
            self.subscribers[topic].append(agent_name)
    
    def publish(self, topic: str, message: Dict, sender: str):
        """메시지 발행"""
        self.message_queue.append({
            "topic": topic,
            "message": message,
            "sender": sender,
            "timestamp": datetime.now()
        })
        
        # 구독자에게 전달
        if topic in self.subscribers:
            for subscriber in self.subscribers[topic]:
                if subscriber != sender:  # 자기 자신 제외
                    self.deliver_message(subscriber, message)
    
    def deliver_message(self, agent_name: str, message: Dict):
        """메시지 전달"""
        # 실제 구현에서는 에이전트의 메시지 큐에 추가
        print(f"Delivering to {agent_name}: {message}")

class CommunicatingAgent(BaseAgent):
    """통신 가능한 에이전트"""
    
    def __init__(self, name: str, description: str, message_bus: MessageBus):
        super().__init__(name, description)
        self.message_bus = message_bus
        self.inbox = []
    
    def send_message(self, topic: str, content: Dict):
        """메시지 전송"""
        self.message_bus.publish(topic, content, self.name)
    
    def receive_message(self, message: Dict):
        """메시지 수신"""
        self.inbox.append(message)
    
    def process_inbox(self) -> List[Dict]:
        """받은 메시지 처리"""
        processed = self.inbox.copy()
        self.inbox.clear()
        return processed
```

### 공유 메모리 패턴

```python
class SharedMemory:
    """에이전트 간 공유 메모리"""
    
    def __init__(self):
        self.memory = {}
        self.locks = {}
    
    def read(self, key: str) -> Any:
        """데이터 읽기"""
        return self.memory.get(key)
    
    def write(self, key: str, value: Any, agent_name: str):
        """데이터 쓰기"""
        # 간단한 락 메커니즘
        if key in self.locks and self.locks[key] != agent_name:
            raise Exception(f"Resource {key} is locked by {self.locks[key]}")
        
        self.memory[key] = value
        
    def acquire_lock(self, key: str, agent_name: str):
        """락 획득"""
        if key in self.locks:
            return False
        self.locks[key] = agent_name
        return True
    
    def release_lock(self, key: str, agent_name: str):
        """락 해제"""
        if self.locks.get(key) == agent_name:
            del self.locks[key]

class SharedMemoryAgent(BaseAgent):
    """공유 메모리를 사용하는 에이전트"""
    
    def __init__(self, name: str, shared_memory: SharedMemory):
        super().__init__(name, "Agent with shared memory access")
        self.shared_memory = shared_memory
    
    def process(self, state: MultiAgentState) -> Dict:
        # 공유 데이터 읽기
        shared_data = self.shared_memory.read("project_data")
        
        # 처리
        result = self.perform_task(state["task"], shared_data)
        
        # 결과를 공유 메모리에 저장
        if self.shared_memory.acquire_lock("results", self.name):
            try:
                current_results = self.shared_memory.read("results") or []
                current_results.append(result)
                self.shared_memory.write("results", current_results, self.name)
            finally:
                self.shared_memory.release_lock("results", self.name)
        
        return {"agent_outputs": {self.name: result}}
```

## 7.5 고급 멀티 에이전트 패턴

### 계층적 에이전트 구조

```python
class HierarchicalAgentSystem:
    """계층적 에이전트 시스템"""
    
    def __init__(self):
        # 매니저 에이전트
        self.manager = ManagerAgent()
        
        # 팀 리더 에이전트들
        self.team_leaders = {
            "development": TeamLeaderAgent("Development Team"),
            "testing": TeamLeaderAgent("Testing Team"),
            "deployment": TeamLeaderAgent("Deployment Team")
        }
        
        # 작업자 에이전트들
        self.workers = {
            "development": [
                WorkerAgent("Frontend Developer"),
                WorkerAgent("Backend Developer"),
                WorkerAgent("Database Developer")
            ],
            "testing": [
                WorkerAgent("Unit Tester"),
                WorkerAgent("Integration Tester"),
                WorkerAgent("Performance Tester")
            ],
            "deployment": [
                WorkerAgent("DevOps Engineer"),
                WorkerAgent("Security Auditor")
            ]
        }
        
        self.workflow = self._build_hierarchy()
    
    def _build_hierarchy(self) -> StateGraph:
        workflow = StateGraph(MultiAgentState)
        
        # 매니저 노드
        workflow.add_node("manager", self.manager.process)
        
        # 팀 리더 노드들
        for team_name, leader in self.team_leaders.items():
            workflow.add_node(f"leader_{team_name}", leader.process)
        
        # 작업자 노드들
        for team_name, workers in self.workers.items():
            for i, worker in enumerate(workers):
                workflow.add_node(f"worker_{team_name}_{i}", worker.process)
        
        # 계층 구조 설정
        workflow.set_entry_point("manager")
        
        # 매니저 -> 팀 리더
        workflow.add_conditional_edges(
            "manager",
            self.manager_routing,
            {
                "development": "leader_development",
                "testing": "leader_testing",
                "deployment": "leader_deployment",
                "complete": END
            }
        )
        
        # 팀 리더 -> 작업자
        for team_name in self.team_leaders.keys():
            workflow.add_conditional_edges(
                f"leader_{team_name}",
                lambda s: self.team_leader_routing(s, team_name),
                {
                    **{f"worker_{i}": f"worker_{team_name}_{i}" 
                       for i in range(len(self.workers[team_name]))},
                    "report": "manager"
                }
            )
        
        # 작업자 -> 팀 리더
        for team_name, workers in self.workers.items():
            for i in range(len(workers)):
                workflow.add_edge(f"worker_{team_name}_{i}", f"leader_{team_name}")
        
        return workflow.compile()
```

### 경쟁 에이전트 시스템

```python
class CompetitiveAgentSystem:
    """여러 에이전트가 경쟁하여 최적 솔루션 선택"""
    
    def __init__(self):
        self.competitors = [
            SolutionAgent("Algorithm A", approach="greedy"),
            SolutionAgent("Algorithm B", approach="dynamic_programming"),
            SolutionAgent("Algorithm C", approach="machine_learning")
        ]
        self.evaluator = EvaluatorAgent()
        self.workflow = self._build_competition()
    
    def _build_competition(self) -> StateGraph:
        workflow = StateGraph(MultiAgentState)
        
        # 문제 분배 노드
        workflow.add_node("distribute_problem", self.distribute_problem)
        
        # 경쟁자 노드들
        for i, competitor in enumerate(self.competitors):
            workflow.add_node(f"competitor_{i}", competitor.process)
        
        # 평가자 노드
        workflow.add_node("evaluate", self.evaluator.process)
        
        # 플로우 설정
        workflow.set_entry_point("distribute_problem")
        
        # 모든 경쟁자에게 문제 분배
        for i in range(len(self.competitors)):
            workflow.add_edge("distribute_problem", f"competitor_{i}")
            workflow.add_edge(f"competitor_{i}", "evaluate")
        
        workflow.add_edge("evaluate", END)
        
        return workflow.compile()
    
    def distribute_problem(self, state: MultiAgentState) -> Dict:
        """모든 경쟁자에게 동일한 문제 분배"""
        return {
            "competition_started": True,
            "start_time": datetime.now()
        }

class EvaluatorAgent(BaseAgent):
    """솔루션 평가 에이전트"""
    
    def __init__(self):
        super().__init__(
            "Evaluator",
            "Evaluates and selects the best solution"
        )
    
    def process(self, state: MultiAgentState) -> Dict:
        solutions = state.get("agent_outputs", {})
        
        # 각 솔루션 평가
        scores = {}
        for agent_name, solution in solutions.items():
            score = self.evaluate_solution(solution)
            scores[agent_name] = score
        
        # 최고 점수 선택
        best_agent = max(scores.items(), key=lambda x: x[1]["total_score"])
        
        return {
            "winner": best_agent[0],
            "winning_solution": solutions[best_agent[0]],
            "all_scores": scores,
            "workflow_complete": True
        }
    
    def evaluate_solution(self, solution: Dict) -> Dict:
        """솔루션 평가"""
        return {
            "correctness": self.check_correctness(solution),
            "efficiency": self.measure_efficiency(solution),
            "readability": self.assess_readability(solution),
            "total_score": self.calculate_total_score(solution)
        }
```

### 학습하는 에이전트 시스템

```python
class LearningAgentSystem:
    """경험을 통해 학습하는 에이전트 시스템"""
    
    def __init__(self):
        self.experience_db = ExperienceDatabase()
        self.agents = {
            "novice": LearningAgent("Novice", experience_level=0),
            "intermediate": LearningAgent("Intermediate", experience_level=50),
            "expert": LearningAgent("Expert", experience_level=100)
        }
        
    def create_workflow(self) -> StateGraph:
        workflow = StateGraph(MultiAgentState)
        
        # 작업 할당 노드
        workflow.add_node("task_assignment", self.assign_task)
        
        # 학습 에이전트 노드들
        for name, agent in self.agents.items():
            workflow.add_node(name, agent.process)
            workflow.add_node(f"{name}_learn", agent.learn)
        
        # 멘토링 노드
        workflow.add_node("mentoring", self.mentoring_session)
        
        # 플로우 설정
        workflow.set_entry_point("task_assignment")
        
        # 작업 할당 -> 적절한 에이전트
        workflow.add_conditional_edges(
            "task_assignment",
            self.select_agent_by_difficulty,
            {name: name for name in self.agents.keys()}
        )
        
        # 처리 후 학습
        for name in self.agents.keys():
            workflow.add_edge(name, f"{name}_learn")
            workflow.add_edge(f"{name}_learn", "mentoring")
        
        workflow.add_edge("mentoring", END)
        
        return workflow.compile()
    
    def mentoring_session(self, state: MultiAgentState) -> Dict:
        """전문가가 초보자를 멘토링"""
        results = state.get("agent_outputs", {})
        
        # 가장 경험 많은 에이전트가 멘토 역할
        mentor = self.agents["expert"]
        
        feedback = {}
        for agent_name, output in results.items():
            if agent_name != "expert":
                feedback[agent_name] = mentor.provide_feedback(output)
        
        # 경험 데이터베이스에 저장
        self.experience_db.store_experience({
            "task": state["task"],
            "results": results,
            "feedback": feedback,
            "timestamp": datetime.now()
        })
        
        return {"mentoring_feedback": feedback}

class LearningAgent(BaseAgent):
    """학습 능력이 있는 에이전트"""
    
    def __init__(self, name: str, experience_level: int):
        super().__init__(name, f"Learning agent with experience level {experience_level}")
        self.experience_level = experience_level
        self.learned_patterns = []
    
    def process(self, state: MultiAgentState) -> Dict:
        # 경험 수준에 따른 처리
        if self.experience_level < 30:
            approach = "basic"
        elif self.experience_level < 70:
            approach = "intermediate"
        else:
            approach = "advanced"
        
        # 학습된 패턴 적용
        result = self.apply_learned_patterns(state["task"], approach)
        
        return {
            "agent_outputs": {self.name: result},
            "approach_used": approach
        }
    
    def learn(self, state: MultiAgentState) -> Dict:
        """경험으로부터 학습"""
        own_output = state["agent_outputs"].get(self.name, {})
        
        # 성공/실패 분석
        success_rate = self.analyze_performance(own_output)
        
        # 경험치 증가
        if success_rate > 0.8:
            self.experience_level += 5
        elif success_rate > 0.5:
            self.experience_level += 2
        
        # 새로운 패턴 학습
        new_pattern = self.extract_pattern(state["task"], own_output)
        if new_pattern:
            self.learned_patterns.append(new_pattern)
        
        return {
            "learning_progress": {
                "new_experience_level": self.experience_level,
                "patterns_learned": len(self.learned_patterns)
            }
        }
```

## 실습 프로젝트: 소프트웨어 개발 팀 시뮬레이션

```python
class SoftwareDevelopmentTeam:
    """완전한 소프트웨어 개발 팀 시뮬레이션"""
    
    def __init__(self):
        # 팀 구성
        self.product_manager = ProductManagerAgent()
        self.architects = [
            SoftwareArchitect("Frontend Architecture"),
            SoftwareArchitect("Backend Architecture"),
            SoftwareArchitect("Data Architecture")
        ]
        self.developers = [
            Developer("Frontend", ["React", "TypeScript"]),
            Developer("Backend", ["Python", "FastAPI"]),
            Developer("Database", ["PostgreSQL", "Redis"]),
            Developer("DevOps", ["Docker", "Kubernetes"])
        ]
        self.qa_team = [
            QAEngineer("Automated Testing"),
            QAEngineer("Manual Testing"),
            QAEngineer("Performance Testing")
        ]
        self.tech_writer = TechnicalWriter()
        
        self.workflow = self._build_team_workflow()
    
    def _build_team_workflow(self) -> StateGraph:
        workflow = StateGraph(ProjectState)
        
        # Phase 1: 요구사항 분석
        workflow.add_node("requirements", self.product_manager.gather_requirements)
        workflow.add_node("architecture", self.architecture_meeting)
        
        # Phase 2: 개발
        workflow.add_node("sprint_planning", self.sprint_planning)
        workflow.add_node("development", self.development_phase)
        workflow.add_node("code_review", self.code_review)
        
        # Phase 3: 테스팅
        workflow.add_node("testing", self.testing_phase)
        workflow.add_node("bug_fixing", self.bug_fixing)
        
        # Phase 4: 배포
        workflow.add_node("deployment", self.deployment_phase)
        workflow.add_node("documentation", self.tech_writer.create_documentation)
        
        # 플로우 설정
        workflow.set_entry_point("requirements")
        workflow.add_edge("requirements", "architecture")
        workflow.add_edge("architecture", "sprint_planning")
        workflow.add_edge("sprint_planning", "development")
        workflow.add_edge("development", "code_review")
        
        # 코드 리뷰 결과에 따른 분기
        workflow.add_conditional_edges(
            "code_review",
            self.review_decision,
            {
                "approved": "testing",
                "needs_changes": "development"
            }
        )
        
        workflow.add_edge("testing", "bug_fixing")
        
        # 버그 수정 후 재테스트 또는 배포
        workflow.add_conditional_edges(
            "bug_fixing",
            self.bug_status_check,
            {
                "retest": "testing",
                "ready": "deployment"
            }
        )
        
        workflow.add_edge("deployment", "documentation")
        workflow.add_edge("documentation", END)
        
        return workflow.compile()
    
    def architecture_meeting(self, state: ProjectState) -> Dict:
        """아키텍트들의 설계 회의"""
        requirements = state["requirements"]
        
        # 각 아키텍트가 자신의 영역 설계
        designs = {}
        for architect in self.architects:
            design = architect.create_design(requirements)
            designs[architect.specialty] = design
        
        # 통합 아키텍처 문서 생성
        integrated_design = self.integrate_designs(designs)
        
        return {
            "architecture": integrated_design,
            "tech_stack": self.decide_tech_stack(integrated_design)
        }
    
    def sprint_planning(self, state: ProjectState) -> Dict:
        """스프린트 계획"""
        architecture = state["architecture"]
        
        # 작업 분해
        tasks = self.break_down_tasks(architecture)
        
        # 개발자별 작업 할당
        assignments = self.assign_tasks(tasks, self.developers)
        
        return {
            "sprint_tasks": tasks,
            "task_assignments": assignments,
            "sprint_duration": "2 weeks"
        }
    
    def development_phase(self, state: ProjectState) -> Dict:
        """개발 단계"""
        assignments = state["task_assignments"]
        
        # 각 개발자가 할당된 작업 수행
        code_outputs = {}
        for developer in self.developers:
            assigned_tasks = assignments.get(developer.name, [])
            code = developer.write_code(assigned_tasks, state["architecture"])
            code_outputs[developer.name] = code
        
        return {
            "code_base": self.merge_code(code_outputs),
            "commit_history": self.generate_commit_history(code_outputs)
        }
    
    def testing_phase(self, state: ProjectState) -> Dict:
        """테스팅 단계"""
        code_base = state["code_base"]
        
        # 각 QA 엔지니어가 테스트 수행
        test_results = {}
        bugs_found = []
        
        for qa_engineer in self.qa_team:
            results = qa_engineer.run_tests(code_base)
            test_results[qa_engineer.specialty] = results
            bugs_found.extend(results.get("bugs", []))
        
        return {
            "test_results": test_results,
            "bugs": bugs_found,
            "test_coverage": self.calculate_coverage(test_results)
        }
    
    def deployment_phase(self, state: ProjectState) -> Dict:
        """배포 단계"""
        # DevOps 개발자가 배포 수행
        devops_dev = next(d for d in self.developers if d.specialty == "DevOps")
        
        deployment_config = devops_dev.create_deployment_config(state["code_base"])
        deployment_result = devops_dev.deploy(deployment_config)
        
        return {
            "deployment_status": deployment_result,
            "deployment_url": "https://app.example.com",
            "monitoring_dashboard": "https://monitoring.example.com"
        }

# 프로젝트 실행
team = SoftwareDevelopmentTeam()
project_app = team.workflow

# 프로젝트 시작
initial_state = {
    "project_name": "E-commerce Platform",
    "requirements": {
        "functional": [
            "User authentication",
            "Product catalog",
            "Shopping cart",
            "Payment processing"
        ],
        "non_functional": [
            "99.9% uptime",
            "< 200ms response time",
            "Support 10k concurrent users"
        ]
    }
}

# 전체 개발 프로세스 실행
result = project_app.invoke(initial_state)

print(f"Project completed!")
print(f"Deployment URL: {result['deployment_url']}")
print(f"Documentation: {result['documentation']}")
```

## 실습 과제

1. 협상 에이전트 시스템 구현 (구매자/판매자)
2. 뉴스 분석 멀티 에이전트 시스템 구축
3. 게임 AI 에이전트 팀 만들기
4. 연구 논문 작성 에이전트 시스템 개발
5. 고객 서비스 멀티 에이전트 구현

## 요약

- 멀티 에이전트 시스템은 복잡한 작업을 전문화된 에이전트들이 협업하여 해결
- 순차적, 병렬, 계층적 등 다양한 협업 패턴 존재
- 메시지 버스나 공유 메모리를 통한 에이전트 간 통신
- 동적 에이전트 선택으로 유연한 시스템 구축 가능
- 경쟁이나 학습 메커니즘으로 더 지능적인 시스템 구현
- 실제 소프트웨어 개발 팀처럼 복잡한 워크플로우 시뮬레이션 가능

## 다음 장 예고

다음 장에서는 수퍼바이저 패턴을 활용한 고급 에이전트 조정 기법을 다루겠습니다. 중앙 집중식 제어와 분산 제어의 장단점을 비교하고 실제 구현해보겠습니다.

---

[← 이전: Chapter 6](chapter06.md) | [다음: Chapter 8 →](chapter08.md)