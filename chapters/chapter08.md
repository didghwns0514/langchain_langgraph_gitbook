# Chapter 8: 수퍼바이저 패턴

## 학습 목표

이 장을 마치면 다음을 마스터하게 됩니다:
- 수퍼바이저 패턴의 개념과 장점 이해하기
- 중앙 집중식 에이전트 조정 구현하기
- 동적 작업 할당과 모니터링 시스템 구축하기
- 고급 수퍼바이저 전략 적용하기

## 8.1 수퍼바이저 패턴이란?

### 개념과 필요성

```python
# 수퍼바이저 없는 시스템의 문제점
def chaotic_multi_agent():
    """조정자 없이 에이전트들이 독립적으로 동작"""
    agents = ["Agent A", "Agent B", "Agent C"]
    
    # 문제점:
    # 1. 작업 중복
    # 2. 리소스 충돌
    # 3. 전체적인 진행 상황 파악 어려움
    # 4. 우선순위 조정 불가

# 수퍼바이저 패턴의 해결책
def supervisor_pattern():
    """중앙 수퍼바이저가 전체 워크플로우 조정"""
    supervisor = "Central Supervisor"
    agents = ["Worker A", "Worker B", "Worker C"]
    
    # 장점:
    # 1. 작업 할당 최적화
    # 2. 진행 상황 모니터링
    # 3. 동적 우선순위 조정
    # 4. 에러 처리 중앙화
```

### 수퍼바이저 아키텍처

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Dict, Optional, Literal
from enum import Enum

class TaskStatus(Enum):
    PENDING = "pending"
    ASSIGNED = "assigned"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"

class Task(TypedDict):
    id: str
    description: str
    priority: int
    status: TaskStatus
    assigned_to: Optional[str]
    result: Optional[Dict]
    error: Optional[str]

class SupervisorState(TypedDict):
    tasks: List[Task]
    agents: Dict[str, Dict]  # agent_name -> agent_info
    current_task_id: Optional[str]
    workflow_status: str
    metrics: Dict[str, float]
```

## 8.2 기본 수퍼바이저 구현

### 수퍼바이저 클래스

```python
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
import json

class BasicSupervisor:
    """기본 수퍼바이저 구현"""
    
    def __init__(self, agents: Dict[str, BaseAgent]):
        self.agents = agents
        self.llm = ChatOpenAI(temperature=0, model="gpt-4")
        self.workflow = self._build_workflow()
    
    def _build_workflow(self) -> StateGraph:
        workflow = StateGraph(SupervisorState)
        
        # 수퍼바이저 노드
        workflow.add_node("supervisor", self.supervisor_node)
        workflow.add_node("task_assignment", self.assign_tasks)
        workflow.add_node("monitor", self.monitor_progress)
        workflow.add_node("complete", self.complete_workflow)
        
        # 에이전트 노드들
        for agent_name, agent in self.agents.items():
            workflow.add_node(agent_name, agent.process)
        
        # 시작점
        workflow.set_entry_point("supervisor")
        
        # 수퍼바이저 플로우
        workflow.add_edge("supervisor", "task_assignment")
        
        # 작업 할당 후 라우팅
        workflow.add_conditional_edges(
            "task_assignment",
            self.route_to_agent,
            {
                **{name: name for name in self.agents.keys()},
                "monitor": "monitor",
                "complete": "complete"
            }
        )
        
        # 에이전트 완료 후 모니터링
        for agent_name in self.agents.keys():
            workflow.add_edge(agent_name, "monitor")
        
        # 모니터링 후 결정
        workflow.add_conditional_edges(
            "monitor",
            self.monitor_decision,
            {
                "assign_more": "task_assignment",
                "complete": "complete",
                "supervisor": "supervisor"
            }
        )
        
        workflow.add_edge("complete", END)
        
        return workflow.compile()
    
    def supervisor_node(self, state: SupervisorState) -> Dict:
        """수퍼바이저 메인 로직"""
        tasks = state["tasks"]
        agents = state["agents"]
        
        # 전체 상황 분석
        analysis_prompt = f"""
        Analyze the current workflow state:
        
        Tasks: {json.dumps([t for t in tasks], indent=2)}
        Available Agents: {list(agents.keys())}
        
        Provide:
        1. Overall progress assessment
        2. Bottlenecks or issues
        3. Optimization suggestions
        """
        
        analysis = self.llm.invoke(analysis_prompt).content
        
        # 우선순위 재조정
        prioritized_tasks = self.prioritize_tasks(tasks, analysis)
        
        return {
            "tasks": prioritized_tasks,
            "workflow_status": "analyzing",
            "metrics": {
                "total_tasks": len(tasks),
                "completed_tasks": len([t for t in tasks if t["status"] == TaskStatus.COMPLETED]),
                "failed_tasks": len([t for t in tasks if t["status"] == TaskStatus.FAILED])
            }
        }
    
    def assign_tasks(self, state: SupervisorState) -> Dict:
        """작업을 에이전트에게 할당"""
        tasks = state["tasks"]
        agents = state["agents"]
        
        # 미할당 작업 찾기
        unassigned = [t for t in tasks if t["status"] == TaskStatus.PENDING]
        
        if not unassigned:
            return state
        
        # 다음 작업 선택
        next_task = unassigned[0]  # 우선순위가 높은 순으로 정렬되어 있음
        
        # 최적의 에이전트 선택
        best_agent = self.select_best_agent(next_task, agents)
        
        # 작업 할당
        next_task["status"] = TaskStatus.ASSIGNED
        next_task["assigned_to"] = best_agent
        
        return {
            "current_task_id": next_task["id"],
            "workflow_status": f"assigned_to_{best_agent}"
        }
    
    def select_best_agent(self, task: Task, agents: Dict[str, Dict]) -> str:
        """작업에 가장 적합한 에이전트 선택"""
        prompt = f"""
        Select the best agent for this task:
        
        Task: {task['description']}
        
        Available agents and their capabilities:
        {json.dumps(agents, indent=2)}
        
        Return only the agent name.
        """
        
        best_agent = self.llm.invoke(prompt).content.strip()
        
        # 유효성 검사
        if best_agent not in agents:
            # 폴백: 첫 번째 에이전트 선택
            best_agent = list(agents.keys())[0]
        
        return best_agent
    
    def route_to_agent(self, state: SupervisorState) -> str:
        """작업을 할당받은 에이전트로 라우팅"""
        current_task_id = state.get("current_task_id")
        
        if not current_task_id:
            return "monitor"
        
        # 현재 작업 찾기
        current_task = next(
            (t for t in state["tasks"] if t["id"] == current_task_id),
            None
        )
        
        if current_task and current_task["assigned_to"]:
            return current_task["assigned_to"]
        
        return "monitor"
    
    def monitor_progress(self, state: SupervisorState) -> Dict:
        """진행 상황 모니터링"""
        tasks = state["tasks"]
        
        # 상태별 작업 수 계산
        status_counts = {}
        for task in tasks:
            status = task["status"]
            status_counts[status] = status_counts.get(status, 0) + 1
        
        # 완료율 계산
        total = len(tasks)
        completed = status_counts.get(TaskStatus.COMPLETED, 0)
        completion_rate = completed / total if total > 0 else 0
        
        # 실패한 작업 처리
        failed_tasks = [t for t in tasks if t["status"] == TaskStatus.FAILED]
        if failed_tasks:
            # 재시도 또는 다른 에이전트에 재할당
            for task in failed_tasks:
                task["status"] = TaskStatus.PENDING
                task["assigned_to"] = None
        
        return {
            "metrics": {
                **state.get("metrics", {}),
                "completion_rate": completion_rate,
                "status_distribution": status_counts
            },
            "workflow_status": "monitoring"
        }
    
    def monitor_decision(self, state: SupervisorState) -> str:
        """모니터링 후 다음 액션 결정"""
        completion_rate = state.get("metrics", {}).get("completion_rate", 0)
        pending_tasks = [t for t in state["tasks"] if t["status"] == TaskStatus.PENDING]
        
        if completion_rate >= 1.0:
            return "complete"
        elif pending_tasks:
            return "assign_more"
        else:
            # 진행 중인 작업이 있으면 대기
            return "supervisor"
    
    def complete_workflow(self, state: SupervisorState) -> Dict:
        """워크플로우 완료 처리"""
        tasks = state["tasks"]
        
        # 최종 보고서 생성
        report = self.generate_final_report(tasks, state.get("metrics", {}))
        
        return {
            "workflow_status": "completed",
            "final_report": report
        }
    
    def generate_final_report(self, tasks: List[Task], metrics: Dict) -> str:
        """최종 보고서 생성"""
        report_prompt = f"""
        Generate a final report for the completed workflow:
        
        Tasks completed: {len([t for t in tasks if t['status'] == TaskStatus.COMPLETED])}
        Total tasks: {len(tasks)}
        Metrics: {json.dumps(metrics, indent=2)}
        
        Include:
        1. Executive summary
        2. Task breakdown
        3. Performance metrics
        4. Recommendations
        """
        
        return self.llm.invoke(report_prompt).content
```

## 8.3 동적 수퍼바이저

### 적응형 수퍼바이저

```python
class AdaptiveSupervisor(BasicSupervisor):
    """상황에 따라 전략을 조정하는 수퍼바이저"""
    
    def __init__(self, agents: Dict[str, BaseAgent]):
        super().__init__(agents)
        self.performance_history = {}
        self.strategy = "balanced"  # balanced, speed, quality
    
    def supervisor_node(self, state: SupervisorState) -> Dict:
        """적응형 수퍼바이저 로직"""
        # 현재 성능 분석
        performance = self.analyze_performance(state)
        
        # 전략 조정
        self.adjust_strategy(performance)
        
        # 전략에 따른 작업 우선순위 조정
        tasks = self.reprioritize_by_strategy(state["tasks"])
        
        return {
            **super().supervisor_node(state),
            "tasks": tasks,
            "current_strategy": self.strategy
        }
    
    def analyze_performance(self, state: SupervisorState) -> Dict:
        """성능 분석"""
        metrics = state.get("metrics", {})
        agents = state["agents"]
        
        # 에이전트별 성능 계산
        agent_performance = {}
        for agent_name in agents:
            completed = len([
                t for t in state["tasks"] 
                if t["assigned_to"] == agent_name and t["status"] == TaskStatus.COMPLETED
            ])
            failed = len([
                t for t in state["tasks"]
                if t["assigned_to"] == agent_name and t["status"] == TaskStatus.FAILED
            ])
            
            total = completed + failed
            success_rate = completed / total if total > 0 else 0
            
            agent_performance[agent_name] = {
                "success_rate": success_rate,
                "completed_tasks": completed,
                "failed_tasks": failed
            }
        
        return {
            "overall_completion": metrics.get("completion_rate", 0),
            "agent_performance": agent_performance,
            "bottlenecks": self.identify_bottlenecks(state)
        }
    
    def identify_bottlenecks(self, state: SupervisorState) -> List[str]:
        """병목 현상 식별"""
        bottlenecks = []
        
        # 특정 에이전트에 작업이 몰려있는지 확인
        agent_workload = {}
        for task in state["tasks"]:
            if task["status"] in [TaskStatus.ASSIGNED, TaskStatus.IN_PROGRESS]:
                agent = task["assigned_to"]
                agent_workload[agent] = agent_workload.get(agent, 0) + 1
        
        avg_workload = sum(agent_workload.values()) / len(agent_workload) if agent_workload else 0
        
        for agent, workload in agent_workload.items():
            if workload > avg_workload * 1.5:
                bottlenecks.append(f"{agent} is overloaded")
        
        return bottlenecks
    
    def adjust_strategy(self, performance: Dict):
        """성능에 따른 전략 조정"""
        completion_rate = performance["overall_completion"]
        bottlenecks = performance["bottlenecks"]
        
        if completion_rate < 0.3 and len(bottlenecks) > 0:
            # 초기 단계에서 병목 발생 - 속도 우선
            self.strategy = "speed"
        elif completion_rate > 0.7:
            # 마무리 단계 - 품질 우선
            self.strategy = "quality"
        else:
            # 중간 단계 - 균형
            self.strategy = "balanced"
    
    def reprioritize_by_strategy(self, tasks: List[Task]) -> List[Task]:
        """전략에 따른 작업 우선순위 재조정"""
        if self.strategy == "speed":
            # 간단한 작업 우선
            return sorted(tasks, key=lambda t: (
                0 if t["status"] == TaskStatus.PENDING else 1,
                -t.get("estimated_complexity", 5)  # 복잡도가 낮은 것 우선
            ))
        elif self.strategy == "quality":
            # 중요한 작업 우선
            return sorted(tasks, key=lambda t: (
                0 if t["status"] == TaskStatus.PENDING else 1,
                -t["priority"]  # 우선순위가 높은 것 우선
            ))
        else:
            # 균형잡힌 접근
            return sorted(tasks, key=lambda t: (
                0 if t["status"] == TaskStatus.PENDING else 1,
                -t["priority"] * 0.7 - (10 - t.get("estimated_complexity", 5)) * 0.3
            ))
    
    def select_best_agent(self, task: Task, agents: Dict[str, Dict]) -> str:
        """성능 기반 에이전트 선택"""
        # 기본 선택
        best_agent = super().select_best_agent(task, agents)
        
        # 성능 이력 확인
        if self.performance_history:
            # 성공률이 가장 높은 에이전트 선호
            agent_scores = {}
            for agent_name in agents:
                history = self.performance_history.get(agent_name, {})
                success_rate = history.get("success_rate", 0.5)
                workload = history.get("current_workload", 0)
                
                # 성공률이 높고 현재 작업량이 적은 에이전트 선호
                score = success_rate * (1 - workload / 10)
                agent_scores[agent_name] = score
            
            # 최고 점수 에이전트 선택
            best_agent = max(agent_scores.items(), key=lambda x: x[1])[0]
        
        return best_agent
```

### 계층적 수퍼바이저

```python
class HierarchicalSupervisor:
    """다층 수퍼바이저 구조"""
    
    def __init__(self):
        # 최상위 수퍼바이저
        self.chief_supervisor = ChiefSupervisor()
        
        # 중간 관리자들
        self.department_supervisors = {
            "development": DepartmentSupervisor("Development"),
            "testing": DepartmentSupervisor("Testing"),
            "deployment": DepartmentSupervisor("Deployment")
        }
        
        # 실제 작업 에이전트들
        self.workers = {
            "development": [
                WorkerAgent("Dev1"),
                WorkerAgent("Dev2"),
                WorkerAgent("Dev3")
            ],
            "testing": [
                WorkerAgent("Test1"),
                WorkerAgent("Test2")
            ],
            "deployment": [
                WorkerAgent("Deploy1")
            ]
        }
        
        self.workflow = self._build_hierarchy()
    
    def _build_hierarchy(self) -> StateGraph:
        workflow = StateGraph(HierarchicalState)
        
        # Chief Supervisor
        workflow.add_node("chief", self.chief_supervisor.process)
        
        # Department Supervisors
        for dept, supervisor in self.department_supervisors.items():
            workflow.add_node(f"supervisor_{dept}", supervisor.process)
        
        # Workers
        for dept, workers in self.workers.items():
            for i, worker in enumerate(workers):
                workflow.add_node(f"worker_{dept}_{i}", worker.process)
        
        # Chief -> Department Supervisors
        workflow.set_entry_point("chief")
        workflow.add_conditional_edges(
            "chief",
            self.chief_routing,
            {
                **{f"supervisor_{dept}": f"supervisor_{dept}" 
                   for dept in self.department_supervisors},
                "report": "final_report"
            }
        )
        
        # Department Supervisors -> Workers
        for dept in self.department_supervisors:
            workflow.add_conditional_edges(
                f"supervisor_{dept}",
                lambda s: self.department_routing(s, dept),
                {
                    **{f"worker_{i}": f"worker_{dept}_{i}" 
                       for i in range(len(self.workers[dept]))},
                    "chief": "chief"
                }
            )
        
        # Workers -> Department Supervisors
        for dept, workers in self.workers.items():
            for i in range(len(workers)):
                workflow.add_edge(f"worker_{dept}_{i}", f"supervisor_{dept}")
        
        # Final report
        workflow.add_node("final_report", self.generate_final_report)
        workflow.add_edge("final_report", END)
        
        return workflow.compile()
    
    def chief_routing(self, state: HierarchicalState) -> str:
        """최상위 수퍼바이저의 라우팅 결정"""
        phase = state.get("current_phase", "development")
        
        if state.get("all_complete", False):
            return "report"
        
        return f"supervisor_{phase}"
    
    def department_routing(self, state: HierarchicalState, department: str) -> str:
        """부서 수퍼바이저의 라우팅 결정"""
        dept_tasks = state.get(f"{department}_tasks", [])
        
        # 미완료 작업 찾기
        pending = [t for t in dept_tasks if not t.get("completed", False)]
        
        if not pending:
            return "chief"  # 상위 수퍼바이저에게 보고
        
        # 작업량이 가장 적은 워커 선택
        worker_loads = state.get(f"{department}_worker_loads", {})
        min_load_worker = min(
            worker_loads.items(),
            key=lambda x: x[1],
            default=(0, float('inf'))
        )[0]
        
        return f"worker_{min_load_worker}"

class ChiefSupervisor:
    """최상위 수퍼바이저"""
    
    def process(self, state: HierarchicalState) -> Dict:
        """전체 프로젝트 조정"""
        # 각 부서의 진행 상황 확인
        progress = {
            "development": self.check_department_progress(state, "development"),
            "testing": self.check_department_progress(state, "testing"),
            "deployment": self.check_department_progress(state, "deployment")
        }
        
        # 다음 단계 결정
        current_phase = state.get("current_phase", "development")
        
        if progress[current_phase] >= 1.0:
            # 현재 단계 완료, 다음 단계로
            phase_order = ["development", "testing", "deployment"]
            current_idx = phase_order.index(current_phase)
            
            if current_idx < len(phase_order) - 1:
                next_phase = phase_order[current_idx + 1]
                return {
                    "current_phase": next_phase,
                    f"{next_phase}_tasks": self.create_phase_tasks(next_phase)
                }
            else:
                return {"all_complete": True}
        
        return state
    
    def check_department_progress(self, state: HierarchicalState, dept: str) -> float:
        """부서별 진행률 확인"""
        tasks = state.get(f"{dept}_tasks", [])
        if not tasks:
            return 0.0
        
        completed = len([t for t in tasks if t.get("completed", False)])
        return completed / len(tasks)
```

## 8.4 고급 수퍼바이저 패턴

### 학습하는 수퍼바이저

```python
import numpy as np
from collections import defaultdict

class LearningSupervisor(AdaptiveSupervisor):
    """경험을 통해 학습하는 수퍼바이저"""
    
    def __init__(self, agents: Dict[str, BaseAgent]):
        super().__init__(agents)
        self.task_history = defaultdict(list)
        self.agent_skills = defaultdict(lambda: defaultdict(float))
        self.learning_rate = 0.1
    
    def learn_from_outcome(self, task: Task, agent: str, success: bool):
        """작업 결과로부터 학습"""
        # 작업 특성 추출
        task_features = self.extract_task_features(task)
        
        # 에이전트의 해당 작업 유형에 대한 스킬 업데이트
        for feature, value in task_features.items():
            current_skill = self.agent_skills[agent][feature]
            
            if success:
                # 성공 시 스킬 증가
                self.agent_skills[agent][feature] = current_skill + self.learning_rate * (1 - current_skill)
            else:
                # 실패 시 스킬 감소
                self.agent_skills[agent][feature] = current_skill * (1 - self.learning_rate)
        
        # 히스토리 저장
        self.task_history[agent].append({
            "task": task,
            "success": success,
            "timestamp": datetime.now()
        })
    
    def extract_task_features(self, task: Task) -> Dict[str, float]:
        """작업에서 특성 추출"""
        description = task["description"].lower()
        
        features = {
            "complexity": task.get("estimated_complexity", 5) / 10,
            "priority": task["priority"] / 10,
            "coding": 1.0 if any(word in description for word in ["code", "implement", "develop"]) else 0.0,
            "testing": 1.0 if any(word in description for word in ["test", "verify", "validate"]) else 0.0,
            "analysis": 1.0 if any(word in description for word in ["analyze", "investigate", "research"]) else 0.0,
            "documentation": 1.0 if any(word in description for word in ["document", "write", "explain"]) else 0.0
        }
        
        return features
    
    def predict_success_probability(self, task: Task, agent: str) -> float:
        """작업 성공 확률 예측"""
        task_features = self.extract_task_features(task)
        agent_skills = self.agent_skills[agent]
        
        # 가중 평균으로 성공 확률 계산
        total_weight = 0
        weighted_skill = 0
        
        for feature, importance in task_features.items():
            if importance > 0:
                skill_level = agent_skills.get(feature, 0.5)  # 기본값 0.5
                weighted_skill += skill_level * importance
                total_weight += importance
        
        if total_weight > 0:
            return weighted_skill / total_weight
        else:
            return 0.5  # 정보가 없으면 50%
    
    def select_best_agent(self, task: Task, agents: Dict[str, Dict]) -> str:
        """학습된 정보를 바탕으로 최적 에이전트 선택"""
        agent_scores = {}
        
        for agent_name in agents:
            # 성공 확률 예측
            success_prob = self.predict_success_probability(task, agent_name)
            
            # 현재 작업량 고려
            current_load = self.get_agent_workload(agent_name)
            
            # 최종 점수 계산
            score = success_prob * (1 - current_load / 10)
            agent_scores[agent_name] = score
        
        # 탐색과 활용의 균형 (epsilon-greedy)
        epsilon = 0.1
        if np.random.random() < epsilon:
            # 탐색: 무작위 선택
            return np.random.choice(list(agents.keys()))
        else:
            # 활용: 최고 점수 에이전트 선택
            return max(agent_scores.items(), key=lambda x: x[1])[0]
    
    def generate_learning_report(self) -> str:
        """학습 결과 리포트 생성"""
        report = "=== Learning Supervisor Report ===\n\n"
        
        # 에이전트별 스킬 레벨
        report += "Agent Skill Levels:\n"
        for agent, skills in self.agent_skills.items():
            report += f"\n{agent}:\n"
            for skill, level in sorted(skills.items(), key=lambda x: -x[1]):
                report += f"  - {skill}: {level:.2f}\n"
        
        # 성공률 통계
        report += "\n\nSuccess Rate Statistics:\n"
        for agent, history in self.task_history.items():
            total = len(history)
            if total > 0:
                successes = sum(1 for h in history if h["success"])
                success_rate = successes / total
                report += f"  - {agent}: {success_rate:.2%} ({successes}/{total})\n"
        
        return report
```

### 협상하는 수퍼바이저

```python
class NegotiatingSupervisor:
    """에이전트와 협상하여 작업을 할당하는 수퍼바이저"""
    
    def __init__(self, agents: Dict[str, NegotiatingAgent]):
        self.agents = agents
        self.workflow = self._build_workflow()
    
    def negotiate_task_assignment(self, task: Task, state: SupervisorState) -> Dict:
        """작업 할당을 위한 협상"""
        # 모든 에이전트에게 입찰 요청
        bids = {}
        for agent_name, agent in self.agents.items():
            bid = agent.bid_for_task(task, state)
            bids[agent_name] = bid
        
        # 최적 입찰 선택
        winning_bid = self.evaluate_bids(bids, task)
        
        if winning_bid:
            # 작업 할당
            task["assigned_to"] = winning_bid["agent"]
            task["agreed_terms"] = winning_bid["terms"]
            
            # 에이전트에게 확정 통보
            self.agents[winning_bid["agent"]].accept_task(task)
        
        return {
            "negotiation_result": winning_bid,
            "all_bids": bids
        }
    
    def evaluate_bids(self, bids: Dict[str, Dict], task: Task) -> Optional[Dict]:
        """입찰 평가 및 선택"""
        valid_bids = []
        
        for agent_name, bid in bids.items():
            if bid["willing_to_accept"]:
                score = self.calculate_bid_score(bid, task)
                valid_bids.append({
                    "agent": agent_name,
                    "bid": bid,
                    "score": score,
                    "terms": bid["proposed_terms"]
                })
        
        if not valid_bids:
            return None
        
        # 최고 점수 입찰 선택
        return max(valid_bids, key=lambda x: x["score"])
    
    def calculate_bid_score(self, bid: Dict, task: Task) -> float:
        """입찰 점수 계산"""
        # 다양한 요소 고려
        time_score = 1 / (bid["estimated_time"] + 1)  # 빠를수록 높은 점수
        confidence_score = bid["confidence"]
        cost_score = 1 / (bid.get("resource_cost", 1) + 1)
        
        # 가중 평균
        weights = {"time": 0.3, "confidence": 0.5, "cost": 0.2}
        
        total_score = (
            weights["time"] * time_score +
            weights["confidence"] * confidence_score +
            weights["cost"] * cost_score
        )
        
        # 우선순위 보너스
        if task["priority"] > 8:
            total_score *= 1.2
        
        return total_score

class NegotiatingAgent(BaseAgent):
    """협상 가능한 에이전트"""
    
    def __init__(self, name: str, specialties: List[str]):
        super().__init__(name, f"Negotiating agent specialized in {specialties}")
        self.specialties = specialties
        self.current_workload = 0
        self.max_workload = 5
    
    def bid_for_task(self, task: Task, state: SupervisorState) -> Dict:
        """작업에 대한 입찰"""
        # 작업 분석
        task_analysis = self.analyze_task(task)
        
        # 수락 여부 결정
        willing_to_accept = (
            self.current_workload < self.max_workload and
            task_analysis["match_score"] > 0.5
        )
        
        if not willing_to_accept:
            return {
                "willing_to_accept": False,
                "reason": "Workload full or task mismatch"
            }
        
        # 입찰 조건 제안
        return {
            "willing_to_accept": True,
            "confidence": task_analysis["confidence"],
            "estimated_time": task_analysis["estimated_time"],
            "resource_cost": task_analysis["resource_cost"],
            "proposed_terms": {
                "deadline_flexibility": task_analysis["estimated_time"] * 1.2,
                "support_needed": task_analysis["dependencies"],
                "quality_commitment": task_analysis["quality_level"]
            }
        }
    
    def analyze_task(self, task: Task) -> Dict:
        """작업 분석 및 적합도 평가"""
        description = task["description"].lower()
        
        # 전문 분야와의 매칭도
        match_score = sum(
            1 for specialty in self.specialties
            if specialty.lower() in description
        ) / len(self.specialties)
        
        # 작업 복잡도에 따른 시간 추정
        complexity = task.get("estimated_complexity", 5)
        estimated_time = complexity * (2 - match_score)  # 전문성이 높을수록 빠름
        
        return {
            "match_score": match_score,
            "confidence": min(match_score + 0.3, 1.0),
            "estimated_time": estimated_time,
            "resource_cost": complexity / 2,
            "dependencies": self.identify_dependencies(task),
            "quality_level": "high" if match_score > 0.7 else "standard"
        }
```

## 8.5 실전 수퍼바이저 시스템

### 프로젝트 관리 수퍼바이저

```python
class ProjectManagementSupervisor:
    """실제 프로젝트 관리를 위한 종합 수퍼바이저"""
    
    def __init__(self):
        # 다양한 유형의 에이전트
        self.agents = {
            "requirements_analyst": RequirementsAnalyst(),
            "architect": SolutionArchitect(),
            "frontend_dev": FrontendDeveloper(),
            "backend_dev": BackendDeveloper(),
            "database_dev": DatabaseDeveloper(),
            "qa_engineer": QAEngineer(),
            "devops": DevOpsEngineer(),
            "tech_writer": TechnicalWriter()
        }
        
        # 수퍼바이저 설정
        self.learning_supervisor = LearningSupervisor(self.agents)
        self.negotiating_supervisor = NegotiatingSupervisor(self.agents)
        
        self.workflow = self._build_comprehensive_workflow()
    
    def _build_comprehensive_workflow(self) -> StateGraph:
        workflow = StateGraph(ProjectState)
        
        # 단계별 노드
        workflow.add_node("project_initiation", self.project_initiation)
        workflow.add_node("requirements_gathering", self.requirements_phase)
        workflow.add_node("design_phase", self.design_phase)
        workflow.add_node("development_sprint", self.development_sprint)
        workflow.add_node("testing_phase", self.testing_phase)
        workflow.add_node("deployment_phase", self.deployment_phase)
        workflow.add_node("project_closure", self.project_closure)
        
        # 수퍼바이저 노드
        workflow.add_node("supervisor_review", self.supervisor_review)
        workflow.add_node("risk_assessment", self.risk_assessment)
        workflow.add_node("resource_optimization", self.resource_optimization)
        
        # 플로우 설정
        workflow.set_entry_point("project_initiation")
        
        # 각 단계 후 수퍼바이저 리뷰
        phases = [
            "requirements_gathering", "design_phase", "development_sprint",
            "testing_phase", "deployment_phase"
        ]
        
        workflow.add_edge("project_initiation", "requirements_gathering")
        
        for i, phase in enumerate(phases):
            workflow.add_edge(phase, "supervisor_review")
            
            if i < len(phases) - 1:
                workflow.add_conditional_edges(
                    "supervisor_review",
                    lambda s: self.phase_transition_decision(s, phase),
                    {
                        "proceed": phases[i + 1],
                        "rework": phase,
                        "risk_assessment": "risk_assessment"
                    }
                )
        
        workflow.add_edge("deployment_phase", "project_closure")
        workflow.add_edge("project_closure", END)
        
        # 리스크 평가 후 복귀
        workflow.add_edge("risk_assessment", "resource_optimization")
        workflow.add_edge("resource_optimization", "supervisor_review")
        
        return workflow.compile()
    
    def project_initiation(self, state: ProjectState) -> Dict:
        """프로젝트 시작"""
        return {
            "project_status": "initiated",
            "phases_completed": [],
            "risks": [],
            "resources": self.initialize_resources(),
            "timeline": self.create_initial_timeline(state["requirements"])
        }
    
    def supervisor_review(self, state: ProjectState) -> Dict:
        """수퍼바이저 검토"""
        current_phase = state.get("current_phase")
        
        # 학습 수퍼바이저의 분석
        performance_analysis = self.learning_supervisor.analyze_performance(state)
        
        # 리스크 평가
        risks = self.assess_current_risks(state)
        
        # 리소스 상태 확인
        resource_status = self.check_resource_utilization(state)
        
        # 의사결정
        decision = self.make_phase_decision(
            performance_analysis,
            risks,
            resource_status
        )
        
        return {
            "supervisor_decision": decision,
            "identified_risks": risks,
            "performance_metrics": performance_analysis,
            "resource_recommendations": resource_status
        }
    
    def make_phase_decision(self, performance: Dict, risks: List, resources: Dict) -> str:
        """단계 전환 결정"""
        # 위험도 계산
        risk_level = sum(r["severity"] for r in risks) / len(risks) if risks else 0
        
        # 성능 점수
        performance_score = performance.get("overall_score", 0.5)
        
        # 리소스 가용성
        resource_availability = resources.get("availability", 1.0)
        
        # 종합 판단
        if risk_level > 0.7:
            return "risk_assessment"
        elif performance_score < 0.5:
            return "rework"
        elif resource_availability < 0.3:
            return "resource_optimization"
        else:
            return "proceed"
    
    def development_sprint(self, state: ProjectState) -> Dict:
        """개발 스프린트 실행"""
        sprint_tasks = state.get("sprint_tasks", [])
        
        # 협상 수퍼바이저를 통한 작업 할당
        assignments = {}
        for task in sprint_tasks:
            negotiation_result = self.negotiating_supervisor.negotiate_task_assignment(
                task, state
            )
            if negotiation_result["negotiation_result"]:
                assignments[task["id"]] = negotiation_result["negotiation_result"]
        
        # 스프린트 실행 시뮬레이션
        sprint_results = self.execute_sprint(assignments, state)
        
        # 학습 수퍼바이저에게 결과 피드백
        for task_id, result in sprint_results.items():
            task = next(t for t in sprint_tasks if t["id"] == task_id)
            agent = assignments[task_id]["agent"]
            success = result["status"] == "completed"
            
            self.learning_supervisor.learn_from_outcome(task, agent, success)
        
        return {
            "sprint_results": sprint_results,
            "velocity": self.calculate_velocity(sprint_results),
            "burndown_chart": self.generate_burndown_chart(sprint_results)
        }
    
    def risk_assessment(self, state: ProjectState) -> Dict:
        """리스크 평가 및 대응"""
        risks = state.get("identified_risks", [])
        
        # 리스크별 대응 전략
        mitigation_strategies = {}
        for risk in risks:
            strategy = self.develop_mitigation_strategy(risk, state)
            mitigation_strategies[risk["id"]] = strategy
        
        # 우선순위 지정
        prioritized_actions = self.prioritize_mitigation_actions(
            mitigation_strategies
        )
        
        return {
            "mitigation_strategies": mitigation_strategies,
            "priority_actions": prioritized_actions,
            "updated_timeline": self.adjust_timeline_for_risks(state, risks)
        }
    
    def resource_optimization(self, state: ProjectState) -> Dict:
        """리소스 최적화"""
        current_allocation = state.get("resource_allocation", {})
        performance_data = state.get("performance_metrics", {})
        
        # 재할당 제안
        optimization_plan = self.optimize_resource_allocation(
            current_allocation,
            performance_data
        )
        
        # 스킬 개발 계획
        training_plan = self.identify_skill_gaps_and_training(
            self.learning_supervisor.agent_skills
        )
        
        return {
            "optimized_allocation": optimization_plan,
            "training_recommendations": training_plan,
            "estimated_improvement": self.estimate_improvement(optimization_plan)
        }
    
    def project_closure(self, state: ProjectState) -> Dict:
        """프로젝트 종료"""
        # 최종 보고서 생성
        final_report = {
            "executive_summary": self.generate_executive_summary(state),
            "deliverables": state.get("completed_deliverables", []),
            "performance_metrics": self.calculate_final_metrics(state),
            "lessons_learned": self.extract_lessons_learned(state),
            "team_performance": self.learning_supervisor.generate_learning_report(),
            "recommendations": self.generate_recommendations(state)
        }
        
        return {
            "project_status": "completed",
            "final_report": final_report
        }
```

## 실습 과제

1. 실시간 모니터링 대시보드가 있는 수퍼바이저 구현
2. 예측 기반 작업 할당 수퍼바이저 개발
3. 다중 프로젝트 관리 수퍼바이저 시스템 구축
4. 자동 확장 가능한 에이전트 풀 관리 시스템
5. 수퍼바이저 성능 벤치마킹 시스템 개발

## 요약

- 수퍼바이저 패턴은 복잡한 멀티 에이전트 시스템의 중앙 조정자 역할
- 작업 할당, 진행 상황 모니터링, 리소스 최적화 담당
- 적응형 수퍼바이저는 상황에 따라 전략을 동적으로 조정
- 학습하는 수퍼바이저는 경험을 통해 더 나은 결정을 내림
- 협상 메커니즘을 통해 에이전트와 수퍼바이저 간 최적 합의 도출
- 실제 프로젝트 관리에 적용 가능한 종합적인 수퍼바이저 시스템 구축 가능

## 다음 장 예고

다음 장에서는 RAG(Retrieval-Augmented Generation) 시스템을 다루겠습니다. Naive RAG에서 시작하여 Modular RAG까지, 점진적으로 발전하는 RAG 시스템을 구축해보겠습니다.

---

[← 이전: Chapter 7](chapter07.md) | [다음: Chapter 9 →](chapter09.md)