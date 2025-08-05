# Human-in-the-Loop 패턴

## 개요

Human-in-the-Loop(HITL)는 AI 시스템의 의사결정 과정에 인간의 판단과 개입을 통합하는 패턴입니다. LangGraph에서는 이를 통해 더 안전하고 신뢰할 수 있는 AI 시스템을 구축할 수 있습니다.

## 왜 Human-in-the-Loop가 필요한가?

### 주요 이유

1. **중요한 의사결정**: 재무, 의료, 법률 등 중요한 결정에서 인간의 검토 필요
2. **품질 보증**: AI 출력의 정확성과 적절성 검증
3. **학습 개선**: 인간 피드백을 통한 시스템 개선
4. **규정 준수**: 특정 산업의 규제 요구사항 충족
5. **신뢰 구축**: 사용자와 시스템 간의 신뢰 관계 형성

## LangGraph에서 HITL 구현

### 기본 패턴

```python
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from typing import TypedDict, Literal, Annotated
import operator

class HITLState(TypedDict):
    messages: Annotated[list, operator.add]
    human_approval_required: bool
    approval_status: Literal["pending", "approved", "rejected"]
    human_feedback: str
    task_result: str

class HumanInTheLoopWorkflow:
    def __init__(self):
        self.workflow = StateGraph(HITLState)
        self.checkpointer = MemorySaver()
        self._setup_workflow()
    
    def _setup_workflow(self):
        # 노드 추가
        self.workflow.add_node("process_task", self.process_task)
        self.workflow.add_node("check_approval_needed", self.check_approval_needed)
        self.workflow.add_node("wait_for_human", self.wait_for_human)
        self.workflow.add_node("apply_feedback", self.apply_feedback)
        self.workflow.add_node("finalize", self.finalize)
        
        # 엣지 설정
        self.workflow.set_entry_point("process_task")
        self.workflow.add_edge("process_task", "check_approval_needed")
        
        # 조건부 엣지
        self.workflow.add_conditional_edges(
            "check_approval_needed",
            self.route_approval,
            {
                "needs_approval": "wait_for_human",
                "auto_approve": "finalize"
            }
        )
        
        self.workflow.add_conditional_edges(
            "wait_for_human",
            self.route_human_response,
            {
                "approved": "finalize",
                "rejected": "apply_feedback",
                "pending": "wait_for_human"
            }
        )
        
        self.workflow.add_edge("apply_feedback", "process_task")
        self.workflow.add_edge("finalize", END)
    
    async def process_task(self, state: HITLState) -> dict:
        """작업 처리"""
        # AI가 작업 수행
        task_result = await self.perform_ai_task(state)
        
        return {
            "task_result": task_result,
            "messages": [f"Task processed: {task_result}"]
        }
    
    async def check_approval_needed(self, state: HITLState) -> dict:
        """승인 필요 여부 확인"""
        # 승인이 필요한 조건 확인
        needs_approval = self.requires_human_approval(state["task_result"])
        
        return {
            "human_approval_required": needs_approval,
            "approval_status": "pending" if needs_approval else "approved"
        }
    
    async def wait_for_human(self, state: HITLState) -> dict:
        """인간 입력 대기"""
        # 실제 구현에서는 외부 시스템과 통합
        # 여기서는 시뮬레이션
        return state  # 상태 유지
    
    def route_approval(self, state: HITLState) -> str:
        """승인 라우팅"""
        if state["human_approval_required"]:
            return "needs_approval"
        return "auto_approve"
    
    def route_human_response(self, state: HITLState) -> str:
        """인간 응답 라우팅"""
        return state["approval_status"]
```

### 고급 HITL 패턴

```python
from datetime import datetime, timedelta
from typing import Optional, List, Dict
import asyncio

class AdvancedHITLSystem:
    """고급 Human-in-the-Loop 시스템"""
    
    def __init__(self):
        self.pending_approvals = {}
        self.approval_handlers = {}
        self.escalation_rules = {}
    
    async def request_human_approval(
        self,
        task_id: str,
        task_data: Dict,
        approval_type: str,
        timeout: Optional[timedelta] = None,
        escalation_chain: Optional[List[str]] = None
    ) -> Dict:
        """인간 승인 요청"""
        
        approval_request = {
            "id": task_id,
            "type": approval_type,
            "data": task_data,
            "requested_at": datetime.now(),
            "timeout": timeout,
            "escalation_chain": escalation_chain or [],
            "current_approver": escalation_chain[0] if escalation_chain else "default",
            "status": "pending"
        }
        
        self.pending_approvals[task_id] = approval_request
        
        # 비동기 승인 대기
        result = await self._wait_for_approval(task_id)
        
        return result
    
    async def _wait_for_approval(self, task_id: str) -> Dict:
        """승인 대기 (타임아웃 포함)"""
        request = self.pending_approvals[task_id]
        timeout = request["timeout"]
        
        if timeout:
            deadline = request["requested_at"] + timeout
            
            while datetime.now() < deadline:
                if request["status"] != "pending":
                    return request
                
                await asyncio.sleep(1)  # 1초마다 확인
            
            # 타임아웃 - 에스컬레이션
            return await self._escalate_approval(task_id)
        else:
            # 무한 대기
            while request["status"] == "pending":
                await asyncio.sleep(1)
            
            return request
    
    async def _escalate_approval(self, task_id: str) -> Dict:
        """승인 에스컬레이션"""
        request = self.pending_approvals[task_id]
        escalation_chain = request["escalation_chain"]
        current_index = escalation_chain.index(request["current_approver"])
        
        if current_index < len(escalation_chain) - 1:
            # 다음 승인자로 에스컬레이션
            next_approver = escalation_chain[current_index + 1]
            request["current_approver"] = next_approver
            request["escalated_at"] = datetime.now()
            
            # 알림 발송
            await self._notify_approver(next_approver, task_id)
            
            # 다시 대기
            return await self._wait_for_approval(task_id)
        else:
            # 에스컬레이션 체인 종료 - 자동 처리
            return await self._auto_resolve(task_id)
    
    def submit_approval_decision(
        self,
        task_id: str,
        decision: Literal["approved", "rejected"],
        feedback: Optional[str] = None,
        approver_id: str = None
    ):
        """승인 결정 제출"""
        if task_id not in self.pending_approvals:
            raise ValueError(f"No pending approval for task {task_id}")
        
        request = self.pending_approvals[task_id]
        request["status"] = decision
        request["feedback"] = feedback
        request["approver"] = approver_id
        request["decided_at"] = datetime.now()
        
        # 핸들러 실행
        if decision in self.approval_handlers:
            self.approval_handlers[decision](request)
```

### 대화형 HITL

```python
class InteractiveHITL:
    """대화형 Human-in-the-Loop"""
    
    def __init__(self, llm):
        self.llm = llm
        self.conversation_history = []
    
    async def interactive_refinement(
        self,
        initial_output: str,
        max_iterations: int = 3
    ) -> str:
        """대화형 출력 개선"""
        
        current_output = initial_output
        
        for iteration in range(max_iterations):
            # 사용자에게 현재 출력 제시
            print(f"\n--- Iteration {iteration + 1} ---")
            print(f"Current output:\n{current_output}\n")
            
            # 피드백 요청
            feedback = await self.get_human_feedback()
            
            if feedback.lower() in ["ok", "done", "approve"]:
                break
            
            # 피드백 기반 개선
            current_output = await self.refine_with_feedback(
                current_output,
                feedback
            )
            
            self.conversation_history.append({
                "iteration": iteration,
                "output": current_output,
                "feedback": feedback
            })
        
        return current_output
    
    async def refine_with_feedback(
        self,
        current_output: str,
        feedback: str
    ) -> str:
        """피드백 기반 개선"""
        
        prompt = f"""
        Current output:
        {current_output}
        
        Human feedback:
        {feedback}
        
        Please revise the output based on the feedback.
        Maintain the good parts and improve based on the suggestions.
        """
        
        response = await self.llm.ainvoke(prompt)
        return response.content
    
    async def get_human_feedback(self) -> str:
        """인간 피드백 획득"""
        # 실제 구현에서는 웹 인터페이스나 API를 통해
        return input("Please provide feedback (or 'ok' to approve): ")
```

### 일괄 승인 시스템

```python
class BatchApprovalSystem:
    """일괄 승인 시스템"""
    
    def __init__(self):
        self.approval_queue = []
        self.approval_policies = {}
    
    def add_approval_policy(
        self,
        policy_name: str,
        condition: Callable[[Dict], bool],
        auto_action: Literal["approve", "reject", "escalate"]
    ):
        """승인 정책 추가"""
        self.approval_policies[policy_name] = {
            "condition": condition,
            "action": auto_action
        }
    
    async def process_batch_approvals(
        self,
        items: List[Dict]
    ) -> Dict[str, List[Dict]]:
        """일괄 승인 처리"""
        
        results = {
            "auto_approved": [],
            "auto_rejected": [],
            "needs_human_review": [],
            "escalated": []
        }
        
        for item in items:
            action = self.evaluate_policies(item)
            
            if action == "approve":
                results["auto_approved"].append(item)
            elif action == "reject":
                results["auto_rejected"].append(item)
            elif action == "escalate":
                results["escalated"].append(item)
            else:
                results["needs_human_review"].append(item)
        
        # 인간 검토가 필요한 항목 처리
        if results["needs_human_review"]:
            human_decisions = await self.get_batch_human_decisions(
                results["needs_human_review"]
            )
            
            # 결과 통합
            for item, decision in human_decisions.items():
                if decision == "approved":
                    results["auto_approved"].append(item)
                else:
                    results["auto_rejected"].append(item)
        
        return results
    
    def evaluate_policies(self, item: Dict) -> Optional[str]:
        """정책 평가"""
        for policy_name, policy in self.approval_policies.items():
            if policy["condition"](item):
                return policy["action"]
        
        return None
```

## 실전 예제: 콘텐츠 모더레이션 시스템

```python
class ContentModerationSystem:
    """콘텐츠 모더레이션 시스템 with HITL"""
    
    def __init__(self, llm):
        self.llm = llm
        self.workflow = self._build_workflow()
        self.moderation_thresholds = {
            "violence": 0.8,
            "hate_speech": 0.7,
            "adult_content": 0.9,
            "misinformation": 0.6
        }
    
    def _build_workflow(self) -> StateGraph:
        workflow = StateGraph(ModerationState)
        
        # 노드 추가
        workflow.add_node("auto_moderate", self.auto_moderate)
        workflow.add_node("human_review", self.human_review)
        workflow.add_node("apply_decision", self.apply_decision)
        workflow.add_node("log_decision", self.log_decision)
        
        # 플로우 설정
        workflow.set_entry_point("auto_moderate")
        
        workflow.add_conditional_edges(
            "auto_moderate",
            self.route_moderation,
            {
                "auto_approve": "apply_decision",
                "auto_reject": "apply_decision",
                "human_review": "human_review"
            }
        )
        
        workflow.add_edge("human_review", "apply_decision")
        workflow.add_edge("apply_decision", "log_decision")
        workflow.add_edge("log_decision", END)
        
        return workflow.compile()
    
    async def auto_moderate(self, state: ModerationState) -> Dict:
        """자동 모더레이션"""
        content = state["content"]
        
        # AI 모더레이션 점수 계산
        scores = await self.calculate_moderation_scores(content)
        
        # 임계값 기반 결정
        max_score = max(scores.values())
        
        if max_score < 0.3:
            decision = "auto_approve"
        elif max_score > 0.9:
            decision = "auto_reject"
        else:
            decision = "needs_human_review"
        
        return {
            "moderation_scores": scores,
            "initial_decision": decision,
            "confidence": 1.0 - abs(max_score - 0.5) * 2
        }
    
    async def human_review(self, state: ModerationState) -> Dict:
        """인간 검토"""
        # 검토자에게 컨텍스트 제공
        review_context = {
            "content": state["content"],
            "ai_scores": state["moderation_scores"],
            "ai_reasoning": await self.generate_ai_reasoning(state),
            "similar_cases": await self.find_similar_cases(state)
        }
        
        # 인간 결정 대기
        human_decision = await self.get_human_decision(review_context)
        
        return {
            "final_decision": human_decision["decision"],
            "human_feedback": human_decision["feedback"],
            "reviewer_id": human_decision["reviewer_id"]
        }
    
    def route_moderation(self, state: ModerationState) -> str:
        """모더레이션 라우팅"""
        decision = state["initial_decision"]
        confidence = state["confidence"]
        
        # 신뢰도가 낮으면 인간 검토로
        if confidence < 0.7:
            return "human_review"
        
        if decision == "auto_approve":
            return "auto_approve"
        elif decision == "auto_reject":
            return "auto_reject"
        else:
            return "human_review"
```

## UI 통합 예제

```python
from fastapi import FastAPI, WebSocket
from typing import Dict, List
import json

app = FastAPI()

class HITLWebInterface:
    """HITL 웹 인터페이스"""
    
    def __init__(self, hitl_system: AdvancedHITLSystem):
        self.hitl_system = hitl_system
        self.active_connections: List[WebSocket] = []
    
    async def connect(self, websocket: WebSocket):
        """웹소켓 연결"""
        await websocket.accept()
        self.active_connections.append(websocket)
    
    async def disconnect(self, websocket: WebSocket):
        """웹소켓 연결 해제"""
        self.active_connections.remove(websocket)
    
    async def broadcast_approval_request(self, approval_request: Dict):
        """승인 요청 브로드캐스트"""
        message = {
            "type": "approval_request",
            "data": approval_request
        }
        
        for connection in self.active_connections:
            await connection.send_json(message)
    
    @app.websocket("/ws/approvals")
    async def websocket_endpoint(websocket: WebSocket):
        """웹소켓 엔드포인트"""
        await hitl_interface.connect(websocket)
        
        try:
            while True:
                # 클라이언트로부터 메시지 수신
                data = await websocket.receive_json()
                
                if data["type"] == "approval_decision":
                    # 승인 결정 처리
                    hitl_interface.hitl_system.submit_approval_decision(
                        task_id=data["task_id"],
                        decision=data["decision"],
                        feedback=data.get("feedback"),
                        approver_id=data["approver_id"]
                    )
                
                elif data["type"] == "get_pending":
                    # 대기 중인 승인 요청 조회
                    pending = hitl_interface.hitl_system.pending_approvals
                    await websocket.send_json({
                        "type": "pending_approvals",
                        "data": list(pending.values())
                    })
        
        except Exception as e:
            await hitl_interface.disconnect(websocket)

# React 컴포넌트 예제
"""
// ApprovalInterface.tsx
import React, { useState, useEffect } from 'react';
import { Card, Button, TextArea } from '@/components/ui';

const ApprovalInterface: React.FC = () => {
    const [pendingApprovals, setPendingApprovals] = useState([]);
    const [ws, setWs] = useState(null);
    
    useEffect(() => {
        const websocket = new WebSocket('ws://localhost:8000/ws/approvals');
        
        websocket.onmessage = (event) => {
            const message = JSON.parse(event.data);
            
            if (message.type === 'approval_request') {
                setPendingApprovals(prev => [...prev, message.data]);
            }
        };
        
        setWs(websocket);
        
        return () => websocket.close();
    }, []);
    
    const handleApproval = (taskId: string, decision: string, feedback: string) => {
        ws.send(JSON.stringify({
            type: 'approval_decision',
            task_id: taskId,
            decision: decision,
            feedback: feedback,
            approver_id: 'current_user_id'
        }));
        
        // UI 업데이트
        setPendingApprovals(prev => 
            prev.filter(approval => approval.id !== taskId)
        );
    };
    
    return (
        <div className="approval-interface">
            <h2>Pending Approvals</h2>
            {pendingApprovals.map(approval => (
                <ApprovalCard
                    key={approval.id}
                    approval={approval}
                    onApprove={(feedback) => handleApproval(approval.id, 'approved', feedback)}
                    onReject={(feedback) => handleApproval(approval.id, 'rejected', feedback)}
                />
            ))}
        </div>
    );
};
"""
```

## 모범 사례

### 1. 명확한 에스컬레이션 정책

```python
escalation_policy = {
    "levels": [
        {"role": "junior_reviewer", "timeout": timedelta(minutes=30)},
        {"role": "senior_reviewer", "timeout": timedelta(hours=2)},
        {"role": "manager", "timeout": timedelta(hours=4)},
        {"role": "auto_resolve", "timeout": None}
    ],
    "criteria": {
        "high_risk": ["manager"],
        "medium_risk": ["senior_reviewer", "manager"],
        "low_risk": ["junior_reviewer", "senior_reviewer"]
    }
}
```

### 2. 컨텍스트 제공

```python
def prepare_review_context(state: Dict) -> Dict:
    """검토를 위한 풍부한 컨텍스트 준비"""
    return {
        "task_summary": summarize_task(state),
        "ai_analysis": get_ai_analysis(state),
        "historical_decisions": get_similar_past_decisions(state),
        "risk_assessment": calculate_risk_score(state),
        "recommended_action": get_ai_recommendation(state),
        "additional_info": gather_relevant_info(state)
    }
```

### 3. 피드백 루프

```python
class FeedbackLoop:
    """피드백 루프 구현"""
    
    def __init__(self):
        self.feedback_history = []
    
    async def collect_feedback(self, decision: Dict) -> None:
        """피드백 수집"""
        feedback = {
            "decision_id": decision["id"],
            "outcome": await self.measure_outcome(decision),
            "accuracy": await self.evaluate_accuracy(decision),
            "timestamp": datetime.now()
        }
        
        self.feedback_history.append(feedback)
        
        # 학습 트리거
        if len(self.feedback_history) % 100 == 0:
            await self.trigger_model_update()
    
    async def trigger_model_update(self):
        """모델 업데이트 트리거"""
        # 피드백 기반 모델 개선
        pass
```

## 요약

- Human-in-the-Loop는 AI 시스템의 신뢰성과 정확성을 높이는 핵심 패턴
- LangGraph의 상태 관리와 체크포인트 기능으로 효과적인 HITL 구현 가능
- 에스컬레이션, 타임아웃, 일괄 처리 등 다양한 패턴 활용
- 웹 인터페이스 통합으로 실시간 인간 개입 가능
- 피드백 루프를 통한 지속적인 시스템 개선

---

[← 메인으로](../README.md)