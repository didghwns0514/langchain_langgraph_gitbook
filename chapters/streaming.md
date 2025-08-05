# 스트리밍과 실시간 처리

## 개요

스트리밍은 LangChain과 LangGraph에서 대규모 데이터나 실시간 응답이 필요한 경우 필수적인 기능입니다. 전체 결과를 기다리지 않고 부분적인 결과를 즉시 사용자에게 제공할 수 있습니다.

## 스트리밍의 장점

1. **향상된 사용자 경험**: 즉각적인 피드백 제공
2. **메모리 효율성**: 전체 결과를 메모리에 저장하지 않음
3. **실시간 처리**: 데이터가 생성되는 즉시 처리
4. **중단 가능성**: 필요시 처리 중단 가능
5. **진행 상황 표시**: 실시간 진행률 확인

## LangChain에서의 스트리밍

### 기본 스트리밍

```python
from langchain_openai import ChatOpenAI
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler

# 스트리밍 콜백 핸들러와 함께 LLM 초기화
llm = ChatOpenAI(
    streaming=True,
    callbacks=[StreamingStdOutCallbackHandler()],
    temperature=0.7
)

# 동기 스트리밍
for chunk in llm.stream("한국의 전통 음식에 대해 설명해주세요."):
    print(chunk.content, end="", flush=True)

# 비동기 스트리밍
async def async_streaming():
    async for chunk in llm.astream("인공지능의 미래는 어떻게 될까요?"):
        print(chunk.content, end="", flush=True)
```

### 커스텀 스트리밍 핸들러

```python
from langchain.callbacks.base import AsyncCallbackHandler
from typing import Any, Dict, List, Optional
import asyncio

class CustomStreamingHandler(AsyncCallbackHandler):
    """커스텀 스트리밍 핸들러"""
    
    def __init__(self):
        self.tokens = []
        self.stream_queue = asyncio.Queue()
    
    async def on_llm_new_token(
        self,
        token: str,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any
    ) -> None:
        """새 토큰이 생성될 때마다 호출"""
        self.tokens.append(token)
        await self.stream_queue.put(token)
    
    async def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any
    ) -> None:
        """LLM 실행 종료시 호출"""
        await self.stream_queue.put(None)  # 종료 신호
    
    async def get_tokens(self):
        """토큰 스트림 가져오기"""
        while True:
            token = await self.stream_queue.get()
            if token is None:
                break
            yield token

# 사용 예제
async def use_custom_handler():
    handler = CustomStreamingHandler()
    llm = ChatOpenAI(streaming=True, callbacks=[handler])
    
    # 비동기 태스크로 LLM 실행
    task = asyncio.create_task(
        llm.ainvoke("파이썬 프로그래밍의 장점은?")
    )
    
    # 토큰 스트리밍
    async for token in handler.get_tokens():
        print(token, end="", flush=True)
    
    # 작업 완료 대기
    await task
```

### 체인에서의 스트리밍

```python
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate

# 스트리밍을 지원하는 체인
class StreamingChain:
    def __init__(self, llm, prompt):
        self.llm = llm
        self.prompt = prompt
    
    async def astream(self, inputs: Dict[str, Any]):
        """체인 스트리밍 실행"""
        # 프롬프트 포맷팅
        formatted_prompt = self.prompt.format(**inputs)
        
        # LLM 스트리밍
        async for chunk in self.llm.astream(formatted_prompt):
            yield {
                "type": "token",
                "content": chunk.content
            }
        
        # 완료 신호
        yield {"type": "end", "content": ""}

# 사용 예제
prompt = PromptTemplate(
    input_variables=["topic"],
    template="주제 '{topic}'에 대해 자세히 설명해주세요."
)

streaming_chain = StreamingChain(
    llm=ChatOpenAI(streaming=True),
    prompt=prompt
)

async def run_streaming_chain():
    async for output in streaming_chain.astream({"topic": "블록체인"}):
        if output["type"] == "token":
            print(output["content"], end="", flush=True)
```

## LangGraph에서의 스트리밍

### 상태 스트리밍

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated, List
import operator

class StreamingState(TypedDict):
    messages: Annotated[List[str], operator.add]
    current_token: str
    processing_stage: str
    total_tokens: int

class StreamingWorkflow:
    def __init__(self, llm):
        self.llm = llm
        self.workflow = self._build_workflow()
    
    def _build_workflow(self) -> StateGraph:
        workflow = StateGraph(StreamingState)
        
        # 노드 추가
        workflow.add_node("process", self.process_stream)
        workflow.add_node("transform", self.transform_stream)
        workflow.add_node("output", self.output_stream)
        
        # 엣지 설정
        workflow.set_entry_point("process")
        workflow.add_edge("process", "transform")
        workflow.add_edge("transform", "output")
        workflow.add_edge("output", END)
        
        return workflow.compile()
    
    async def process_stream(self, state: StreamingState):
        """스트리밍 처리 노드"""
        messages = []
        total_tokens = 0
        
        async for chunk in self.llm.astream(state.get("prompt", "")):
            messages.append(chunk.content)
            total_tokens += 1
            
            # 중간 상태 yield
            yield {
                "messages": [chunk.content],
                "current_token": chunk.content,
                "processing_stage": "generating",
                "total_tokens": total_tokens
            }
    
    async def stream(self, initial_state: Dict):
        """워크플로우 스트리밍 실행"""
        async for chunk in self.workflow.astream(initial_state):
            yield chunk

# 사용 예제
async def use_streaming_workflow():
    workflow = StreamingWorkflow(ChatOpenAI(streaming=True))
    
    async for state_update in workflow.stream({"prompt": "AI의 발전 과정"}):
        print(f"Stage: {state_update.get('processing_stage')}")
        print(f"Token: {state_update.get('current_token')}", end="")
```

### 이벤트 기반 스트리밍

```python
from typing import AsyncIterator, Dict, Any
import asyncio
from dataclasses import dataclass
from enum import Enum

class EventType(Enum):
    NODE_START = "node_start"
    NODE_END = "node_end"
    TOKEN = "token"
    ERROR = "error"
    PROGRESS = "progress"

@dataclass
class StreamEvent:
    type: EventType
    node: str
    data: Any
    timestamp: float

class EventStreamingWorkflow:
    """이벤트 기반 스트리밍 워크플로우"""
    
    def __init__(self):
        self.event_queue = asyncio.Queue()
        self.workflow = self._build_workflow()
    
    async def emit_event(self, event: StreamEvent):
        """이벤트 발생"""
        await self.event_queue.put(event)
    
    async def process_with_events(self, state: Dict) -> Dict:
        """이벤트와 함께 처리"""
        import time
        
        # 노드 시작 이벤트
        await self.emit_event(StreamEvent(
            type=EventType.NODE_START,
            node="process",
            data={"state": state},
            timestamp=time.time()
        ))
        
        # 처리 중 토큰 스트리밍
        tokens = []
        async for i, token in enumerate(self._generate_tokens()):
            tokens.append(token)
            
            await self.emit_event(StreamEvent(
                type=EventType.TOKEN,
                node="process",
                data={"token": token, "index": i},
                timestamp=time.time()
            ))
            
            # 진행률 이벤트
            if i % 10 == 0:
                await self.emit_event(StreamEvent(
                    type=EventType.PROGRESS,
                    node="process",
                    data={"progress": i / 100},
                    timestamp=time.time()
                ))
        
        # 노드 종료 이벤트
        await self.emit_event(StreamEvent(
            type=EventType.NODE_END,
            node="process",
            data={"result": "".join(tokens)},
            timestamp=time.time()
        ))
        
        return {"result": "".join(tokens)}
    
    async def event_stream(self) -> AsyncIterator[StreamEvent]:
        """이벤트 스트림"""
        while True:
            event = await self.event_queue.get()
            if event is None:  # 종료 신호
                break
            yield event
```

### 병렬 스트리밍

```python
class ParallelStreamingWorkflow:
    """병렬 스트리밍 워크플로우"""
    
    def __init__(self, llms: List[ChatOpenAI]):
        self.llms = llms
    
    async def parallel_stream(
        self,
        prompts: List[str]
    ) -> AsyncIterator[Dict[str, Any]]:
        """여러 LLM을 병렬로 스트리밍"""
        
        # 각 LLM에 대한 스트림 생성
        streams = [
            self._create_labeled_stream(llm, prompt, f"llm_{i}")
            for i, (llm, prompt) in enumerate(zip(self.llms, prompts))
        ]
        
        # 병렬 스트림 병합
        async for item in self._merge_streams(streams):
            yield item
    
    async def _create_labeled_stream(
        self,
        llm: ChatOpenAI,
        prompt: str,
        label: str
    ) -> AsyncIterator[Dict]:
        """라벨이 붙은 스트림 생성"""
        async for chunk in llm.astream(prompt):
            yield {
                "source": label,
                "content": chunk.content,
                "timestamp": asyncio.get_event_loop().time()
            }
    
    async def _merge_streams(
        self,
        streams: List[AsyncIterator]
    ) -> AsyncIterator[Dict]:
        """여러 스트림 병합"""
        queue = asyncio.Queue()
        
        async def consume_stream(stream, queue):
            async for item in stream:
                await queue.put(item)
            await queue.put(None)  # 스트림 종료 신호
        
        # 모든 스트림을 비동기 태스크로 실행
        tasks = [
            asyncio.create_task(consume_stream(stream, queue))
            for stream in streams
        ]
        
        # 큐에서 아이템 읽기
        finished_streams = 0
        while finished_streams < len(streams):
            item = await queue.get()
            if item is None:
                finished_streams += 1
            else:
                yield item
        
        # 모든 태스크 완료 대기
        await asyncio.gather(*tasks)
```

## 고급 스트리밍 패턴

### 버퍼링과 배치 처리

```python
class BufferedStreaming:
    """버퍼링된 스트리밍"""
    
    def __init__(self, buffer_size: int = 10, flush_interval: float = 1.0):
        self.buffer_size = buffer_size
        self.flush_interval = flush_interval
        self.buffer = []
        self.last_flush = asyncio.get_event_loop().time()
    
    async def buffered_stream(
        self,
        source_stream: AsyncIterator[str]
    ) -> AsyncIterator[List[str]]:
        """버퍼링된 스트림 생성"""
        
        async for item in source_stream:
            self.buffer.append(item)
            
            # 버퍼가 가득 차거나 시간이 지나면 플러시
            current_time = asyncio.get_event_loop().time()
            should_flush = (
                len(self.buffer) >= self.buffer_size or
                current_time - self.last_flush >= self.flush_interval
            )
            
            if should_flush and self.buffer:
                yield self.buffer.copy()
                self.buffer.clear()
                self.last_flush = current_time
        
        # 남은 버퍼 플러시
        if self.buffer:
            yield self.buffer
```

### 변환 스트리밍

```python
class TransformStreaming:
    """변환 스트리밍"""
    
    async def transform_stream(
        self,
        source_stream: AsyncIterator[str],
        transformers: List[Callable[[str], str]]
    ) -> AsyncIterator[str]:
        """스트림 변환 파이프라인"""
        
        async for item in source_stream:
            # 모든 변환기 적용
            transformed = item
            for transformer in transformers:
                transformed = transformer(transformed)
            
            yield transformed
    
    async def filter_stream(
        self,
        source_stream: AsyncIterator[str],
        predicate: Callable[[str], bool]
    ) -> AsyncIterator[str]:
        """스트림 필터링"""
        
        async for item in source_stream:
            if predicate(item):
                yield item
    
    async def aggregate_stream(
        self,
        source_stream: AsyncIterator[str],
        window_size: int
    ) -> AsyncIterator[Dict[str, Any]]:
        """스트림 집계"""
        
        window = []
        
        async for item in source_stream:
            window.append(item)
            
            if len(window) >= window_size:
                # 윈도우 집계
                yield {
                    "window": window.copy(),
                    "aggregated": "".join(window),
                    "count": len(window)
                }
                
                # 슬라이딩 윈도우
                window.pop(0)
```

### 에러 처리와 복구

```python
class ResilientStreaming:
    """복원력 있는 스트리밍"""
    
    def __init__(self, max_retries: int = 3):
        self.max_retries = max_retries
    
    async def resilient_stream(
        self,
        source_factory: Callable[[], AsyncIterator[str]]
    ) -> AsyncIterator[str]:
        """에러 복구가 가능한 스트림"""
        
        retry_count = 0
        last_successful_index = 0
        
        while retry_count < self.max_retries:
            try:
                # 새 스트림 생성
                stream = source_factory()
                current_index = 0
                
                async for item in stream:
                    # 이미 처리한 항목은 건너뛰기
                    if current_index < last_successful_index:
                        current_index += 1
                        continue
                    
                    yield item
                    current_index += 1
                    last_successful_index = current_index
                
                # 성공적으로 완료
                break
                
            except Exception as e:
                retry_count += 1
                
                if retry_count >= self.max_retries:
                    raise e
                
                # 재시도 전 대기
                await asyncio.sleep(2 ** retry_count)
```

## 실시간 대시보드 예제

```python
from fastapi import FastAPI, WebSocket
from typing import Dict, List
import json

app = FastAPI()

class RealtimeDashboard:
    """실시간 대시보드"""
    
    def __init__(self):
        self.active_connections: List[WebSocket] = []
        self.streaming_workflow = None
    
    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
    
    async def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)
    
    async def broadcast(self, message: Dict):
        """모든 연결에 메시지 브로드캐스트"""
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except:
                # 연결 오류시 제거
                await self.disconnect(connection)
    
    @app.websocket("/ws/stream")
    async def websocket_endpoint(websocket: WebSocket):
        dashboard = RealtimeDashboard()
        await dashboard.connect(websocket)
        
        try:
            while True:
                # 클라이언트 요청 대기
                data = await websocket.receive_json()
                
                if data["action"] == "start_stream":
                    # 스트리밍 시작
                    await dashboard.start_streaming(data["params"])
                
        except Exception as e:
            await dashboard.disconnect(websocket)
    
    async def start_streaming(self, params: Dict):
        """스트리밍 시작"""
        llm = ChatOpenAI(streaming=True)
        
        # 토큰 카운터
        token_count = 0
        start_time = asyncio.get_event_loop().time()
        
        async for chunk in llm.astream(params["prompt"]):
            token_count += 1
            current_time = asyncio.get_event_loop().time()
            
            # 실시간 메트릭
            metrics = {
                "type": "stream_update",
                "data": {
                    "token": chunk.content,
                    "token_count": token_count,
                    "elapsed_time": current_time - start_time,
                    "tokens_per_second": token_count / (current_time - start_time)
                }
            }
            
            await self.broadcast(metrics)
        
        # 완료 메시지
        await self.broadcast({
            "type": "stream_complete",
            "data": {
                "total_tokens": token_count,
                "total_time": asyncio.get_event_loop().time() - start_time
            }
        })

# React 컴포넌트 예제
"""
// StreamingDashboard.tsx
import React, { useState, useEffect } from 'react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid } from 'recharts';

const StreamingDashboard: React.FC = () => {
    const [tokens, setTokens] = useState<string[]>([]);
    const [metrics, setMetrics] = useState<any[]>([]);
    const [isStreaming, setIsStreaming] = useState(false);
    
    useEffect(() => {
        const ws = new WebSocket('ws://localhost:8000/ws/stream');
        
        ws.onmessage = (event) => {
            const message = JSON.parse(event.data);
            
            if (message.type === 'stream_update') {
                setTokens(prev => [...prev, message.data.token]);
                setMetrics(prev => [...prev, {
                    time: message.data.elapsed_time,
                    tps: message.data.tokens_per_second
                }]);
            } else if (message.type === 'stream_complete') {
                setIsStreaming(false);
            }
        };
        
        return () => ws.close();
    }, []);
    
    const startStreaming = () => {
        setTokens([]);
        setMetrics([]);
        setIsStreaming(true);
        
        ws.send(JSON.stringify({
            action: 'start_stream',
            params: { prompt: 'Tell me about AI' }
        }));
    };
    
    return (
        <div className="streaming-dashboard">
            <button onClick={startStreaming} disabled={isStreaming}>
                Start Streaming
            </button>
            
            <div className="output">
                {tokens.join('')}
            </div>
            
            <LineChart width={600} height={300} data={metrics}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="time" />
                <YAxis />
                <Line type="monotone" dataKey="tps" stroke="#8884d8" />
            </LineChart>
        </div>
    );
};
"""
```

## 스트리밍 최적화

### 백프레셔 관리

```python
class BackpressureManager:
    """백프레셔 관리"""
    
    def __init__(self, max_buffer_size: int = 100):
        self.max_buffer_size = max_buffer_size
        self.buffer = asyncio.Queue(maxsize=max_buffer_size)
        self.pressure_high = False
    
    async def controlled_stream(
        self,
        source_stream: AsyncIterator[str]
    ) -> AsyncIterator[str]:
        """백프레셔가 제어된 스트림"""
        
        async def producer():
            async for item in source_stream:
                # 버퍼가 가득 차면 대기
                await self.buffer.put(item)
                
                # 압력 상태 업데이트
                self.pressure_high = self.buffer.qsize() > self.max_buffer_size * 0.8
                
                if self.pressure_high:
                    # 생산 속도 조절
                    await asyncio.sleep(0.1)
        
        # 생산자 시작
        producer_task = asyncio.create_task(producer())
        
        # 소비자
        try:
            while True:
                try:
                    item = await asyncio.wait_for(
                        self.buffer.get(),
                        timeout=1.0
                    )
                    yield item
                except asyncio.TimeoutError:
                    # 생산자가 완료되었는지 확인
                    if producer_task.done():
                        break
        finally:
            producer_task.cancel()
```

### 압축 스트리밍

```python
class CompressedStreaming:
    """압축된 스트리밍"""
    
    async def compress_stream(
        self,
        source_stream: AsyncIterator[str],
        compression_ratio: float = 0.5
    ) -> AsyncIterator[str]:
        """스트림 압축"""
        
        accumulated = []
        target_size = int(100 * compression_ratio)
        
        async for token in source_stream:
            accumulated.append(token)
            
            if len(accumulated) >= 100:
                # 요약 생성
                summary = await self.summarize_tokens(accumulated)
                yield summary
                
                # 일부 유지 (오버랩)
                accumulated = accumulated[-20:]
    
    async def summarize_tokens(self, tokens: List[str]) -> str:
        """토큰 요약"""
        text = "".join(tokens)
        # 실제로는 LLM을 사용하여 요약
        return f"[요약: {len(tokens)} 토큰]"
```

## 모범 사례

### 1. 적절한 버퍼 크기 설정

```python
# 사용 사례에 맞는 버퍼 크기
BUFFER_SIZES = {
    "real_time_chat": 1,      # 즉시 전송
    "document_generation": 10, # 문장 단위
    "batch_processing": 100,   # 대량 처리
    "analytics": 1000         # 분석용
}
```

### 2. 에러 처리

```python
async def safe_streaming(stream):
    """안전한 스트리밍"""
    try:
        async for item in stream:
            yield {"status": "ok", "data": item}
    except Exception as e:
        yield {"status": "error", "error": str(e)}
    finally:
        yield {"status": "complete"}
```

### 3. 메트릭 수집

```python
class StreamingMetrics:
    """스트리밍 메트릭"""
    
    def __init__(self):
        self.total_tokens = 0
        self.start_time = None
        self.end_time = None
    
    def get_metrics(self):
        duration = (self.end_time or time.time()) - self.start_time
        return {
            "total_tokens": self.total_tokens,
            "duration": duration,
            "tokens_per_second": self.total_tokens / duration if duration > 0 else 0
        }
```

## 요약

- 스트리밍은 실시간 응답과 메모리 효율성을 제공
- LangChain과 LangGraph 모두 강력한 스트리밍 기능 지원
- 커스텀 핸들러로 스트리밍 동작 제어 가능
- 병렬 스트리밍과 변환으로 복잡한 워크플로우 구현
- 백프레셔 관리와 에러 처리로 안정적인 스트리밍 보장

---

[← 메인으로](../README.md)