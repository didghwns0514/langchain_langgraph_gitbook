# Chapter 6: 메모리와 대화 관리

## 학습 목표

이 장을 마치면 다음을 할 수 있게 됩니다:
- LangChain의 다양한 메모리 타입 활용하기
- LangGraph에서 대화 상태 관리하기
- 체크포인트와 지속성 구현하기
- 컨텍스트 윈도우 최적화하기

## 6.1 메모리의 중요성

### 왜 메모리가 필요한가?

```python
# 메모리 없이는...
def chat_without_memory(user_input: str):
    response = llm.invoke(user_input)
    return response  # 이전 대화 내용을 모름

# 메모리가 있으면...
from langchain.memory import ConversationBufferMemory

memory = ConversationBufferMemory()

def chat_with_memory(user_input: str):
    # 이전 대화 내용 포함
    context = memory.load_memory_variables({})
    full_prompt = f"{context}\nUser: {user_input}"
    
    response = llm.invoke(full_prompt)
    
    # 대화 저장
    memory.save_context({"input": user_input}, {"output": response})
    
    return response
```

## 6.2 LangChain 메모리 타입

### ConversationBufferMemory

```python
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain

# 가장 기본적인 메모리 - 모든 대화 저장
memory = ConversationBufferMemory()

# 체인과 연결
conversation = ConversationChain(
    llm=llm,
    memory=memory,
    verbose=True
)

# 대화 시작
conversation.predict(input="안녕하세요! 저는 홍길동입니다.")
conversation.predict(input="제 이름이 뭐라고 했죠?")
# 출력: "당신의 이름은 홍길동이라고 하셨습니다."

# 메모리 내용 확인
print(memory.buffer)
```

### ConversationSummaryMemory

```python
from langchain.memory import ConversationSummaryMemory

# 대화를 요약하여 저장 - 긴 대화에 효율적
summary_memory = ConversationSummaryMemory(llm=llm)

conversation = ConversationChain(
    llm=llm,
    memory=summary_memory,
    verbose=True
)

# 긴 대화 진행
for i in range(10):
    conversation.predict(input=f"이것은 {i}번째 메시지입니다. 다양한 주제에 대해 이야기하고 있습니다.")

# 요약된 내용 확인
print(summary_memory.buffer)
```

### ConversationBufferWindowMemory

```python
from langchain.memory import ConversationBufferWindowMemory

# 최근 N개의 대화만 유지
window_memory = ConversationBufferWindowMemory(k=3)  # 최근 3개 대화만

conversation = ConversationChain(
    llm=llm,
    memory=window_memory
)

# 여러 대화 진행
messages = ["첫 번째", "두 번째", "세 번째", "네 번째", "다섯 번째"]
for msg in messages:
    conversation.predict(input=f"{msg} 메시지입니다")

# 최근 3개만 기억
print(window_memory.buffer)
```

### ConversationTokenBufferMemory

```python
from langchain.memory import ConversationTokenBufferMemory

# 토큰 수로 메모리 제한
token_memory = ConversationTokenBufferMemory(
    llm=llm,
    max_token_limit=1000  # 최대 1000 토큰
)

# 토큰 수 확인하며 대화
def chat_with_token_limit(message: str):
    response = conversation.predict(input=message)
    
    # 현재 토큰 수 확인
    from tiktoken import encoding_for_model
    enc = encoding_for_model("gpt-3.5-turbo")
    current_tokens = len(enc.encode(token_memory.buffer))
    
    print(f"현재 메모리 토큰 수: {current_tokens}")
    return response
```

### ConversationEntityMemory

```python
from langchain.memory import ConversationEntityMemory

# 엔티티 정보를 추적
entity_memory = ConversationEntityMemory(llm=llm)

conversation = ConversationChain(
    llm=llm,
    memory=entity_memory,
    verbose=True
)

# 엔티티가 포함된 대화
conversation.predict(input="저는 서울에 살고 있는 개발자 김철수입니다.")
conversation.predict(input="저는 Python과 JavaScript를 주로 사용합니다.")
conversation.predict(input="김철수가 사용하는 언어는 무엇인가요?")

# 추적된 엔티티 확인
print(entity_memory.entity_store.store)
```

## 6.3 LangGraph에서의 메모리 구현

### 대화 상태 관리

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated, List
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
import operator

class ConversationState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]
    summary: str
    entities: dict
    turn_count: int
    
def conversation_node(state: ConversationState):
    """대화 처리 노드"""
    messages = state["messages"]
    
    # 메시지 수가 많으면 요약
    if len(messages) > 10:
        # 오래된 메시지 요약
        old_messages = messages[:-5]
        recent_messages = messages[-5:]
        
        summary_prompt = f"Summarize this conversation: {old_messages}"
        new_summary = llm.invoke(summary_prompt).content
        
        return {
            "messages": recent_messages,
            "summary": new_summary,
            "turn_count": state["turn_count"] + 1
        }
    
    # 일반 응답
    response = llm.invoke(messages)
    
    return {
        "messages": [response],
        "turn_count": state["turn_count"] + 1
    }
```

### 체크포인트를 활용한 대화 저장

```python
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

# 메모리 체크포인터 (개발용)
memory_checkpointer = MemorySaver()

# SQLite 체크포인터 (영구 저장)
sqlite_checkpointer = SqliteSaver.from_conn_string("conversations.db")

# 그래프에 체크포인터 연결
app = workflow.compile(checkpointer=sqlite_checkpointer)

# 대화 시작
thread_config = {"configurable": {"thread_id": "user_123"}}

# 첫 번째 메시지
result1 = app.invoke(
    {"messages": [HumanMessage(content="안녕하세요!")]},
    config=thread_config
)

# 두 번째 메시지 (이전 대화 기억)
result2 = app.invoke(
    {"messages": [HumanMessage(content="제가 처음에 뭐라고 인사했죠?")]},
    config=thread_config
)

# 대화 히스토리 조회
history = app.get_state(thread_config)
print(history.values["messages"])
```

### 멀티 세션 관리

```python
class MultiSessionState(TypedDict):
    sessions: Dict[str, List[BaseMessage]]
    active_session: str
    session_metadata: Dict[str, dict]

def session_manager_node(state: MultiSessionState):
    """세션 관리 노드"""
    active = state["active_session"]
    sessions = state.get("sessions", {})
    
    # 현재 세션의 메시지
    current_messages = sessions.get(active, [])
    
    if not current_messages:
        # 새 세션 시작
        return {
            "sessions": {active: [AIMessage(content="새 세션을 시작합니다.")]},
            "session_metadata": {
                active: {
                    "created_at": datetime.now().isoformat(),
                    "message_count": 1
                }
            }
        }
    
    # 기존 세션 계속
    response = llm.invoke(current_messages)
    
    updated_sessions = sessions.copy()
    updated_sessions[active] = current_messages + [response]
    
    return {"sessions": updated_sessions}

def switch_session_node(state: MultiSessionState):
    """세션 전환 노드"""
    # 다른 세션으로 전환 로직
    available_sessions = list(state.get("sessions", {}).keys())
    
    if len(available_sessions) > 1:
        current_idx = available_sessions.index(state["active_session"])
        next_idx = (current_idx + 1) % len(available_sessions)
        
        return {"active_session": available_sessions[next_idx]}
    
    return state
```

## 6.4 컨텍스트 윈도우 최적화

### 동적 컨텍스트 관리

```python
from typing import List
import tiktoken

class ContextManager:
    def __init__(self, max_tokens: int = 3000):
        self.max_tokens = max_tokens
        self.encoder = tiktoken.encoding_for_model("gpt-3.5-turbo")
    
    def count_tokens(self, text: str) -> int:
        """텍스트의 토큰 수 계산"""
        return len(self.encoder.encode(text))
    
    def optimize_context(self, messages: List[BaseMessage]) -> List[BaseMessage]:
        """컨텍스트 최적화"""
        total_tokens = 0
        optimized_messages = []
        
        # 최신 메시지부터 역순으로 처리
        for message in reversed(messages):
            msg_tokens = self.count_tokens(message.content)
            
            if total_tokens + msg_tokens > self.max_tokens:
                # 토큰 한계 도달
                if optimized_messages:
                    # 남은 메시지들을 요약
                    remaining = messages[:len(messages) - len(optimized_messages)]
                    summary = self.summarize_messages(remaining)
                    optimized_messages.insert(0, summary)
                break
            
            optimized_messages.insert(0, message)
            total_tokens += msg_tokens
        
        return optimized_messages
    
    def summarize_messages(self, messages: List[BaseMessage]) -> AIMessage:
        """메시지 요약"""
        content = "\n".join([f"{msg.type}: {msg.content}" for msg in messages])
        
        summary_prompt = f"Summarize this conversation concisely:\n{content}"
        summary = llm.invoke(summary_prompt).content
        
        return AIMessage(content=f"[Summary of previous conversation]: {summary}")

# 사용 예제
context_manager = ContextManager(max_tokens=2000)

class OptimizedConversationState(TypedDict):
    raw_messages: Annotated[List[BaseMessage], operator.add]
    optimized_messages: List[BaseMessage]
    token_count: int

def optimize_context_node(state: OptimizedConversationState):
    """컨텍스트 최적화 노드"""
    raw = state["raw_messages"]
    
    # 컨텍스트 최적화
    optimized = context_manager.optimize_context(raw)
    token_count = sum(context_manager.count_tokens(msg.content) for msg in optimized)
    
    return {
        "optimized_messages": optimized,
        "token_count": token_count
    }
```

### 선택적 메모리 로딩

```python
class SelectiveMemoryState(TypedDict):
    query: str
    all_memories: List[dict]
    relevant_memories: List[dict]
    response: str

def memory_retrieval_node(state: SelectiveMemoryState):
    """관련 메모리만 선택적으로 로드"""
    query = state["query"]
    all_memories = state.get("all_memories", [])
    
    # 임베딩을 사용한 유사도 검색
    from langchain.embeddings import OpenAIEmbeddings
    embeddings = OpenAIEmbeddings()
    
    query_embedding = embeddings.embed_query(query)
    
    # 각 메모리와의 유사도 계산
    scored_memories = []
    for memory in all_memories:
        memory_embedding = embeddings.embed_query(memory["content"])
        similarity = cosine_similarity(query_embedding, memory_embedding)
        scored_memories.append((similarity, memory))
    
    # 상위 k개 선택
    k = 5
    relevant = sorted(scored_memories, key=lambda x: x[0], reverse=True)[:k]
    relevant_memories = [mem for _, mem in relevant]
    
    return {"relevant_memories": relevant_memories}

def response_generation_node(state: SelectiveMemoryState):
    """선택된 메모리를 기반으로 응답 생성"""
    query = state["query"]
    memories = state["relevant_memories"]
    
    # 컨텍스트 구성
    context = "\n".join([
        f"[{mem['timestamp']}] {mem['content']}" 
        for mem in memories
    ])
    
    prompt = f"""
    Based on the following conversation history:
    {context}
    
    Answer the question: {query}
    """
    
    response = llm.invoke(prompt).content
    
    return {"response": response}
```

## 6.5 고급 메모리 패턴

### 계층적 메모리 구조

```python
class HierarchicalMemory:
    """계층적 메모리 시스템"""
    
    def __init__(self):
        self.short_term = []  # 최근 대화
        self.long_term = {}   # 요약된 장기 기억
        self.episodic = []    # 중요한 에피소드
        
    def add_to_short_term(self, message: BaseMessage):
        """단기 메모리에 추가"""
        self.short_term.append({
            "content": message.content,
            "timestamp": datetime.now(),
            "importance": self.calculate_importance(message)
        })
        
        # 단기 메모리가 가득 차면 장기 메모리로 이동
        if len(self.short_term) > 50:
            self.consolidate_memories()
    
    def consolidate_memories(self):
        """단기 메모리를 장기 메모리로 통합"""
        # 주제별로 그룹화
        topics = self.extract_topics(self.short_term)
        
        for topic, messages in topics.items():
            # 주제별 요약
            summary = self.summarize_topic(messages)
            
            if topic not in self.long_term:
                self.long_term[topic] = []
            
            self.long_term[topic].append({
                "summary": summary,
                "message_count": len(messages),
                "date_range": (messages[0]["timestamp"], messages[-1]["timestamp"])
            })
        
        # 중요한 메시지는 에피소드 메모리로
        important = [m for m in self.short_term if m["importance"] > 0.8]
        self.episodic.extend(important)
        
        # 단기 메모리 초기화
        self.short_term = []
    
    def retrieve_relevant_memories(self, query: str) -> List[dict]:
        """쿼리와 관련된 메모리 검색"""
        relevant = []
        
        # 단기 메모리에서 검색
        for memory in self.short_term:
            if self.is_relevant(memory["content"], query):
                relevant.append(memory)
        
        # 장기 메모리에서 검색
        query_topics = self.extract_query_topics(query)
        for topic in query_topics:
            if topic in self.long_term:
                relevant.extend(self.long_term[topic])
        
        # 에피소드 메모리에서 검색
        for episode in self.episodic:
            if self.is_relevant(episode["content"], query):
                relevant.append(episode)
        
        return sorted(relevant, key=lambda x: x.get("importance", 0), reverse=True)
```

### 감정 상태 추적

```python
class EmotionalMemoryState(TypedDict):
    messages: List[BaseMessage]
    emotional_state: dict
    emotion_history: List[dict]

def emotion_tracking_node(state: EmotionalMemoryState):
    """대화의 감정 상태 추적"""
    last_message = state["messages"][-1] if state["messages"] else None
    
    if not last_message:
        return state
    
    # 감정 분석
    emotions = analyze_emotions(last_message.content)
    
    # 현재 감정 상태 업데이트
    current_emotions = state.get("emotional_state", {})
    for emotion, score in emotions.items():
        # 이동 평균으로 부드럽게 업데이트
        current = current_emotions.get(emotion, 0.5)
        current_emotions[emotion] = 0.7 * current + 0.3 * score
    
    # 감정 히스토리 추가
    emotion_history = state.get("emotion_history", [])
    emotion_history.append({
        "timestamp": datetime.now(),
        "emotions": emotions,
        "message": last_message.content[:100]
    })
    
    return {
        "emotional_state": current_emotions,
        "emotion_history": emotion_history[-50:]  # 최근 50개만 유지
    }

def emotion_aware_response_node(state: EmotionalMemoryState):
    """감정을 고려한 응답 생성"""
    emotions = state.get("emotional_state", {})
    
    # 주요 감정 파악
    dominant_emotion = max(emotions.items(), key=lambda x: x[1])[0] if emotions else "neutral"
    
    # 감정에 맞는 응답 스타일 선택
    response_style = {
        "joy": "enthusiastic and positive",
        "sadness": "empathetic and supportive",
        "anger": "calm and understanding",
        "fear": "reassuring and helpful",
        "neutral": "professional and clear"
    }.get(dominant_emotion, "friendly")
    
    prompt = f"""
    Respond in a {response_style} manner.
    User message: {state['messages'][-1].content}
    """
    
    response = llm.invoke(prompt)
    
    return {"messages": [response]}
```

## 6.6 메모리 영속성과 백업

### 데이터베이스 기반 메모리

```python
import sqlite3
from datetime import datetime
import json

class PersistentMemory:
    def __init__(self, db_path: str = "conversation_memory.db"):
        self.conn = sqlite3.connect(db_path)
        self._init_db()
    
    def _init_db(self):
        """데이터베이스 초기화"""
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                thread_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                metadata TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                embedding BLOB
            )
        """)
        
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS summaries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                thread_id TEXT NOT NULL,
                summary TEXT NOT NULL,
                message_count INTEGER,
                date_from DATETIME,
                date_to DATETIME,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        self.conn.commit()
    
    def save_message(self, thread_id: str, message: BaseMessage, metadata: dict = None):
        """메시지 저장"""
        self.conn.execute("""
            INSERT INTO conversations (thread_id, role, content, metadata)
            VALUES (?, ?, ?, ?)
        """, (
            thread_id,
            message.type,
            message.content,
            json.dumps(metadata) if metadata else None
        ))
        self.conn.commit()
    
    def load_conversation(self, thread_id: str, limit: int = 50) -> List[BaseMessage]:
        """대화 로드"""
        cursor = self.conn.execute("""
            SELECT role, content, timestamp
            FROM conversations
            WHERE thread_id = ?
            ORDER BY timestamp DESC
            LIMIT ?
        """, (thread_id, limit))
        
        messages = []
        for role, content, timestamp in cursor.fetchall():
            if role == "human":
                messages.append(HumanMessage(content=content))
            elif role == "ai":
                messages.append(AIMessage(content=content))
        
        return list(reversed(messages))
    
    def create_summary(self, thread_id: str):
        """대화 요약 생성"""
        # 요약되지 않은 메시지 조회
        cursor = self.conn.execute("""
            SELECT content, timestamp
            FROM conversations
            WHERE thread_id = ?
            AND timestamp > (
                SELECT COALESCE(MAX(date_to), '1970-01-01')
                FROM summaries
                WHERE thread_id = ?
            )
            ORDER BY timestamp
        """, (thread_id, thread_id))
        
        messages = cursor.fetchall()
        
        if len(messages) > 20:  # 20개 이상일 때만 요약
            content = "\n".join([msg[0] for msg in messages])
            summary = llm.invoke(f"Summarize this conversation:\n{content}").content
            
            self.conn.execute("""
                INSERT INTO summaries (thread_id, summary, message_count, date_from, date_to)
                VALUES (?, ?, ?, ?, ?)
            """, (
                thread_id,
                summary,
                len(messages),
                messages[0][1],
                messages[-1][1]
            ))
            self.conn.commit()
```

### 메모리 내보내기와 가져오기

```python
class MemoryExporter:
    """메모리 내보내기/가져오기"""
    
    @staticmethod
    def export_to_json(memory: PersistentMemory, thread_id: str, file_path: str):
        """JSON으로 내보내기"""
        conversations = memory.load_conversation(thread_id, limit=None)
        
        export_data = {
            "thread_id": thread_id,
            "exported_at": datetime.now().isoformat(),
            "messages": [
                {
                    "role": msg.type,
                    "content": msg.content,
                    "timestamp": datetime.now().isoformat()
                }
                for msg in conversations
            ]
        }
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, ensure_ascii=False, indent=2)
    
    @staticmethod
    def import_from_json(memory: PersistentMemory, file_path: str):
        """JSON에서 가져오기"""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        thread_id = data["thread_id"]
        
        for msg_data in data["messages"]:
            if msg_data["role"] == "human":
                message = HumanMessage(content=msg_data["content"])
            else:
                message = AIMessage(content=msg_data["content"])
            
            memory.save_message(thread_id, message)
```

## 실습 프로젝트: 지능형 대화 시스템

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Dict, Optional, Annotated
import operator

class IntelligentChatState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]
    user_profile: Dict[str, Any]
    conversation_summary: str
    entities: Dict[str, List[str]]
    emotion_state: Dict[str, float]
    memory_type: str  # "short", "long", "episodic"
    context_window: List[BaseMessage]

class IntelligentChatbot:
    def __init__(self):
        self.workflow = StateGraph(IntelligentChatState)
        self.memory = PersistentMemory()
        self.context_manager = ContextManager()
        self._setup_workflow()
    
    def _setup_workflow(self):
        # 노드 추가
        self.workflow.add_node("memory_loader", self.load_memory)
        self.workflow.add_node("profile_updater", self.update_profile)
        self.workflow.add_node("entity_extractor", self.extract_entities)
        self.workflow.add_node("emotion_analyzer", self.analyze_emotion)
        self.workflow.add_node("context_optimizer", self.optimize_context)
        self.workflow.add_node("response_generator", self.generate_response)
        self.workflow.add_node("memory_saver", self.save_memory)
        
        # 플로우 설정
        self.workflow.set_entry_point("memory_loader")
        self.workflow.add_edge("memory_loader", "profile_updater")
        self.workflow.add_edge("profile_updater", "entity_extractor")
        self.workflow.add_edge("entity_extractor", "emotion_analyzer")
        self.workflow.add_edge("emotion_analyzer", "context_optimizer")
        self.workflow.add_edge("context_optimizer", "response_generator")
        self.workflow.add_edge("response_generator", "memory_saver")
        self.workflow.add_edge("memory_saver", END)
    
    def load_memory(self, state: IntelligentChatState) -> Dict:
        """관련 메모리 로드"""
        last_message = state["messages"][-1] if state["messages"] else None
        
        if not last_message:
            return state
        
        # 사용자 식별
        thread_id = state.get("thread_id", "default")
        
        # 이전 대화 로드
        previous_messages = self.memory.load_conversation(thread_id)
        
        # 메모리 타입 결정
        if len(previous_messages) < 10:
            memory_type = "short"
        elif len(previous_messages) < 50:
            memory_type = "long"
        else:
            memory_type = "episodic"
        
        return {
            "messages": previous_messages,
            "memory_type": memory_type
        }
    
    def update_profile(self, state: IntelligentChatState) -> Dict:
        """사용자 프로필 업데이트"""
        messages = state["messages"]
        profile = state.get("user_profile", {})
        
        # 최근 메시지에서 정보 추출
        for msg in messages[-5:]:
            if isinstance(msg, HumanMessage):
                # 이름, 관심사, 선호도 등 추출
                extracted_info = extract_user_info(msg.content)
                profile.update(extracted_info)
        
        return {"user_profile": profile}
    
    def extract_entities(self, state: IntelligentChatState) -> Dict:
        """엔티티 추출"""
        messages = state["messages"]
        entities = state.get("entities", {})
        
        # NER을 사용한 엔티티 추출
        for msg in messages[-3:]:
            extracted = extract_named_entities(msg.content)
            
            for entity_type, entity_list in extracted.items():
                if entity_type not in entities:
                    entities[entity_type] = []
                entities[entity_type].extend(entity_list)
        
        # 중복 제거
        for entity_type in entities:
            entities[entity_type] = list(set(entities[entity_type]))
        
        return {"entities": entities}
    
    def analyze_emotion(self, state: IntelligentChatState) -> Dict:
        """감정 분석"""
        messages = state["messages"]
        current_emotions = state.get("emotion_state", {})
        
        # 최근 메시지의 감정 분석
        if messages:
            last_human_msg = None
            for msg in reversed(messages):
                if isinstance(msg, HumanMessage):
                    last_human_msg = msg
                    break
            
            if last_human_msg:
                emotions = analyze_emotions(last_human_msg.content)
                
                # 이동 평균으로 업데이트
                for emotion, score in emotions.items():
                    current = current_emotions.get(emotion, 0.5)
                    current_emotions[emotion] = 0.6 * current + 0.4 * score
        
        return {"emotion_state": current_emotions}
    
    def optimize_context(self, state: IntelligentChatState) -> Dict:
        """컨텍스트 최적화"""
        messages = state["messages"]
        memory_type = state.get("memory_type", "short")
        
        # 메모리 타입에 따른 컨텍스트 크기 조정
        max_tokens = {
            "short": 2000,
            "long": 3000,
            "episodic": 4000
        }.get(memory_type, 2000)
        
        # 컨텍스트 최적화
        self.context_manager.max_tokens = max_tokens
        optimized = self.context_manager.optimize_context(messages)
        
        return {"context_window": optimized}
    
    def generate_response(self, state: IntelligentChatState) -> Dict:
        """응답 생성"""
        context = state["context_window"]
        profile = state.get("user_profile", {})
        emotions = state.get("emotion_state", {})
        entities = state.get("entities", {})
        
        # 프롬프트 구성
        system_prompt = self._build_system_prompt(profile, emotions)
        
        # 엔티티 컨텍스트 추가
        entity_context = self._build_entity_context(entities)
        
        # 전체 프롬프트
        messages = [
            SystemMessage(content=system_prompt),
            SystemMessage(content=entity_context)
        ] + context
        
        # 응답 생성
        response = llm.invoke(messages)
        
        return {"messages": [response]}
    
    def save_memory(self, state: IntelligentChatState) -> Dict:
        """메모리 저장"""
        thread_id = state.get("thread_id", "default")
        messages = state["messages"]
        
        # 새 메시지만 저장
        if len(messages) >= 2:
            # 마지막 사용자 메시지와 AI 응답
            self.memory.save_message(
                thread_id,
                messages[-2],  # 사용자 메시지
                {"entities": state.get("entities"), "emotion": state.get("emotion_state")}
            )
            self.memory.save_message(
                thread_id,
                messages[-1],  # AI 응답
                {}
            )
        
        # 필요시 요약 생성
        self.memory.create_summary(thread_id)
        
        return state
    
    def _build_system_prompt(self, profile: dict, emotions: dict) -> str:
        """시스템 프롬프트 생성"""
        prompt_parts = ["You are a helpful and empathetic AI assistant."]
        
        # 사용자 정보 포함
        if profile:
            prompt_parts.append(f"User profile: {profile}")
        
        # 감정 상태 고려
        if emotions:
            dominant_emotion = max(emotions.items(), key=lambda x: x[1])[0]
            prompt_parts.append(f"The user seems to be feeling {dominant_emotion}.")
        
        return "\n".join(prompt_parts)
    
    def _build_entity_context(self, entities: dict) -> str:
        """엔티티 컨텍스트 생성"""
        if not entities:
            return ""
        
        context_parts = ["Known entities:"]
        for entity_type, entity_list in entities.items():
            if entity_list:
                context_parts.append(f"- {entity_type}: {', '.join(entity_list[:5])}")
        
        return "\n".join(context_parts)

# 사용 예제
chatbot = IntelligentChatbot()
app = chatbot.workflow.compile()

# 대화 시작
initial_state = {
    "messages": [HumanMessage(content="안녕하세요! 저는 개발자 김철수입니다.")],
    "thread_id": "user_123"
}

result = app.invoke(initial_state)
print(result["messages"][-1].content)
```

## 실습 과제

1. 멀티모달 메모리 시스템 구현 (텍스트 + 이미지)
2. 주제별 대화 분류 시스템 만들기
3. 감정 기반 응답 스타일 조정 기능 구현
4. 장기 메모리 압축 알고리즘 개발
5. 개인화된 대화 스타일 학습 시스템 구축

## 요약

- LangChain은 다양한 메모리 타입 제공 (Buffer, Summary, Window, Token, Entity)
- LangGraph에서는 상태 관리를 통해 더 유연한 메모리 구현 가능
- 체크포인트로 대화 영속성 보장
- 컨텍스트 윈도우 최적화로 효율적인 토큰 사용
- 계층적 메모리 구조로 장기/단기 기억 관리
- 감정 상태 추적으로 더 자연스러운 대화 구현

## 다음 장 예고

다음 장에서는 멀티 에이전트 시스템을 구축하는 방법을 알아보겠습니다. 여러 전문 에이전트가 협업하는 복잡한 시스템을 만들어보겠습니다.

---

[← 이전: Chapter 5](chapter05.md) | [다음: Chapter 7 →](chapter07.md)