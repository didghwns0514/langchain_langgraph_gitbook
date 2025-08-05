# Chapter 1: LangChain & LangGraph 소개

## 학습 목표

이 장을 마치면 다음을 이해하게 됩니다:
- LangChain과 LangGraph의 핵심 개념
- 왜 이 도구들이 필요한지
- 어떤 문제를 해결할 수 있는지
- 기본 아키텍처와 구성 요소

## 1.1 LangChain이란?

LangChain은 대규모 언어 모델(LLM)을 활용한 애플리케이션 개발을 위한 강력한 프레임워크입니다.

### 핵심 특징

1. **모듈성**: 재사용 가능한 컴포넌트로 구성
2. **유연성**: 다양한 LLM 제공자 지원
3. **확장성**: 커스텀 컴포넌트 쉽게 추가 가능
4. **생태계**: 풍부한 통합 옵션

### 주요 구성 요소

```python
# LangChain의 핵심 컴포넌트들
from langchain.llms import OpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.memory import ConversationBufferMemory
```

### 사용 사례

- **챗봇**: 대화형 AI 어시스턴트
- **문서 분석**: PDF, 웹페이지 등의 내용 분석
- **코드 생성**: 자동 코드 작성 도구
- **데이터 추출**: 구조화되지 않은 데이터에서 정보 추출

## 1.2 LangGraph란?

LangGraph는 LangChain 위에 구축된 라이브러리로, 복잡한 상태 기반 워크플로우를 구축할 수 있게 해줍니다.

### 왜 LangGraph가 필요한가?

기존 LangChain의 한계:
- 선형적인 체인 구조
- 복잡한 분기 처리 어려움
- 상태 관리 제한적

LangGraph의 해결책:
- **그래프 기반 워크플로우**: 복잡한 흐름 제어
- **상태 관리**: 실행 간 상태 유지
- **조건부 라우팅**: 동적 경로 결정
- **병렬 처리**: 여러 작업 동시 실행

### 핵심 개념

```python
from langgraph.graph import StateGraph, END

# 1. 상태 정의
class State(TypedDict):
    messages: list
    current_step: str

# 2. 그래프 생성
workflow = StateGraph(State)

# 3. 노드 추가
workflow.add_node("start", start_function)
workflow.add_node("process", process_function)

# 4. 엣지 연결
workflow.add_edge("start", "process")
workflow.add_edge("process", END)

# 5. 컴파일 및 실행
app = workflow.compile()
```

## 1.3 LangChain vs LangGraph

| 특징 | LangChain | LangGraph |
|------|-----------|-----------|
| 구조 | 선형 체인 | 그래프 기반 |
| 상태 관리 | 제한적 | 완전한 상태 관리 |
| 분기 처리 | 단순 조건 | 복잡한 조건부 라우팅 |
| 병렬 처리 | 제한적 | 네이티브 지원 |
| 사용 복잡도 | 낮음 | 중간-높음 |

## 1.4 아키텍처 개요

### LangChain 아키텍처

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Prompt    │ --> │     LLM     │ --> │   Output    │
│  Template   │     │   (GPT-4)   │     │   Parser    │
└─────────────┘     └─────────────┘     └─────────────┘
```

### LangGraph 아키텍처

```
        ┌─────────────┐
        │    Start    │
        └──────┬──────┘
               │
        ┌──────▼──────┐     ┌─────────────┐
        │   Process   │────>│  Condition  │
        └─────────────┘     └──────┬──────┘
                                   │
                    ┌──────────────┼──────────────┐
                    │              │              │
             ┌──────▼──────┐ ┌────▼─────┐ ┌─────▼─────┐
             │   Route A   │ │  Route B  │ │    END    │
             └─────────────┘ └───────────┘ └───────────┘
```

## 1.5 첫 번째 예제

### LangChain 예제

```python
from langchain.llms import OpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

# LLM 초기화
llm = OpenAI(temperature=0.7)

# 프롬프트 템플릿
prompt = PromptTemplate(
    input_variables=["product"],
    template="What is a good name for a company that makes {product}?"
)

# 체인 생성
chain = LLMChain(llm=llm, prompt=prompt)

# 실행
result = chain.run("eco-friendly water bottles")
print(result)
```

### LangGraph 예제

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict

class State(TypedDict):
    input: str
    output: str

def process_input(state: State) -> State:
    # 입력 처리 로직
    processed = state["input"].upper()
    return {"output": processed}

# 그래프 생성
workflow = StateGraph(State)
workflow.add_node("process", process_input)
workflow.set_entry_point("process")
workflow.add_edge("process", END)

# 실행
app = workflow.compile()
result = app.invoke({"input": "hello world"})
print(result)  # {"input": "hello world", "output": "HELLO WORLD"}
```

## 1.6 언제 무엇을 사용해야 하나?

### LangChain을 사용해야 할 때

- 간단한 질문-답변 시스템
- 단일 작업 자동화
- 빠른 프로토타이핑
- 학습 초기 단계

### LangGraph를 사용해야 할 때

- 복잡한 멀티스텝 워크플로우
- 상태 유지가 필요한 대화 시스템
- 조건부 분기가 많은 프로세스
- 병렬 처리가 필요한 작업
- 프로덕션 레벨 애플리케이션

## 1.7 생태계와 통합

### 지원되는 LLM 제공자

- OpenAI (GPT-3.5, GPT-4)
- Anthropic (Claude)
- Google (PaLM, Gemini)
- Open Source (LLaMA, Mistral)

### 통합 가능한 도구

- 벡터 데이터베이스 (Pinecone, Weaviate, Chroma)
- 문서 로더 (PDF, CSV, JSON, Web)
- 메모리 시스템
- 에이전트 도구

## 실습 과제

1. LangChain과 LangGraph 설치하기
2. 간단한 LangChain 체인 만들어보기
3. 기본 LangGraph 워크플로우 구현하기
4. 두 접근법의 차이점 비교하기

## 요약

- LangChain은 LLM 애플리케이션 개발을 위한 기본 프레임워크
- LangGraph는 복잡한 워크플로우를 위한 고급 도구
- 프로젝트의 복잡도에 따라 적절한 도구 선택
- 두 도구는 상호 보완적 관계

## 다음 장 예고

다음 장에서는 LangChain과 LangGraph의 설치 방법과 개발 환경 설정에 대해 자세히 알아보겠습니다.

---

[다음: Chapter 2 - 설치와 환경 설정 →](chapter02.md)