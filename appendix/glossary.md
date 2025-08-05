# 용어집 (Glossary)

## A

### Agent (에이전트)
특정 작업을 수행하기 위해 도구(Tools)를 사용할 수 있는 LLM 기반 시스템. 주어진 목표를 달성하기 위해 자율적으로 행동할 수 있습니다.

### Async/Await (비동기/대기)
Python의 비동기 프로그래밍 패턴. LangChain과 LangGraph에서 효율적인 I/O 작업을 위해 광범위하게 사용됩니다.

### Annotation (어노테이션)
LangGraph에서 상태 필드의 업데이트 방식을 지정하는 방법. `Annotated[Type, reducer_function]` 형식으로 사용됩니다.

## B

### BaseMessage
LangChain의 모든 메시지 타입의 기본 클래스. HumanMessage, AIMessage, SystemMessage 등이 이를 상속합니다.

### Buffer Memory (버퍼 메모리)
대화의 모든 내용을 저장하는 가장 간단한 메모리 타입.

## C

### Chain (체인)
여러 컴포넌트를 순차적으로 연결하여 복잡한 작업을 수행하는 LangChain의 핵심 개념.

### Checkpoint (체크포인트)
LangGraph에서 워크플로우의 상태를 저장하고 복원하는 메커니즘.

### Conditional Edge (조건부 엣지)
LangGraph에서 상태에 따라 다음 노드를 동적으로 결정하는 엣지.

### Context Window (컨텍스트 윈도우)
LLM이 한 번에 처리할 수 있는 최대 토큰 수. 모델마다 다른 크기를 가집니다.

## D

### Document (문서)
LangChain에서 텍스트와 메타데이터를 포함하는 데이터 구조. 주로 RAG 시스템에서 사용됩니다.

### Document Loader (문서 로더)
다양한 소스(PDF, 웹페이지, 데이터베이스 등)에서 문서를 로드하는 컴포넌트.

## E

### Embedding (임베딩)
텍스트를 벡터 공간의 숫자 표현으로 변환한 것. 유사도 검색에 사용됩니다.

### Edge (엣지)
LangGraph에서 노드 간의 연결을 나타내는 요소. 워크플로우의 흐름을 정의합니다.

### END
LangGraph에서 워크플로우의 종료를 나타내는 특별한 노드.

## F

### Few-shot Learning (퓨샷 학습)
적은 수의 예제를 프롬프트에 포함하여 LLM의 성능을 향상시키는 기법.

## G

### Graph (그래프)
LangGraph에서 노드와 엣지로 구성된 워크플로우 구조.

## H

### Human-in-the-Loop (HITL)
AI 시스템의 의사결정 과정에 인간의 개입을 포함하는 패턴.

### HumanMessage
사용자가 입력한 메시지를 나타내는 LangChain 메시지 타입.

## I

### Invoke (호출)
체인이나 워크플로우를 실행하는 메서드. 동기(`invoke`) 및 비동기(`ainvoke`) 버전이 있습니다.

## L

### LangChain
LLM 애플리케이션을 구축하기 위한 프레임워크. 체인, 프롬프트, 메모리 등의 개념을 제공합니다.

### LangGraph
상태 기반 워크플로우를 구축하기 위한 LangChain의 확장. 그래프 구조로 복잡한 로직을 표현합니다.

### LLM (Large Language Model)
대규모 언어 모델. GPT, Claude, LLaMA 등이 대표적인 예입니다.

### Loader
다양한 데이터 소스에서 데이터를 로드하는 컴포넌트.

## M

### Memory (메모리)
대화의 컨텍스트를 저장하고 관리하는 시스템. BufferMemory, SummaryMemory 등 다양한 타입이 있습니다.

### Message (메시지)
LangChain에서 대화를 구성하는 기본 단위. role과 content를 포함합니다.

## N

### Node (노드)
LangGraph에서 특정 작업을 수행하는 단위. 함수나 메서드로 구현됩니다.

## O

### Output Parser (출력 파서)
LLM의 출력을 구조화된 형식으로 변환하는 컴포넌트.

## P

### Prompt (프롬프트)
LLM에 전달되는 입력 텍스트. 지시사항, 컨텍스트, 예제 등을 포함할 수 있습니다.

### PromptTemplate
동적으로 프롬프트를 생성하기 위한 템플릿.

## R

### RAG (Retrieval-Augmented Generation)
검색 기반 생성. 외부 지식을 검색하여 LLM의 응답을 향상시키는 기법.

### Reducer
LangGraph에서 상태 업데이트를 처리하는 함수. 주로 `operator.add` 등이 사용됩니다.

### Retriever (검색기)
벡터 저장소에서 관련 문서를 검색하는 컴포넌트.

### Router (라우터)
입력에 따라 적절한 처리 경로를 선택하는 컴포넌트.

## S

### State (상태)
LangGraph에서 워크플로우의 현재 상태를 나타내는 데이터 구조. TypedDict로 정의됩니다.

### StateGraph
상태 기반 워크플로우를 정의하는 LangGraph의 핵심 클래스.

### Streaming (스트리밍)
결과를 한 번에 반환하지 않고 점진적으로 반환하는 방식.

### SystemMessage
시스템 지시사항을 포함하는 LangChain 메시지 타입.

## T

### Text Splitter (텍스트 분할기)
긴 텍스트를 작은 청크로 나누는 컴포넌트. 청크 크기와 오버랩을 설정할 수 있습니다.

### Token (토큰)
LLM이 텍스트를 처리하는 기본 단위. 대략 4글자가 1토큰에 해당합니다.

### Tool (도구)
에이전트가 사용할 수 있는 외부 기능. 검색, 계산, API 호출 등이 포함됩니다.

### TypedDict
Python의 타입 힌팅을 위한 딕셔너리 타입. LangGraph에서 상태 정의에 사용됩니다.

## V

### Vector Database (벡터 데이터베이스)
임베딩을 저장하고 유사도 검색을 수행하는 데이터베이스. Chroma, Pinecone, Weaviate 등이 있습니다.

### Vector Store (벡터 저장소)
문서의 임베딩을 저장하고 검색하는 시스템.

## W

### Workflow (워크플로우)
LangGraph에서 정의하는 작업의 흐름. 노드와 엣지로 구성됩니다.

---

## 한글-영문 대조표

| 한글 | 영문 | 설명 |
|------|------|------|
| 에이전트 | Agent | 도구를 사용하는 자율 시스템 |
| 체인 | Chain | 컴포넌트를 연결한 구조 |
| 노드 | Node | 워크플로우의 작업 단위 |
| 엣지 | Edge | 노드 간 연결 |
| 상태 | State | 워크플로우의 현재 정보 |
| 메모리 | Memory | 대화 컨텍스트 저장 |
| 프롬프트 | Prompt | LLM 입력 |
| 임베딩 | Embedding | 텍스트의 벡터 표현 |
| 검색 증강 생성 | RAG | 검색 기반 생성 기법 |
| 도구 | Tool | 외부 기능 인터페이스 |

---

[← 메인으로](../README.md)