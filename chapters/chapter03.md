# Chapter 3: 첫 번째 체인 만들기

## 학습 목표

이 장을 마치면 다음을 할 수 있게 됩니다:
- LangChain의 기본 구성 요소 이해하기
- 프롬프트 템플릿 작성하기
- LLM과 체인 연결하기
- 출력 파서 활용하기
- LCEL(LangChain Expression Language) 사용하기

## 3.1 LangChain의 핵심 구성 요소

### 기본 구성 요소

1. **Models**: LLM, Chat Models, Embeddings
2. **Prompts**: 프롬프트 템플릿, 예제 선택기
3. **Chains**: 구성 요소를 연결하는 파이프라인
4. **Memory**: 대화 기록 저장 및 관리
5. **Output Parsers**: 구조화된 출력 생성

## 3.2 첫 번째 Simple Chain

### 기본 체인 생성

```python
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.chains import LLMChain

# 1. LLM 초기화
llm = ChatOpenAI(
    model="gpt-3.5-turbo",
    temperature=0.7
)

# 2. 프롬프트 템플릿 생성
prompt = ChatPromptTemplate.from_template(
    "Tell me a {adjective} joke about {topic}"
)

# 3. 체인 생성
chain = LLMChain(
    llm=llm,
    prompt=prompt
)

# 4. 실행
result = chain.run(adjective="funny", topic="programming")
print(result)
```

### LCEL을 사용한 체인

```python
# LCEL (LangChain Expression Language) 방식
chain = prompt | llm

# 실행
result = chain.invoke({
    "adjective": "funny",
    "topic": "programming"
})
print(result.content)
```

## 3.3 프롬프트 템플릿 심화

### 다양한 프롬프트 템플릿

```python
from langchain.prompts import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
    AIMessagePromptTemplate
)

# 시스템 메시지 템플릿
system_template = "You are a helpful assistant that translates {input_language} to {output_language}."
system_message_prompt = SystemMessagePromptTemplate.from_template(system_template)

# 사용자 메시지 템플릿
human_template = "{text}"
human_message_prompt = HumanMessagePromptTemplate.from_template(human_template)

# 전체 프롬프트 조합
chat_prompt = ChatPromptTemplate.from_messages([
    system_message_prompt,
    human_message_prompt
])

# 사용
messages = chat_prompt.format_messages(
    input_language="English",
    output_language="Korean",
    text="Hello, how are you?"
)
```

### Few-shot 프롬프트

```python
from langchain.prompts import FewShotChatMessagePromptTemplate

# 예제 정의
examples = [
    {"input": "happy", "output": "😊"},
    {"input": "sad", "output": "😢"},
    {"input": "angry", "output": "😠"}
]

# 예제 템플릿
example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"),
    ("ai", "{output}")
])

# Few-shot 프롬프트
few_shot_prompt = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt,
    examples=examples
)

# 최종 프롬프트
final_prompt = ChatPromptTemplate.from_messages([
    ("system", "Convert emotions to emojis"),
    few_shot_prompt,
    ("human", "{input}")
])

# 실행
chain = final_prompt | llm
result = chain.invoke({"input": "excited"})
print(result.content)  # 🎉 또는 😃
```

## 3.4 출력 파서

### 구조화된 출력 파싱

```python
from langchain.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import List

# 출력 스키마 정의
class Recipe(BaseModel):
    name: str = Field(description="Name of the recipe")
    ingredients: List[str] = Field(description="List of ingredients")
    steps: List[str] = Field(description="Cooking steps")
    prep_time: int = Field(description="Preparation time in minutes")

# 파서 생성
parser = PydanticOutputParser(pydantic_object=Recipe)

# 프롬프트에 파싱 지침 포함
prompt = ChatPromptTemplate.from_template(
    "Generate a recipe for {dish}.\n{format_instructions}"
)

# 체인 생성
chain = prompt | llm | parser

# 실행
result = chain.invoke({
    "dish": "chocolate cake",
    "format_instructions": parser.get_format_instructions()
})

print(f"Recipe: {result.name}")
print(f"Prep time: {result.prep_time} minutes")
print(f"Ingredients: {', '.join(result.ingredients)}")
```

### 다양한 파서 타입

```python
from langchain.output_parsers import (
    StructuredOutputParser,
    ResponseSchema,
    CommaSeparatedListOutputParser
)

# 1. StructuredOutputParser
response_schemas = [
    ResponseSchema(name="answer", description="answer to the user's question"),
    ResponseSchema(name="source", description="source used to answer the question")
]
output_parser = StructuredOutputParser.from_response_schemas(response_schemas)

# 2. CommaSeparatedListOutputParser
list_parser = CommaSeparatedListOutputParser()

prompt = ChatPromptTemplate.from_template(
    "List 5 {category}.\n{format_instructions}"
)

chain = prompt | llm | list_parser
result = chain.invoke({
    "category": "programming languages",
    "format_instructions": list_parser.get_format_instructions()
})
print(result)  # ['Python', 'JavaScript', 'Java', 'C++', 'Go']
```

## 3.5 체인 조합하기

### Sequential Chain

```python
from langchain.chains import SimpleSequentialChain

# 첫 번째 체인: 주제로 개요 생성
outline_prompt = ChatPromptTemplate.from_template(
    "Write an outline for a blog post about {topic}"
)
outline_chain = LLMChain(llm=llm, prompt=outline_prompt)

# 두 번째 체인: 개요로 블로그 포스트 작성
write_prompt = ChatPromptTemplate.from_template(
    "Write a blog post based on this outline:\n{outline}"
)
write_chain = LLMChain(llm=llm, prompt=write_prompt)

# 체인 연결
overall_chain = SimpleSequentialChain(
    chains=[outline_chain, write_chain],
    verbose=True
)

# 실행
result = overall_chain.run("artificial intelligence in healthcare")
```

### Transform Chain

```python
from langchain.chains import TransformChain

# 텍스트 정제 함수
def clean_text(inputs: dict) -> dict:
    text = inputs["text"]
    # 공백 정리, 소문자 변환 등
    cleaned = " ".join(text.split()).lower()
    return {"cleaned_text": cleaned}

# Transform 체인
clean_chain = TransformChain(
    input_variables=["text"],
    output_variables=["cleaned_text"],
    transform=clean_text
)

# LLM 체인과 결합
analyze_prompt = ChatPromptTemplate.from_template(
    "Analyze this text: {cleaned_text}"
)
analyze_chain = analyze_prompt | llm

# 전체 파이프라인
pipeline = clean_chain | analyze_chain
```

## 3.6 스트리밍 응답

### 토큰 단위 스트리밍

```python
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler

# 스트리밍 콜백 핸들러
streaming_llm = ChatOpenAI(
    temperature=0,
    streaming=True,
    callbacks=[StreamingStdOutCallbackHandler()]
)

# 스트리밍 체인
prompt = ChatPromptTemplate.from_template("Write a poem about {topic}")
chain = prompt | streaming_llm

# 실행 (결과가 토큰 단위로 출력됨)
chain.invoke({"topic": "the ocean"})
```

### 비동기 스트리밍

```python
import asyncio

async def stream_response():
    prompt = ChatPromptTemplate.from_template("Tell me about {topic}")
    chain = prompt | llm
    
    async for chunk in chain.astream({"topic": "quantum computing"}):
        print(chunk.content, end="", flush=True)

# 실행
asyncio.run(stream_response())
```

## 3.7 에러 처리와 재시도

### 재시도 로직 구현

```python
from langchain.chains.base import Chain
from tenacity import retry, stop_after_attempt, wait_exponential

class RobustChain:
    def __init__(self, chain: Chain):
        self.chain = chain
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10)
    )
    def run_with_retry(self, **kwargs):
        try:
            return self.chain.run(**kwargs)
        except Exception as e:
            print(f"Error occurred: {e}")
            raise

# 사용
robust_chain = RobustChain(chain)
result = robust_chain.run_with_retry(topic="AI")
```

## 3.8 체인 디버깅

### Verbose 모드

```python
# Verbose 모드로 체인 실행 과정 확인
chain = LLMChain(
    llm=llm,
    prompt=prompt,
    verbose=True  # 디버깅 정보 출력
)

result = chain.run(topic="debugging")
```

### 콜백 사용

```python
from langchain.callbacks import StdOutCallbackHandler

# 커스텀 콜백
class CustomCallback(StdOutCallbackHandler):
    def on_llm_start(self, serialized, prompts, **kwargs):
        print(f"LLM 시작 - 프롬프트: {prompts}")
    
    def on_llm_end(self, response, **kwargs):
        print(f"LLM 완료 - 토큰 사용: {response.llm_output.get('token_usage', {})}")

# 콜백과 함께 실행
llm_with_callback = ChatOpenAI(callbacks=[CustomCallback()])
chain = prompt | llm_with_callback
```

## 실습 프로젝트: 번역 체인 만들기

```python
# 다국어 번역 체인
class TranslationChain:
    def __init__(self):
        self.llm = ChatOpenAI(temperature=0)
        
    def create_chain(self, source_lang: str, target_lang: str):
        # 번역 프롬프트
        prompt = ChatPromptTemplate.from_messages([
            ("system", f"You are a professional translator from {source_lang} to {target_lang}."),
            ("human", "Translate this text:\n{text}")
        ])
        
        # 체인 생성
        return prompt | self.llm
    
    def translate_batch(self, texts: List[str], source: str, target: str):
        chain = self.create_chain(source, target)
        results = []
        
        for text in texts:
            try:
                result = chain.invoke({"text": text})
                results.append(result.content)
            except Exception as e:
                results.append(f"Translation error: {e}")
        
        return results

# 사용
translator = TranslationChain()
texts = ["Hello world", "How are you?", "Nice to meet you"]
korean_translations = translator.translate_batch(texts, "English", "Korean")

for original, translated in zip(texts, korean_translations):
    print(f"{original} → {translated}")
```

## 실습 과제

1. 자기소개서 생성 체인 만들기
2. Few-shot 프롬프트로 감정 분석기 구현
3. 구조화된 출력으로 상품 정보 추출기 만들기
4. 여러 체인을 연결한 콘텐츠 생성 파이프라인 구축

## 요약

- LangChain의 기본 구성 요소는 Models, Prompts, Chains
- LCEL을 사용하면 체인을 더 간결하게 표현 가능
- 출력 파서로 구조화된 데이터 추출
- 체인 조합으로 복잡한 워크플로우 구현
- 스트리밍, 에러 처리 등 프로덕션 기능 지원

## 다음 장 예고

다음 장에서는 LangGraph의 핵심인 상태 관리에 대해 깊이 있게 다루겠습니다. TypedDict를 활용한 타입 안전한 상태 정의와 Annotated를 사용한 상태 업데이트 메커니즘을 배워보겠습니다.

---

[← 이전: Chapter 2](chapter02.md) | [다음: Chapter 4 →](chapter04.md)