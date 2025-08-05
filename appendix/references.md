# 참고 자료 (References)

## 공식 문서

### LangChain
- [LangChain 공식 문서](https://python.langchain.com/docs/get_started/introduction)
- [LangChain API Reference](https://api.python.langchain.com/en/latest/)
- [LangChain Hub](https://smith.langchain.com/hub)
- [LangChain GitHub](https://github.com/langchain-ai/langchain)

### LangGraph
- [LangGraph 공식 문서](https://langchain-ai.github.io/langgraph/)
- [LangGraph Tutorials](https://github.com/langchain-ai/langgraph/tree/main/examples)
- [LangGraph GitHub](https://github.com/langchain-ai/langgraph)

### LangSmith
- [LangSmith 문서](https://docs.smith.langchain.com/)
- [LangSmith 플랫폼](https://smith.langchain.com/)

## 한국어 자료

### 위키독스
- [LangChain 한국어 튜토리얼](https://wikidocs.net/book/14314)
- [LangChain 노트북](https://wikidocs.net/233344)
- [LangChain 기초](https://wikidocs.net/231328)

### 블로그 및 아티클
- [LangChain으로 LLM 기반 애플리케이션 만들기](https://www.daleseo.com/langchain/)
- [LangChain 입문 가이드](https://velog.io/@euisuk-chung/LangChain-입문-가이드)

## 영상 자료

### YouTube (한국어)
- [LangChain 기초 강좌](https://www.youtube.com/watch?v=G8jrAA2bPnA)
- [LangGraph 실습 튜토리얼](https://www.youtube.com/watch?v=W_uwR_yx4-c)

### YouTube (영어)
- [LangChain Crash Course](https://www.youtube.com/watch?v=LbT1yp6quS8)
- [Building with LangGraph](https://www.youtube.com/watch?v=6w4K3SqGpMY)
- [LangChain Official Channel](https://www.youtube.com/@LangChain)

## 관련 프레임워크 및 도구

### LLM 프로바이더
- [OpenAI API](https://platform.openai.com/docs)
- [Anthropic Claude](https://docs.anthropic.com/)
- [Google Gemini](https://ai.google.dev/)
- [Hugging Face](https://huggingface.co/docs)

### 벡터 데이터베이스
- [Chroma](https://docs.trychroma.com/)
- [Pinecone](https://docs.pinecone.io/)
- [Weaviate](https://weaviate.io/developers/weaviate)
- [Qdrant](https://qdrant.tech/documentation/)
- [Milvus](https://milvus.io/docs)

### 관련 도구
- [LlamaIndex](https://docs.llamaindex.ai/en/stable/)
- [Semantic Kernel](https://learn.microsoft.com/en-us/semantic-kernel/)
- [Haystack](https://docs.haystack.deepset.ai/)

## 책 및 출판물

### 영어
- "Building LLM Apps with LangChain" by Ben Auffarth
- "Generative AI with LangChain" by Ben Auffarth
- "LangChain Explained" by various authors on Manning

### 논문
- [Chain-of-Thought Prompting](https://arxiv.org/abs/2201.11903)
- [ReAct: Synergizing Reasoning and Acting](https://arxiv.org/abs/2210.03629)
- [Retrieval-Augmented Generation](https://arxiv.org/abs/2005.11401)

## 커뮤니티 및 포럼

### Discord
- [LangChain Discord](https://discord.gg/langchain)
- [AI/ML Korea Discord](https://discord.gg/hqRE4g2k)

### Reddit
- [r/LangChain](https://www.reddit.com/r/LangChain/)
- [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/)

### Stack Overflow
- [LangChain 태그](https://stackoverflow.com/questions/tagged/langchain)
- [LangGraph 태그](https://stackoverflow.com/questions/tagged/langgraph)

## 유용한 GitHub 저장소

### 예제 및 템플릿
- [LangChain Templates](https://github.com/langchain-ai/langchain/tree/master/templates)
- [Awesome LangChain](https://github.com/kyrolabs/awesome-langchain)
- [LangChain Examples](https://github.com/alphasecio/langchain-examples)

### 프로젝트
- [ChatGPT Clone with LangChain](https://github.com/danny-avila/LibreChat)
- [PrivateGPT](https://github.com/imartinez/privateGPT)
- [LocalGPT](https://github.com/PromtEngineer/localGPT)

## 온라인 코스 및 튜토리얼

### 무료 강좌
- [LangChain for LLM Application Development (DeepLearning.AI)](https://www.deeplearning.ai/short-courses/langchain-for-llm-application-development/)
- [LangChain: Chat with Your Data (DeepLearning.AI)](https://www.deeplearning.ai/short-courses/langchain-chat-with-your-data/)
- [Building Systems with the ChatGPT API (DeepLearning.AI)](https://www.deeplearning.ai/short-courses/building-systems-with-chatgpt/)

### 유료 강좌
- [Udemy - LangChain Masterclass](https://www.udemy.com/topic/langchain/)
- [Coursera - Generative AI with LLMs](https://www.coursera.org/learn/generative-ai-with-llms)

## 실습 환경

### 온라인 IDE
- [Google Colab](https://colab.research.google.com/)
- [Kaggle Notebooks](https://www.kaggle.com/code)
- [Replit](https://replit.com/)

### 로컬 개발 도구
- [Visual Studio Code](https://code.visualstudio.com/)
- [PyCharm](https://www.jetbrains.com/pycharm/)
- [Jupyter Lab](https://jupyter.org/)

## 체크리스트 및 치트시트

### LangChain 치트시트
```python
# 기본 체인
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

llm = ChatOpenAI()
prompt = PromptTemplate(
    input_variables=["input"],
    template="Tell me about {input}"
)
chain = LLMChain(llm=llm, prompt=prompt)

# 메모리
from langchain.memory import ConversationBufferMemory
memory = ConversationBufferMemory()

# 도구
from langchain.tools import Tool
tool = Tool(
    name="Calculator",
    func=lambda x: eval(x),
    description="Useful for math"
)
```

### LangGraph 치트시트
```python
# 기본 워크플로우
from langgraph.graph import StateGraph, END
from typing import TypedDict

class State(TypedDict):
    messages: list

workflow = StateGraph(State)
workflow.add_node("node1", node1_func)
workflow.add_edge("node1", END)
app = workflow.compile()
```

## 업데이트 및 뉴스

### 공식 채널
- [LangChain Blog](https://blog.langchain.dev/)
- [LangChain Twitter](https://twitter.com/LangChainAI)
- [LangChain LinkedIn](https://www.linkedin.com/company/langchain/)

### 뉴스레터
- [The Batch (Andrew Ng)](https://www.deeplearning.ai/the-batch/)
- [Alpha Signal](https://alphasignal.ai/)

## 문제 해결 리소스

### 이슈 트래커
- [LangChain Issues](https://github.com/langchain-ai/langchain/issues)
- [LangGraph Issues](https://github.com/langchain-ai/langgraph/issues)

### FAQ 및 문서
- [LangChain FAQ](https://python.langchain.com/docs/additional_resources/faq)
- [이 책의 FAQ](./faq.md)
- [이 책의 문제 해결 가이드](./troubleshooting.md)

---

이 참고 자료들은 지속적으로 업데이트되므로, 최신 정보는 각 공식 사이트를 확인하시기 바랍니다.

[← 메인으로](../README.md)