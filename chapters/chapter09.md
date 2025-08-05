# Chapter 9: RAG 시스템 구축

## 학습 목표

이 장을 마치면 다음을 할 수 있게 됩니다:
- RAG(Retrieval-Augmented Generation)의 개념 이해하기
- Naive RAG에서 Modular RAG로 발전시키기
- LangGraph를 활용한 고급 RAG 시스템 구축하기
- RAG 시스템 최적화 및 평가하기

## 9.1 RAG란 무엇인가?

### RAG의 핵심 개념

```python
# 기존 LLM의 한계
def traditional_llm_limitations():
    """LLM만 사용할 때의 문제점"""
    # 1. 학습 데이터 시점까지의 정보만 보유
    # 2. 최신 정보 부족
    # 3. 도메인 특화 지식 부족
    # 4. 환각(Hallucination) 문제

# RAG의 해결책
def rag_solution():
    """RAG = Retrieval(검색) + Augmented(증강) + Generation(생성)"""
    # 1. 외부 지식 베이스에서 관련 정보 검색
    # 2. 검색된 정보로 컨텍스트 증강
    # 3. 증강된 컨텍스트로 정확한 답변 생성
```

### RAG 아키텍처 개요

```python
from typing import List, Dict, Any
from langchain.vectorstores import Chroma
from langchain.embeddings import OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI

class BasicRAGArchitecture:
    """기본 RAG 아키텍처"""
    
    def __init__(self):
        # 구성 요소
        self.embeddings = OpenAIEmbeddings()
        self.vectorstore = None
        self.llm = ChatOpenAI(temperature=0)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
    
    def index_documents(self, documents: List[str]):
        """문서 인덱싱"""
        # 1. 문서 분할
        chunks = []
        for doc in documents:
            splits = self.text_splitter.split_text(doc)
            chunks.extend(splits)
        
        # 2. 임베딩 및 저장
        self.vectorstore = Chroma.from_texts(
            texts=chunks,
            embedding=self.embeddings
        )
    
    def retrieve_and_generate(self, query: str) -> str:
        """검색 및 생성"""
        # 1. 관련 문서 검색
        relevant_docs = self.vectorstore.similarity_search(query, k=4)
        
        # 2. 컨텍스트 구성
        context = "\n\n".join([doc.page_content for doc in relevant_docs])
        
        # 3. 프롬프트 생성
        prompt = f"""
        Based on the following context, answer the question.
        
        Context:
        {context}
        
        Question: {query}
        
        Answer:
        """
        
        # 4. 답변 생성
        response = self.llm.invoke(prompt)
        return response.content
```

## 9.2 Naive RAG 구현

### 간단한 RAG 시스템

```python
from langchain.chains import RetrievalQA
from langchain.document_loaders import TextLoader, PDFLoader
from langchain.indexes import VectorstoreIndexCreator

class NaiveRAG:
    """Naive RAG 구현"""
    
    def __init__(self):
        self.llm = ChatOpenAI(temperature=0)
        self.embeddings = OpenAIEmbeddings()
        self.qa_chain = None
    
    def load_and_index(self, file_paths: List[str]):
        """문서 로드 및 인덱싱"""
        # 문서 로더 선택
        loaders = []
        for path in file_paths:
            if path.endswith('.pdf'):
                loaders.append(PDFLoader(path))
            else:
                loaders.append(TextLoader(path))
        
        # 인덱스 생성
        index = VectorstoreIndexCreator(
            embedding=self.embeddings,
            text_splitter=RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=100
            )
        ).from_loaders(loaders)
        
        # QA 체인 생성
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=index.vectorstore.as_retriever(),
            return_source_documents=True
        )
    
    def query(self, question: str) -> Dict[str, Any]:
        """질의 응답"""
        if not self.qa_chain:
            raise ValueError("Documents not indexed yet!")
        
        result = self.qa_chain({"query": question})
        
        return {
            "answer": result["result"],
            "source_documents": result["source_documents"]
        }

# 사용 예제
naive_rag = NaiveRAG()
naive_rag.load_and_index(["document1.pdf", "document2.txt"])
result = naive_rag.query("What is the main topic of the documents?")
print(result["answer"])
```

### Naive RAG의 한계

```python
def naive_rag_limitations():
    """Naive RAG의 문제점"""
    problems = {
        "retrieval_quality": "단순 유사도 검색으로 정확도 한계",
        "context_length": "고정된 청크 크기로 인한 정보 손실",
        "no_reranking": "검색 결과 재순위화 없음",
        "no_query_understanding": "쿼리 의도 파악 부족",
        "hallucination": "관련 없는 정보로 인한 환각",
        "no_citation": "출처 추적 어려움"
    }
    return problems
```

## 9.3 Modular RAG with LangGraph

### Modular RAG 아키텍처

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Dict, Annotated
import operator

class ModularRAGState(TypedDict):
    query: str
    rewritten_query: str
    search_queries: List[str]
    retrieved_documents: List[Dict]
    filtered_documents: List[Dict]
    reranked_documents: List[Dict]
    answer: str
    citations: List[str]
    confidence_score: float

class ModularRAG:
    """모듈형 RAG 시스템"""
    
    def __init__(self):
        self.llm = ChatOpenAI(temperature=0)
        self.embeddings = OpenAIEmbeddings()
        self.workflow = self._build_workflow()
    
    def _build_workflow(self) -> StateGraph:
        workflow = StateGraph(ModularRAGState)
        
        # 노드 추가
        workflow.add_node("query_understanding", self.understand_query)
        workflow.add_node("query_rewriting", self.rewrite_query)
        workflow.add_node("multi_query_generation", self.generate_multi_queries)
        workflow.add_node("retrieval", self.retrieve_documents)
        workflow.add_node("filtering", self.filter_documents)
        workflow.add_node("reranking", self.rerank_documents)
        workflow.add_node("answer_generation", self.generate_answer)
        workflow.add_node("citation_extraction", self.extract_citations)
        workflow.add_node("confidence_scoring", self.score_confidence)
        
        # 플로우 설정
        workflow.set_entry_point("query_understanding")
        workflow.add_edge("query_understanding", "query_rewriting")
        workflow.add_edge("query_rewriting", "multi_query_generation")
        workflow.add_edge("multi_query_generation", "retrieval")
        workflow.add_edge("retrieval", "filtering")
        workflow.add_edge("filtering", "reranking")
        workflow.add_edge("reranking", "answer_generation")
        workflow.add_edge("answer_generation", "citation_extraction")
        workflow.add_edge("citation_extraction", "confidence_scoring")
        workflow.add_edge("confidence_scoring", END)
        
        return workflow.compile()
    
    def understand_query(self, state: ModularRAGState) -> Dict:
        """쿼리 이해 및 분석"""
        query = state["query"]
        
        understanding_prompt = f"""
        Analyze this query and identify:
        1. Main intent
        2. Key entities
        3. Required information type
        4. Complexity level
        
        Query: {query}
        """
        
        analysis = self.llm.invoke(understanding_prompt).content
        
        return {"query_analysis": analysis}
    
    def rewrite_query(self, state: ModularRAGState) -> Dict:
        """쿼리 재작성"""
        query = state["query"]
        
        rewrite_prompt = f"""
        Rewrite this query to be more specific and searchable.
        Focus on key terms and remove ambiguity.
        
        Original: {query}
        Rewritten:
        """
        
        rewritten = self.llm.invoke(rewrite_prompt).content
        
        return {"rewritten_query": rewritten}
    
    def generate_multi_queries(self, state: ModularRAGState) -> Dict:
        """다중 쿼리 생성"""
        rewritten_query = state["rewritten_query"]
        
        multi_query_prompt = f"""
        Generate 3 different search queries for this question.
        Each query should approach the topic from a different angle.
        
        Main query: {rewritten_query}
        
        1.
        2.
        3.
        """
        
        response = self.llm.invoke(multi_query_prompt).content
        queries = [q.strip() for q in response.split("\n") if q.strip() and q[0].isdigit()]
        
        return {"search_queries": queries}
    
    def retrieve_documents(self, state: ModularRAGState) -> Dict:
        """문서 검색"""
        queries = state["search_queries"]
        all_docs = []
        
        for query in queries:
            # 각 쿼리로 검색
            docs = self.vectorstore.similarity_search_with_score(query, k=3)
            for doc, score in docs:
                all_docs.append({
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "score": score,
                    "query": query
                })
        
        # 중복 제거
        unique_docs = self._deduplicate_documents(all_docs)
        
        return {"retrieved_documents": unique_docs}
    
    def filter_documents(self, state: ModularRAGState) -> Dict:
        """문서 필터링"""
        documents = state["retrieved_documents"]
        query = state["query"]
        
        filtered = []
        for doc in documents:
            # 관련성 검증
            relevance_prompt = f"""
            Is this document relevant to the query?
            Query: {query}
            Document: {doc['content'][:500]}
            
            Answer with YES or NO and a brief explanation.
            """
            
            response = self.llm.invoke(relevance_prompt).content
            
            if "YES" in response.upper():
                doc["relevance_explanation"] = response
                filtered.append(doc)
        
        return {"filtered_documents": filtered}
    
    def rerank_documents(self, state: ModularRAGState) -> Dict:
        """문서 재순위화"""
        documents = state["filtered_documents"]
        query = state["query"]
        
        # 각 문서에 대한 관련성 점수 계산
        for doc in documents:
            score_prompt = f"""
            Rate the relevance of this document to the query on a scale of 0-10.
            
            Query: {query}
            Document: {doc['content'][:500]}
            
            Score:
            """
            
            score_response = self.llm.invoke(score_prompt).content
            try:
                relevance_score = float(score_response.strip())
            except:
                relevance_score = 5.0
            
            doc["rerank_score"] = relevance_score
        
        # 점수로 정렬
        reranked = sorted(documents, key=lambda x: x["rerank_score"], reverse=True)
        
        # 상위 k개만 선택
        top_k = 5
        return {"reranked_documents": reranked[:top_k]}
    
    def generate_answer(self, state: ModularRAGState) -> Dict:
        """답변 생성"""
        documents = state["reranked_documents"]
        query = state["query"]
        
        # 컨텍스트 구성
        context = "\n\n".join([
            f"[Source {i+1}]: {doc['content']}"
            for i, doc in enumerate(documents)
        ])
        
        answer_prompt = f"""
        Based on the following sources, provide a comprehensive answer to the question.
        Include specific details and examples from the sources.
        
        Question: {query}
        
        Sources:
        {context}
        
        Answer:
        """
        
        answer = self.llm.invoke(answer_prompt).content
        
        return {"answer": answer}
    
    def extract_citations(self, state: ModularRAGState) -> Dict:
        """인용 추출"""
        answer = state["answer"]
        documents = state["reranked_documents"]
        
        citation_prompt = f"""
        Extract all citations from this answer and match them to source numbers.
        
        Answer: {answer}
        
        Available sources: {len(documents)}
        
        List each citation with its source number:
        """
        
        citations_response = self.llm.invoke(citation_prompt).content
        
        # 인용 파싱
        citations = []
        for line in citations_response.split("\n"):
            if line.strip() and any(char.isdigit() for char in line):
                citations.append(line.strip())
        
        return {"citations": citations}
    
    def score_confidence(self, state: ModularRAGState) -> Dict:
        """신뢰도 점수 계산"""
        documents = state["reranked_documents"]
        answer = state["answer"]
        
        # 다양한 요소 고려
        factors = {
            "document_quality": sum(doc["rerank_score"] for doc in documents) / len(documents) if documents else 0,
            "document_count": min(len(documents) / 5, 1.0),
            "answer_length": min(len(answer) / 500, 1.0),
            "citation_count": min(len(state.get("citations", [])) / 3, 1.0)
        }
        
        # 가중 평균
        weights = {
            "document_quality": 0.4,
            "document_count": 0.2,
            "answer_length": 0.2,
            "citation_count": 0.2
        }
        
        confidence_score = sum(
            factors[factor] * weights[factor]
            for factor in factors
        )
        
        return {"confidence_score": confidence_score}
    
    def _deduplicate_documents(self, documents: List[Dict]) -> List[Dict]:
        """문서 중복 제거"""
        seen = set()
        unique = []
        
        for doc in documents:
            # 내용의 해시를 기준으로 중복 체크
            content_hash = hash(doc["content"][:200])  # 앞부분만 해시
            
            if content_hash not in seen:
                seen.add(content_hash)
                unique.append(doc)
        
        return unique
```

## 9.4 고급 RAG 패턴

### Hybrid Search RAG

```python
class HybridSearchRAG:
    """하이브리드 검색을 사용하는 RAG"""
    
    def __init__(self):
        self.embeddings = OpenAIEmbeddings()
        self.bm25 = None  # BM25 검색기
        self.vectorstore = None
        
    def create_hybrid_retriever(self, documents: List[str]):
        """하이브리드 검색기 생성"""
        from rank_bm25 import BM25Okapi
        
        # 벡터 스토어 생성
        self.vectorstore = Chroma.from_texts(
            texts=documents,
            embedding=self.embeddings
        )
        
        # BM25 인덱스 생성
        tokenized_docs = [doc.lower().split() for doc in documents]
        self.bm25 = BM25Okapi(tokenized_docs)
        self.documents = documents
    
    def hybrid_search(self, query: str, k: int = 5) -> List[Dict]:
        """하이브리드 검색 수행"""
        # 1. 벡터 검색
        vector_results = self.vectorstore.similarity_search_with_score(query, k=k)
        
        # 2. BM25 검색
        tokenized_query = query.lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        
        # 상위 k개 선택
        top_indices = sorted(
            range(len(bm25_scores)),
            key=lambda i: bm25_scores[i],
            reverse=True
        )[:k]
        
        bm25_results = [
            {"content": self.documents[i], "score": bm25_scores[i]}
            for i in top_indices
        ]
        
        # 3. 결과 통합
        combined_results = self._combine_results(vector_results, bm25_results)
        
        return combined_results
    
    def _combine_results(self, vector_results: List, bm25_results: List) -> List[Dict]:
        """검색 결과 통합"""
        combined = {}
        
        # 벡터 검색 결과 추가
        for doc, score in vector_results:
            content = doc.page_content
            combined[content] = {
                "content": content,
                "vector_score": score,
                "bm25_score": 0,
                "metadata": doc.metadata
            }
        
        # BM25 결과 추가/업데이트
        for result in bm25_results:
            content = result["content"]
            if content in combined:
                combined[content]["bm25_score"] = result["score"]
            else:
                combined[content] = {
                    "content": content,
                    "vector_score": 0,
                    "bm25_score": result["score"],
                    "metadata": {}
                }
        
        # 종합 점수 계산
        for item in combined.values():
            # 정규화 및 가중 평균
            normalized_vector = 1 / (1 + item["vector_score"])  # 거리를 점수로 변환
            normalized_bm25 = item["bm25_score"] / 10  # BM25 점수 정규화
            
            item["combined_score"] = 0.6 * normalized_vector + 0.4 * normalized_bm25
        
        # 정렬 및 반환
        sorted_results = sorted(
            combined.values(),
            key=lambda x: x["combined_score"],
            reverse=True
        )
        
        return sorted_results
```

### Self-Reflective RAG

```python
class SelfReflectiveRAG:
    """자기 성찰적 RAG"""
    
    def __init__(self):
        self.llm = ChatOpenAI(temperature=0)
        self.workflow = self._build_workflow()
    
    def _build_workflow(self) -> StateGraph:
        workflow = StateGraph(ReflectiveRAGState)
        
        # 기본 RAG 노드
        workflow.add_node("retrieve", self.retrieve)
        workflow.add_node("generate", self.generate)
        
        # 성찰 노드
        workflow.add_node("evaluate_answer", self.evaluate_answer)
        workflow.add_node("identify_gaps", self.identify_gaps)
        workflow.add_node("refine_search", self.refine_search)
        workflow.add_node("regenerate", self.regenerate)
        
        # 플로우
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "generate")
        workflow.add_edge("generate", "evaluate_answer")
        
        # 조건부 라우팅
        workflow.add_conditional_edges(
            "evaluate_answer",
            self.should_refine,
            {
                "refine": "identify_gaps",
                "accept": END
            }
        )
        
        workflow.add_edge("identify_gaps", "refine_search")
        workflow.add_edge("refine_search", "regenerate")
        workflow.add_edge("regenerate", "evaluate_answer")
        
        return workflow.compile()
    
    def evaluate_answer(self, state: ReflectiveRAGState) -> Dict:
        """답변 품질 평가"""
        answer = state["answer"]
        query = state["query"]
        
        evaluation_prompt = f"""
        Evaluate this answer for the given query:
        
        Query: {query}
        Answer: {answer}
        
        Assess:
        1. Completeness (0-10)
        2. Accuracy (0-10)
        3. Clarity (0-10)
        4. Missing information
        5. Potential improvements
        
        Provide scores and detailed feedback.
        """
        
        evaluation = self.llm.invoke(evaluation_prompt).content
        
        # 점수 추출
        scores = self._extract_scores(evaluation)
        
        return {
            "evaluation": evaluation,
            "quality_scores": scores,
            "iteration_count": state.get("iteration_count", 0) + 1
        }
    
    def should_refine(self, state: ReflectiveRAGState) -> str:
        """개선 필요 여부 판단"""
        scores = state.get("quality_scores", {})
        iteration_count = state.get("iteration_count", 0)
        
        # 평균 점수 계산
        avg_score = sum(scores.values()) / len(scores) if scores else 0
        
        # 개선 조건
        if avg_score < 7 and iteration_count < 3:
            return "refine"
        else:
            return "accept"
    
    def identify_gaps(self, state: ReflectiveRAGState) -> Dict:
        """정보 격차 식별"""
        evaluation = state["evaluation"]
        answer = state["answer"]
        
        gap_prompt = f"""
        Based on this evaluation, identify specific information gaps:
        
        Evaluation: {evaluation}
        Current answer: {answer}
        
        List specific topics or details that need more information:
        """
        
        gaps = self.llm.invoke(gap_prompt).content
        
        return {"information_gaps": gaps}
    
    def refine_search(self, state: ReflectiveRAGState) -> Dict:
        """검색 전략 개선"""
        gaps = state["information_gaps"]
        original_query = state["query"]
        
        refined_queries = []
        
        # 각 격차에 대한 구체적인 쿼리 생성
        refine_prompt = f"""
        Create specific search queries to address these information gaps:
        
        Original query: {original_query}
        Information gaps: {gaps}
        
        Generate targeted queries:
        """
        
        refined = self.llm.invoke(refine_prompt).content
        
        return {"refined_queries": refined}
```

### Adaptive RAG

```python
class AdaptiveRAG:
    """적응형 RAG - 쿼리 유형에 따라 전략 변경"""
    
    def __init__(self):
        self.llm = ChatOpenAI(temperature=0)
        self.strategies = {
            "factual": FactualRAGStrategy(),
            "analytical": AnalyticalRAGStrategy(),
            "creative": CreativeRAGStrategy(),
            "comparative": ComparativeRAGStrategy()
        }
    
    def classify_query(self, query: str) -> str:
        """쿼리 유형 분류"""
        classification_prompt = f"""
        Classify this query into one of these types:
        - factual: Looking for specific facts or information
        - analytical: Requiring analysis or interpretation
        - creative: Needing creative or generative response
        - comparative: Comparing multiple items or concepts
        
        Query: {query}
        
        Type:
        """
        
        query_type = self.llm.invoke(classification_prompt).content.strip().lower()
        
        # 유효성 확인
        if query_type not in self.strategies:
            query_type = "factual"  # 기본값
        
        return query_type
    
    def process_query(self, query: str) -> Dict:
        """쿼리 처리"""
        # 1. 쿼리 유형 분류
        query_type = self.classify_query(query)
        
        # 2. 적절한 전략 선택
        strategy = self.strategies[query_type]
        
        # 3. 전략 실행
        result = strategy.execute(query)
        
        # 4. 메타데이터 추가
        result["query_type"] = query_type
        result["strategy_used"] = strategy.__class__.__name__
        
        return result

class FactualRAGStrategy:
    """사실 확인 RAG 전략"""
    
    def execute(self, query: str) -> Dict:
        # 정확성 중심 검색
        # 다중 소스 검증
        # 인용 강조
        pass

class AnalyticalRAGStrategy:
    """분석적 RAG 전략"""
    
    def execute(self, query: str) -> Dict:
        # 깊이 있는 검색
        # 다각도 분석
        # 인사이트 도출
        pass
```

## 9.5 RAG 시스템 최적화

### 청크 최적화

```python
class OptimizedChunking:
    """최적화된 문서 청킹"""
    
    def __init__(self):
        self.llm = ChatOpenAI(temperature=0)
    
    def semantic_chunking(self, text: str) -> List[str]:
        """의미 기반 청킹"""
        # 문장 분리
        sentences = text.split('.')
        
        chunks = []
        current_chunk = []
        current_size = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            # 의미적 경계 확인
            if current_chunk and self._is_semantic_boundary(
                ' '.join(current_chunk),
                sentence
            ):
                chunks.append(' '.join(current_chunk) + '.')
                current_chunk = [sentence]
                current_size = len(sentence)
            else:
                current_chunk.append(sentence)
                current_size += len(sentence)
                
                # 크기 제한 확인
                if current_size > 1000:
                    chunks.append(' '.join(current_chunk) + '.')
                    current_chunk = []
                    current_size = 0
        
        if current_chunk:
            chunks.append(' '.join(current_chunk) + '.')
        
        return chunks
    
    def _is_semantic_boundary(self, current_text: str, new_sentence: str) -> bool:
        """의미적 경계 판단"""
        prompt = f"""
        Determine if there's a semantic boundary between these texts:
        
        Current section: {current_text[-200:]}
        New sentence: {new_sentence}
        
        Is this a natural break point? (YES/NO)
        """
        
        response = self.llm.invoke(prompt).content
        return "YES" in response.upper()
    
    def sliding_window_chunks(self, text: str, chunk_size: int = 1000, overlap: int = 200):
        """슬라이딩 윈도우 청킹"""
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            
            # 문장 경계에서 자르기
            if end < len(text):
                last_period = chunk.rfind('.')
                if last_period > chunk_size * 0.8:
                    chunk = chunk[:last_period + 1]
                    end = start + last_period + 1
            
            chunks.append(chunk)
            start = end - overlap
        
        return chunks
```

### 임베딩 최적화

```python
class EmbeddingOptimization:
    """임베딩 최적화 기법"""
    
    def __init__(self):
        self.embeddings = OpenAIEmbeddings()
        self.cache = {}
    
    def get_embedding_with_cache(self, text: str) -> List[float]:
        """캐싱을 활용한 임베딩"""
        # 텍스트 정규화
        normalized_text = text.strip().lower()
        
        # 캐시 확인
        if normalized_text in self.cache:
            return self.cache[normalized_text]
        
        # 새 임베딩 생성
        embedding = self.embeddings.embed_query(normalized_text)
        
        # 캐시 저장 (LRU 정책)
        if len(self.cache) > 10000:
            # 가장 오래된 항목 제거
            oldest_key = next(iter(self.cache))
            del self.cache[oldest_key]
        
        self.cache[normalized_text] = embedding
        
        return embedding
    
    def batch_embed_with_retry(self, texts: List[str], batch_size: int = 100) -> List[List[float]]:
        """배치 임베딩 with 재시도"""
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            
            # 재시도 로직
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    embeddings = self.embeddings.embed_documents(batch)
                    all_embeddings.extend(embeddings)
                    break
                except Exception as e:
                    if attempt == max_retries - 1:
                        raise e
                    time.sleep(2 ** attempt)  # 지수 백오프
        
        return all_embeddings
```

### 검색 최적화

```python
class RetrievalOptimization:
    """검색 최적화"""
    
    def __init__(self, vectorstore):
        self.vectorstore = vectorstore
        self.llm = ChatOpenAI(temperature=0)
    
    def multi_stage_retrieval(self, query: str) -> List[Document]:
        """다단계 검색"""
        # 1단계: 초기 검색 (넓은 범위)
        initial_results = self.vectorstore.similarity_search(query, k=20)
        
        # 2단계: 재순위화
        reranked = self.rerank_with_cross_encoder(query, initial_results)
        
        # 3단계: 다양성 확보
        diverse_results = self.ensure_diversity(reranked[:10])
        
        return diverse_results
    
    def rerank_with_cross_encoder(self, query: str, documents: List[Document]) -> List[Document]:
        """Cross-encoder를 사용한 재순위화"""
        # 실제로는 cross-encoder 모델 사용
        # 여기서는 LLM으로 시뮬레이션
        
        scored_docs = []
        for doc in documents:
            score_prompt = f"""
            Score the relevance of this document to the query (0-10):
            Query: {query}
            Document: {doc.page_content[:500]}
            Score:
            """
            
            score = float(self.llm.invoke(score_prompt).content.strip())
            scored_docs.append((doc, score))
        
        # 점수순 정렬
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        return [doc for doc, _ in scored_docs]
    
    def ensure_diversity(self, documents: List[Document], diversity_threshold: float = 0.7) -> List[Document]:
        """검색 결과 다양성 확보"""
        diverse_docs = []
        
        for doc in documents:
            # 기존 문서들과의 유사도 확인
            is_diverse = True
            
            for selected_doc in diverse_docs:
                similarity = self._calculate_similarity(
                    doc.page_content,
                    selected_doc.page_content
                )
                
                if similarity > diversity_threshold:
                    is_diverse = False
                    break
            
            if is_diverse:
                diverse_docs.append(doc)
        
        return diverse_docs
    
    def _calculate_similarity(self, text1: str, text2: str) -> float:
        """텍스트 유사도 계산"""
        # 간단한 Jaccard 유사도
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        return len(intersection) / len(union) if union else 0
```

## 9.6 RAG 평가 시스템

### RAG 평가 메트릭

```python
class RAGEvaluator:
    """RAG 시스템 평가"""
    
    def __init__(self):
        self.llm = ChatOpenAI(temperature=0)
    
    def evaluate_rag_system(self, test_cases: List[Dict]) -> Dict:
        """종합적인 RAG 평가"""
        metrics = {
            "relevance": [],
            "accuracy": [],
            "completeness": [],
            "coherence": [],
            "latency": []
        }
        
        for test_case in test_cases:
            query = test_case["query"]
            expected_answer = test_case.get("expected_answer", "")
            
            # 시간 측정
            start_time = time.time()
            result = self.rag_system.process(query)
            latency = time.time() - start_time
            
            # 각 메트릭 평가
            metrics["relevance"].append(self.evaluate_relevance(query, result))
            metrics["accuracy"].append(self.evaluate_accuracy(result, expected_answer))
            metrics["completeness"].append(self.evaluate_completeness(query, result))
            metrics["coherence"].append(self.evaluate_coherence(result))
            metrics["latency"].append(latency)
        
        # 평균 계산
        avg_metrics = {
            metric: sum(scores) / len(scores)
            for metric, scores in metrics.items()
        }
        
        return avg_metrics
    
    def evaluate_relevance(self, query: str, result: Dict) -> float:
        """관련성 평가"""
        prompt = f"""
        Evaluate the relevance of this answer to the query (0-10):
        
        Query: {query}
        Answer: {result['answer']}
        Sources used: {len(result.get('sources', []))}
        
        Score:
        """
        
        score = float(self.llm.invoke(prompt).content.strip())
        return score / 10
    
    def evaluate_accuracy(self, result: Dict, expected: str) -> float:
        """정확도 평가"""
        if not expected:
            return 1.0  # 정답이 없으면 스킵
        
        prompt = f"""
        Compare these answers for factual accuracy (0-10):
        
        Generated answer: {result['answer']}
        Expected answer: {expected}
        
        Score:
        """
        
        score = float(self.llm.invoke(prompt).content.strip())
        return score / 10
    
    def evaluate_completeness(self, query: str, result: Dict) -> float:
        """완전성 평가"""
        prompt = f"""
        Evaluate how completely this answer addresses the query (0-10):
        
        Query: {query}
        Answer: {result['answer']}
        
        Consider:
        - Are all aspects of the question answered?
        - Is important information missing?
        - Is the depth appropriate?
        
        Score:
        """
        
        score = float(self.llm.invoke(prompt).content.strip())
        return score / 10
    
    def evaluate_coherence(self, result: Dict) -> float:
        """일관성 평가"""
        prompt = f"""
        Evaluate the coherence and readability of this answer (0-10):
        
        Answer: {result['answer']}
        
        Consider:
        - Logical flow
        - Clear structure
        - Consistent style
        - No contradictions
        
        Score:
        """
        
        score = float(self.llm.invoke(prompt).content.strip())
        return score / 10
```

## 실습 프로젝트: 종합 RAG 시스템

```python
class ComprehensiveRAGSystem:
    """종합적인 RAG 시스템"""
    
    def __init__(self):
        self.llm = ChatOpenAI(temperature=0)
        self.embeddings = OpenAIEmbeddings()
        self.workflow = self._build_comprehensive_workflow()
        
    def _build_comprehensive_workflow(self) -> StateGraph:
        workflow = StateGraph(ComprehensiveRAGState)
        
        # 전처리 단계
        workflow.add_node("query_analysis", self.analyze_query)
        workflow.add_node("query_expansion", self.expand_query)
        
        # 검색 단계
        workflow.add_node("hybrid_search", self.hybrid_search)
        workflow.add_node("semantic_reranking", self.semantic_reranking)
        
        # 생성 단계
        workflow.add_node("context_compression", self.compress_context)
        workflow.add_node("answer_generation", self.generate_answer)
        
        # 후처리 단계
        workflow.add_node("fact_checking", self.fact_check)
        workflow.add_node("citation_formatting", self.format_citations)
        workflow.add_node("quality_assurance", self.quality_assurance)
        
        # 플로우 정의
        workflow.set_entry_point("query_analysis")
        workflow.add_edge("query_analysis", "query_expansion")
        workflow.add_edge("query_expansion", "hybrid_search")
        workflow.add_edge("hybrid_search", "semantic_reranking")
        workflow.add_edge("semantic_reranking", "context_compression")
        workflow.add_edge("context_compression", "answer_generation")
        workflow.add_edge("answer_generation", "fact_checking")
        workflow.add_edge("fact_checking", "citation_formatting")
        workflow.add_edge("citation_formatting", "quality_assurance")
        
        # 품질 보증 후 조건부 라우팅
        workflow.add_conditional_edges(
            "quality_assurance",
            self.quality_decision,
            {
                "accept": END,
                "regenerate": "answer_generation",
                "research_more": "hybrid_search"
            }
        )
        
        return workflow.compile()
    
    def process_query(self, query: str, documents: List[str]) -> Dict:
        """쿼리 처리"""
        # 문서 인덱싱
        self.index_documents(documents)
        
        # 워크플로우 실행
        initial_state = {
            "query": query,
            "timestamp": datetime.now(),
            "iteration": 0
        }
        
        result = self.workflow.invoke(initial_state)
        
        return self.format_final_response(result)
    
    def format_final_response(self, state: Dict) -> Dict:
        """최종 응답 포맷팅"""
        return {
            "answer": state["answer"],
            "confidence": state["confidence_score"],
            "citations": state["formatted_citations"],
            "sources": state["reranked_documents"][:5],
            "metadata": {
                "processing_time": (datetime.now() - state["timestamp"]).total_seconds(),
                "iterations": state["iteration"],
                "strategy_used": state.get("search_strategy", "hybrid")
            }
        }

# 사용 예제
rag_system = ComprehensiveRAGSystem()

# 문서 준비
documents = [
    "LangChain is a framework for developing applications powered by language models.",
    "LangGraph extends LangChain with stateful, multi-agent capabilities.",
    # ... 더 많은 문서
]

# 쿼리 처리
result = rag_system.process_query(
    "How does LangGraph improve upon LangChain?",
    documents
)

print(f"Answer: {result['answer']}")
print(f"Confidence: {result['confidence']:.2f}")
print(f"Citations: {result['citations']}")
```

## 실습 과제

1. 도메인 특화 RAG 시스템 구축 (의료, 법률, 금융 등)
2. 다국어 RAG 시스템 개발
3. 실시간 업데이트가 가능한 동적 RAG 구현
4. 멀티모달 RAG (텍스트 + 이미지) 시스템 구축
5. RAG 시스템 A/B 테스팅 프레임워크 개발

## 요약

- RAG는 검색과 생성을 결합하여 LLM의 한계를 극복
- Naive RAG는 간단하지만 한계가 있음
- Modular RAG는 각 단계를 최적화하여 성능 향상
- LangGraph를 활용하면 복잡한 RAG 워크플로우 구현 가능
- 하이브리드 검색, 재순위화, 자기 성찰 등 고급 기법 활용
- 청킹, 임베딩, 검색 최적화로 성능 개선
- 체계적인 평가 시스템으로 RAG 품질 보증

## 다음 장 예고

다음 장에서는 프로덕션 환경에 LangChain과 LangGraph 애플리케이션을 배포하는 방법을 다루겠습니다. 확장성, 모니터링, 보안 등 실제 운영에 필요한 모든 요소를 살펴보겠습니다.

---

[← 이전: Chapter 8](chapter08.md) | [다음: Chapter 10 →](chapter10.md)