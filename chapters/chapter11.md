# Chapter 11: 실전 프로젝트

## 학습 목표

이 장을 마치면 다음을 할 수 있게 됩니다:
- 완전한 AI 애플리케이션 설계하고 구현하기
- 실전 프로젝트의 아키텍처 패턴 이해하기
- 성능 최적화와 확장성 고려하기
- 실제 서비스 배포 경험 쌓기

## 11.1 프로젝트 개요: AI 연구 어시스턴트

### 프로젝트 요구사항

```python
"""
AI 연구 어시스턴트 요구사항:
1. 연구 논문 검색 및 요약
2. 연구 주제별 인사이트 생성
3. 참고문헌 관리
4. 협업 기능 (댓글, 공유)
5. 다국어 지원
"""

from typing import TypedDict, List, Dict, Optional, Annotated
from langgraph.graph import StateGraph, END
from langchain_core.messages import BaseMessage
import operator

class ResearchState(TypedDict):
    query: str
    papers: List[Dict]
    summaries: Dict[str, str]
    insights: List[str]
    references: List[Dict]
    language: str
    user_id: str
    collaboration: Dict[str, List]
```

### 시스템 아키텍처

```python
class ResearchAssistantArchitecture:
    """
    멀티 에이전트 연구 어시스턴트 아키텍처
    """
    
    def __init__(self):
        self.components = {
            "search_agent": "논문 검색 전문가",
            "summarizer_agent": "논문 요약 전문가",
            "insight_agent": "인사이트 생성 전문가",
            "reference_agent": "참고문헌 관리자",
            "translation_agent": "다국어 번역가"
        }
        
        self.databases = {
            "vector_store": "논문 임베딩 저장소",
            "metadata_store": "논문 메타데이터",
            "user_store": "사용자 정보 및 설정",
            "collaboration_store": "협업 데이터"
        }
        
        self.apis = {
            "arxiv": "arXiv API",
            "pubmed": "PubMed API",
            "semantic_scholar": "Semantic Scholar API",
            "crossref": "CrossRef API"
        }
```

## 11.2 핵심 컴포넌트 구현

### 논문 검색 에이전트

```python
from langchain.tools import Tool
from langchain.chains import LLMChain
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Chroma
import arxiv
import requests

class PaperSearchAgent:
    """논문 검색 전문 에이전트"""
    
    def __init__(self, llm, embeddings):
        self.llm = llm
        self.embeddings = embeddings
        self.vector_store = Chroma(
            collection_name="research_papers",
            embedding_function=embeddings
        )
        
    def search_arxiv(self, query: str, max_results: int = 10) -> List[Dict]:
        """arXiv에서 논문 검색"""
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance
        )
        
        papers = []
        for paper in search.results():
            papers.append({
                "title": paper.title,
                "authors": [author.name for author in paper.authors],
                "abstract": paper.summary,
                "url": paper.pdf_url,
                "published": paper.published,
                "categories": paper.categories,
                "arxiv_id": paper.get_short_id()
            })
        
        return papers
    
    def search_semantic_scholar(self, query: str) -> List[Dict]:
        """Semantic Scholar에서 논문 검색"""
        url = "https://api.semanticscholar.org/graph/v1/paper/search"
        params = {
            "query": query,
            "limit": 10,
            "fields": "title,authors,abstract,url,year,citationCount"
        }
        
        response = requests.get(url, params=params)
        if response.status_code == 200:
            data = response.json()
            return data.get("data", [])
        return []
    
    def hybrid_search(self, query: str) -> List[Dict]:
        """하이브리드 검색 (키워드 + 시맨틱)"""
        # 키워드 검색
        keyword_results = self.search_arxiv(query)
        
        # 시맨틱 검색
        query_embedding = self.embeddings.embed_query(query)
        semantic_results = self.vector_store.similarity_search_with_score(
            query_embedding, k=10
        )
        
        # 결과 통합 및 랭킹
        combined_results = self._merge_and_rank(
            keyword_results, 
            semantic_results
        )
        
        return combined_results
    
    def _merge_and_rank(self, keyword_results, semantic_results):
        """검색 결과 통합 및 재랭킹"""
        # 점수 기반 통합 로직
        merged = {}
        
        # 키워드 검색 결과 처리
        for i, paper in enumerate(keyword_results):
            paper_id = paper.get("arxiv_id", paper["title"])
            merged[paper_id] = {
                **paper,
                "keyword_score": 1.0 - (i / len(keyword_results)),
                "semantic_score": 0
            }
        
        # 시맨틱 검색 결과 처리
        for doc, score in semantic_results:
            paper_id = doc.metadata.get("arxiv_id", doc.metadata["title"])
            if paper_id in merged:
                merged[paper_id]["semantic_score"] = score
            else:
                merged[paper_id] = {
                    **doc.metadata,
                    "keyword_score": 0,
                    "semantic_score": score
                }
        
        # 최종 점수 계산 및 정렬
        for paper in merged.values():
            paper["final_score"] = (
                0.4 * paper["keyword_score"] + 
                0.6 * paper["semantic_score"]
            )
        
        return sorted(
            merged.values(), 
            key=lambda x: x["final_score"], 
            reverse=True
        )
```

### 논문 요약 에이전트

```python
class PaperSummarizerAgent:
    """논문 요약 전문 에이전트"""
    
    def __init__(self, llm):
        self.llm = llm
        self.summary_types = {
            "abstract": "간단 요약 (1-2 문단)",
            "detailed": "상세 요약 (5-6 문단)",
            "technical": "기술적 요약 (핵심 방법론 중심)",
            "layman": "일반인 요약 (전문용어 최소화)"
        }
    
    def summarize_paper(
        self, 
        paper: Dict, 
        summary_type: str = "detailed"
    ) -> str:
        """논문 요약 생성"""
        
        prompt = self._create_summary_prompt(paper, summary_type)
        summary = self.llm.invoke(prompt).content
        
        # 요약 품질 검증
        if self._validate_summary(summary, paper):
            return summary
        else:
            # 재시도 로직
            return self._retry_summary(paper, summary_type)
    
    def _create_summary_prompt(self, paper: Dict, summary_type: str) -> str:
        """요약 프롬프트 생성"""
        
        style_guide = self.summary_types[summary_type]
        
        return f"""
        Please summarize the following research paper.
        
        Title: {paper['title']}
        Authors: {', '.join(paper.get('authors', []))}
        Abstract: {paper.get('abstract', '')}
        
        Summary Style: {style_guide}
        
        Focus on:
        1. Main research question
        2. Methodology
        3. Key findings
        4. Significance and implications
        
        Summary:
        """
    
    def batch_summarize(
        self, 
        papers: List[Dict], 
        summary_type: str = "abstract"
    ) -> Dict[str, str]:
        """배치 요약 처리"""
        summaries = {}
        
        # 병렬 처리를 위한 준비
        from concurrent.futures import ThreadPoolExecutor
        
        def summarize_single(paper):
            paper_id = paper.get("arxiv_id", paper["title"])
            summary = self.summarize_paper(paper, summary_type)
            return paper_id, summary
        
        # 병렬 실행
        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = [
                executor.submit(summarize_single, paper) 
                for paper in papers
            ]
            
            for future in futures:
                paper_id, summary = future.result()
                summaries[paper_id] = summary
        
        return summaries
    
    def create_comparative_summary(self, papers: List[Dict]) -> str:
        """여러 논문의 비교 요약"""
        
        prompt = f"""
        Compare and contrast the following research papers:
        
        {self._format_papers_for_comparison(papers)}
        
        Create a comparative analysis covering:
        1. Common themes and approaches
        2. Different methodologies
        3. Contrasting findings
        4. Relative strengths and weaknesses
        5. Combined implications for the field
        """
        
        return self.llm.invoke(prompt).content
```

### 인사이트 생성 에이전트

```python
class InsightGeneratorAgent:
    """연구 인사이트 생성 에이전트"""
    
    def __init__(self, llm):
        self.llm = llm
        self.insight_templates = {
            "trends": "연구 트렌드 분석",
            "gaps": "연구 공백 발견",
            "opportunities": "연구 기회 제안",
            "connections": "연구 간 연결점 발견",
            "applications": "실용적 응용 방안"
        }
    
    def generate_insights(
        self, 
        papers: List[Dict], 
        summaries: Dict[str, str],
        insight_type: str = "all"
    ) -> List[Dict]:
        """연구 인사이트 생성"""
        
        insights = []
        
        if insight_type == "all":
            for itype in self.insight_templates:
                insight = self._generate_specific_insight(
                    papers, summaries, itype
                )
                insights.append({
                    "type": itype,
                    "content": insight,
                    "confidence": self._calculate_confidence(insight)
                })
        else:
            insight = self._generate_specific_insight(
                papers, summaries, insight_type
            )
            insights.append({
                "type": insight_type,
                "content": insight,
                "confidence": self._calculate_confidence(insight)
            })
        
        return insights
    
    def _generate_specific_insight(
        self, 
        papers: List[Dict], 
        summaries: Dict[str, str],
        insight_type: str
    ) -> str:
        """특정 유형의 인사이트 생성"""
        
        context = self._prepare_context(papers, summaries)
        
        prompts = {
            "trends": f"""
            Analyze the research trends from these papers:
            {context}
            
            Identify:
            1. Emerging research directions
            2. Popular methodologies
            3. Shifting focus areas
            4. Timeline of developments
            """,
            
            "gaps": f"""
            Identify research gaps from these papers:
            {context}
            
            Look for:
            1. Unaddressed questions
            2. Methodological limitations
            3. Missing connections
            4. Understudied areas
            """,
            
            "opportunities": f"""
            Suggest research opportunities based on these papers:
            {context}
            
            Propose:
            1. Novel research questions
            2. Innovative methodologies
            3. Interdisciplinary connections
            4. Practical applications
            """
        }
        
        prompt = prompts.get(insight_type, prompts["trends"])
        return self.llm.invoke(prompt).content
    
    def create_research_roadmap(
        self, 
        insights: List[Dict], 
        user_interests: List[str]
    ) -> Dict:
        """연구 로드맵 생성"""
        
        prompt = f"""
        Based on the following insights and user interests, 
        create a research roadmap:
        
        Insights:
        {self._format_insights(insights)}
        
        User Interests:
        {', '.join(user_interests)}
        
        Create a roadmap with:
        1. Short-term goals (3-6 months)
        2. Medium-term goals (6-12 months)
        3. Long-term vision (1-3 years)
        4. Key milestones
        5. Required resources and skills
        """
        
        roadmap_text = self.llm.invoke(prompt).content
        
        # 구조화된 로드맵으로 변환
        return self._parse_roadmap(roadmap_text)
```

### 참고문헌 관리 에이전트

```python
import bibtexparser
from typing import List, Dict

class ReferenceManagerAgent:
    """참고문헌 관리 에이전트"""
    
    def __init__(self):
        self.citation_styles = {
            "apa": self._format_apa,
            "mla": self._format_mla,
            "chicago": self._format_chicago,
            "ieee": self._format_ieee
        }
    
    def extract_references(self, paper_text: str) -> List[Dict]:
        """논문에서 참고문헌 추출"""
        # 정규식으로 참고문헌 섹션 찾기
        import re
        
        ref_pattern = r"References\s*\n(.*?)(?=\n\n|\Z)"
        ref_match = re.search(ref_pattern, paper_text, re.DOTALL | re.IGNORECASE)
        
        if ref_match:
            ref_text = ref_match.group(1)
            return self._parse_references(ref_text)
        
        return []
    
    def generate_citation(
        self, 
        paper: Dict, 
        style: str = "apa"
    ) -> str:
        """인용 형식 생성"""
        
        formatter = self.citation_styles.get(style, self._format_apa)
        return formatter(paper)
    
    def _format_apa(self, paper: Dict) -> str:
        """APA 스타일 인용"""
        authors = paper.get("authors", [])
        year = paper.get("published", "").split("-")[0]
        title = paper.get("title", "")
        
        # 저자 포맷팅
        if len(authors) == 1:
            author_str = authors[0]
        elif len(authors) == 2:
            author_str = f"{authors[0]} & {authors[1]}"
        else:
            author_str = f"{authors[0]} et al."
        
        return f"{author_str} ({year}). {title}."
    
    def create_bibliography(
        self, 
        papers: List[Dict], 
        style: str = "apa",
        group_by: str = None
    ) -> str:
        """참고문헌 목록 생성"""
        
        citations = []
        
        if group_by:
            # 그룹별로 정리
            grouped = self._group_papers(papers, group_by)
            
            for group, group_papers in grouped.items():
                citations.append(f"\n## {group}\n")
                for paper in sorted(group_papers, key=lambda x: x.get("published", "")):
                    citations.append(self.generate_citation(paper, style))
        else:
            # 전체 목록
            for paper in sorted(papers, key=lambda x: x.get("published", "")):
                citations.append(self.generate_citation(paper, style))
        
        return "\n".join(citations)
    
    def export_bibtex(self, papers: List[Dict]) -> str:
        """BibTeX 형식으로 내보내기"""
        
        bibtex_entries = []
        
        for i, paper in enumerate(papers):
            entry = f"""
@article{{{paper.get('arxiv_id', f'paper{i}')},
    title={{{paper.get('title', '')}}},
    author={{{' and '.join(paper.get('authors', []))}}},
    year={{{paper.get('published', '').split('-')[0]}}},
    url={{{paper.get('url', '')}}},
    abstract={{{paper.get('abstract', '')}}}
}}"""
            bibtex_entries.append(entry)
        
        return "\n".join(bibtex_entries)
```

## 11.3 통합 워크플로우 구현

### 메인 워크플로우

```python
class ResearchAssistantWorkflow:
    """통합 연구 어시스턴트 워크플로우"""
    
    def __init__(self, llm, embeddings):
        self.llm = llm
        self.embeddings = embeddings
        
        # 에이전트 초기화
        self.search_agent = PaperSearchAgent(llm, embeddings)
        self.summarizer_agent = PaperSummarizerAgent(llm)
        self.insight_agent = InsightGeneratorAgent(llm)
        self.reference_agent = ReferenceManagerAgent()
        
        # 워크플로우 설정
        self.workflow = StateGraph(ResearchState)
        self._setup_workflow()
    
    def _setup_workflow(self):
        """워크플로우 구성"""
        
        # 노드 추가
        self.workflow.add_node("search", self.search_papers)
        self.workflow.add_node("summarize", self.summarize_papers)
        self.workflow.add_node("generate_insights", self.generate_insights)
        self.workflow.add_node("manage_references", self.manage_references)
        self.workflow.add_node("translate", self.translate_results)
        self.workflow.add_node("collaborate", self.handle_collaboration)
        
        # 엣지 설정
        self.workflow.set_entry_point("search")
        self.workflow.add_edge("search", "summarize")
        self.workflow.add_edge("summarize", "generate_insights")
        self.workflow.add_edge("generate_insights", "manage_references")
        
        # 조건부 엣지
        self.workflow.add_conditional_edges(
            "manage_references",
            self.check_translation_needed,
            {
                "translate": "translate",
                "collaborate": "collaborate",
                "end": END
            }
        )
        
        self.workflow.add_edge("translate", "collaborate")
        self.workflow.add_edge("collaborate", END)
    
    def search_papers(self, state: ResearchState) -> Dict:
        """논문 검색 노드"""
        query = state["query"]
        
        # 하이브리드 검색 수행
        papers = self.search_agent.hybrid_search(query)
        
        # 검색 결과 필터링 및 랭킹
        filtered_papers = self._filter_papers(papers, state)
        
        return {"papers": filtered_papers[:10]}  # 상위 10개
    
    def summarize_papers(self, state: ResearchState) -> Dict:
        """논문 요약 노드"""
        papers = state["papers"]
        
        # 배치 요약 생성
        summaries = self.summarizer_agent.batch_summarize(
            papers, 
            summary_type="detailed"
        )
        
        # 비교 요약 추가
        if len(papers) > 1:
            comparative = self.summarizer_agent.create_comparative_summary(papers)
            summaries["comparative"] = comparative
        
        return {"summaries": summaries}
    
    def generate_insights(self, state: ResearchState) -> Dict:
        """인사이트 생성 노드"""
        papers = state["papers"]
        summaries = state["summaries"]
        
        # 다양한 인사이트 생성
        insights = self.insight_agent.generate_insights(
            papers, 
            summaries, 
            insight_type="all"
        )
        
        # 사용자 관심사 기반 로드맵 생성
        user_interests = self._get_user_interests(state["user_id"])
        if user_interests:
            roadmap = self.insight_agent.create_research_roadmap(
                insights, 
                user_interests
            )
            insights.append({
                "type": "roadmap",
                "content": roadmap,
                "confidence": 0.85
            })
        
        return {"insights": insights}
    
    def manage_references(self, state: ResearchState) -> Dict:
        """참고문헌 관리 노드"""
        papers = state["papers"]
        
        references = []
        
        # 각 논문의 참고문헌 추출
        for paper in papers:
            # 논문 자체를 참고문헌으로 추가
            ref = {
                "citation": self.reference_agent.generate_citation(paper),
                "bibtex": self.reference_agent.export_bibtex([paper]),
                "paper_id": paper.get("arxiv_id", paper["title"])
            }
            references.append(ref)
        
        # 전체 참고문헌 목록 생성
        bibliography = self.reference_agent.create_bibliography(
            papers, 
            style="apa", 
            group_by="year"
        )
        
        return {
            "references": references,
            "bibliography": bibliography
        }
    
    def translate_results(self, state: ResearchState) -> Dict:
        """번역 노드"""
        target_language = state.get("language", "ko")
        
        if target_language == "en":
            return state  # 영어는 번역 불필요
        
        # 번역할 내용 수집
        to_translate = {
            "summaries": state["summaries"],
            "insights": [i["content"] for i in state["insights"]]
        }
        
        # 번역 수행
        translated = self._translate_content(to_translate, target_language)
        
        # 상태 업데이트
        state["summaries"].update(translated["summaries"])
        
        for i, insight in enumerate(state["insights"]):
            if i < len(translated["insights"]):
                insight["content_translated"] = translated["insights"][i]
        
        return state
    
    def handle_collaboration(self, state: ResearchState) -> Dict:
        """협업 처리 노드"""
        user_id = state["user_id"]
        
        # 협업 기능 처리
        collaboration = state.get("collaboration", {})
        
        # 공유 설정
        if "share_with" in collaboration:
            self._share_research(state, collaboration["share_with"])
        
        # 댓글 처리
        if "comments" in collaboration:
            self._process_comments(state, collaboration["comments"])
        
        # 버전 관리
        self._save_research_version(state)
        
        return {"collaboration": collaboration}
    
    def check_translation_needed(self, state: ResearchState) -> str:
        """번역 필요 여부 확인"""
        language = state.get("language", "en")
        
        if language != "en":
            return "translate"
        elif state.get("collaboration"):
            return "collaborate"
        else:
            return "end"
```

### 사용자 인터페이스

```python
from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel
from typing import Optional, List
import uvicorn

app = FastAPI(title="AI Research Assistant")

class ResearchRequest(BaseModel):
    query: str
    language: str = "en"
    summary_type: str = "detailed"
    max_papers: int = 10
    user_id: str

class ResearchResponse(BaseModel):
    papers: List[Dict]
    summaries: Dict[str, str]
    insights: List[Dict]
    references: List[Dict]
    bibliography: str

# 의존성 주입
def get_workflow():
    """워크플로우 인스턴스 반환"""
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    
    llm = ChatOpenAI(model="gpt-4")
    embeddings = OpenAIEmbeddings()
    
    workflow = ResearchAssistantWorkflow(llm, embeddings)
    return workflow.workflow.compile()

@app.post("/research", response_model=ResearchResponse)
async def conduct_research(
    request: ResearchRequest,
    workflow = Depends(get_workflow)
):
    """연구 수행 엔드포인트"""
    
    try:
        # 초기 상태 생성
        initial_state = {
            "query": request.query,
            "language": request.language,
            "user_id": request.user_id,
            "papers": [],
            "summaries": {},
            "insights": [],
            "references": []
        }
        
        # 워크플로우 실행
        result = await workflow.ainvoke(initial_state)
        
        return ResearchResponse(**result)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/research/{research_id}")
async def get_research(research_id: str):
    """저장된 연구 조회"""
    # 데이터베이스에서 연구 결과 조회
    pass

@app.post("/research/{research_id}/collaborate")
async def collaborate_on_research(
    research_id: str,
    collaboration_data: Dict
):
    """연구 협업"""
    # 협업 기능 처리
    pass

@app.websocket("/research/stream")
async def research_stream(websocket: WebSocket):
    """실시간 연구 진행 상황 스트리밍"""
    await websocket.accept()
    
    try:
        while True:
            # 연구 요청 수신
            data = await websocket.receive_json()
            
            # 스트리밍 워크플로우 실행
            workflow = get_workflow()
            
            async for chunk in workflow.astream(data):
                await websocket.send_json({
                    "type": "progress",
                    "data": chunk
                })
            
            # 완료 메시지
            await websocket.send_json({
                "type": "complete",
                "data": "Research completed"
            })
            
    except Exception as e:
        await websocket.send_json({
            "type": "error",
            "data": str(e)
        })
    finally:
        await websocket.close()
```

### 프론트엔드 예제

```typescript
// ResearchAssistant.tsx
import React, { useState, useEffect } from 'react';
import { useWebSocket } from 'react-use-websocket';

interface ResearchState {
    query: string;
    papers: any[];
    summaries: Record<string, string>;
    insights: any[];
    isLoading: boolean;
    progress: string;
}

const ResearchAssistant: React.FC = () => {
    const [state, setState] = useState<ResearchState>({
        query: '',
        papers: [],
        summaries: {},
        insights: [],
        isLoading: false,
        progress: ''
    });

    const { sendMessage, lastMessage } = useWebSocket(
        'ws://localhost:8000/research/stream'
    );

    useEffect(() => {
        if (lastMessage !== null) {
            const data = JSON.parse(lastMessage.data);
            
            if (data.type === 'progress') {
                setState(prev => ({
                    ...prev,
                    ...data.data,
                    progress: `Processing: ${Object.keys(data.data)[0]}`
                }));
            } else if (data.type === 'complete') {
                setState(prev => ({
                    ...prev,
                    isLoading: false,
                    progress: 'Research completed!'
                }));
            }
        }
    }, [lastMessage]);

    const handleResearch = () => {
        setState(prev => ({ ...prev, isLoading: true }));
        
        sendMessage(JSON.stringify({
            query: state.query,
            language: 'ko',
            user_id: 'user123'
        }));
    };

    return (
        <div className="research-assistant">
            <h1>AI Research Assistant</h1>
            
            <div className="search-section">
                <input
                    type="text"
                    value={state.query}
                    onChange={(e) => setState(prev => ({ 
                        ...prev, 
                        query: e.target.value 
                    }))}
                    placeholder="Enter research topic..."
                />
                <button 
                    onClick={handleResearch}
                    disabled={state.isLoading}
                >
                    {state.isLoading ? 'Researching...' : 'Research'}
                </button>
            </div>

            {state.isLoading && (
                <div className="progress">
                    <div className="spinner" />
                    <p>{state.progress}</p>
                </div>
            )}

            {state.papers.length > 0 && (
                <div className="results">
                    <h2>Found Papers</h2>
                    <PaperList papers={state.papers} />
                    
                    <h2>Summaries</h2>
                    <SummaryView summaries={state.summaries} />
                    
                    <h2>Insights</h2>
                    <InsightCards insights={state.insights} />
                </div>
            )}
        </div>
    );
};
```

## 11.4 성능 최적화

### 캐싱 전략

```python
from functools import lru_cache
from redis import Redis
import hashlib
import json

class ResearchCache:
    """연구 결과 캐싱"""
    
    def __init__(self, redis_url: str = "redis://localhost:6379"):
        self.redis = Redis.from_url(redis_url)
        self.ttl = 3600 * 24  # 24시간
    
    def get_cache_key(self, query: str, params: Dict) -> str:
        """캐시 키 생성"""
        data = f"{query}:{json.dumps(params, sort_keys=True)}"
        return hashlib.md5(data.encode()).hexdigest()
    
    def get(self, key: str) -> Optional[Dict]:
        """캐시에서 데이터 조회"""
        data = self.redis.get(key)
        if data:
            return json.loads(data)
        return None
    
    def set(self, key: str, value: Dict):
        """캐시에 데이터 저장"""
        self.redis.setex(
            key,
            self.ttl,
            json.dumps(value)
        )
    
    def invalidate_pattern(self, pattern: str):
        """패턴 기반 캐시 무효화"""
        for key in self.redis.scan_iter(f"{pattern}*"):
            self.redis.delete(key)

# 캐싱 데코레이터
def cache_research(func):
    """연구 결과 캐싱 데코레이터"""
    cache = ResearchCache()
    
    async def wrapper(state: ResearchState) -> Dict:
        # 캐시 키 생성
        cache_key = cache.get_cache_key(
            state["query"],
            {"language": state.get("language", "en")}
        )
        
        # 캐시 확인
        cached_result = cache.get(cache_key)
        if cached_result:
            return cached_result
        
        # 실제 함수 실행
        result = await func(state)
        
        # 결과 캐싱
        cache.set(cache_key, result)
        
        return result
    
    return wrapper
```

### 병렬 처리

```python
import asyncio
from concurrent.futures import ThreadPoolExecutor
import multiprocessing

class ParallelProcessor:
    """병렬 처리 관리자"""
    
    def __init__(self, max_workers: int = None):
        self.max_workers = max_workers or multiprocessing.cpu_count()
        self.executor = ThreadPoolExecutor(max_workers=self.max_workers)
    
    async def process_papers_parallel(
        self, 
        papers: List[Dict], 
        processor_func
    ) -> List:
        """논문 병렬 처리"""
        
        # 비동기 태스크 생성
        tasks = []
        for paper in papers:
            task = asyncio.create_task(
                self._process_in_executor(processor_func, paper)
            )
            tasks.append(task)
        
        # 모든 태스크 완료 대기
        results = await asyncio.gather(*tasks)
        
        return results
    
    async def _process_in_executor(self, func, *args):
        """실행자에서 함수 실행"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self.executor, 
            func, 
            *args
        )
    
    def batch_process(
        self, 
        items: List, 
        batch_size: int = 10
    ) -> Generator:
        """배치 처리"""
        for i in range(0, len(items), batch_size):
            yield items[i:i + batch_size]
```

## 11.5 모니터링과 분석

### 사용 분석

```python
from datetime import datetime
import pandas as pd
from typing import Dict, List

class UsageAnalytics:
    """사용 분석 시스템"""
    
    def __init__(self, db_connection):
        self.db = db_connection
    
    def track_query(self, user_id: str, query: str, results_count: int):
        """쿼리 추적"""
        self.db.execute("""
            INSERT INTO query_logs 
            (user_id, query, results_count, timestamp)
            VALUES (?, ?, ?, ?)
        """, (user_id, query, results_count, datetime.now()))
    
    def get_popular_topics(self, days: int = 7) -> List[Tuple[str, int]]:
        """인기 주제 분석"""
        query = """
            SELECT query, COUNT(*) as count
            FROM query_logs
            WHERE timestamp > datetime('now', '-{} days')
            GROUP BY query
            ORDER BY count DESC
            LIMIT 10
        """.format(days)
        
        return self.db.fetchall(query)
    
    def user_activity_report(self, user_id: str) -> Dict:
        """사용자 활동 리포트"""
        
        # 총 쿼리 수
        total_queries = self.db.fetchone("""
            SELECT COUNT(*) FROM query_logs WHERE user_id = ?
        """, (user_id,))[0]
        
        # 주요 관심 분야
        top_topics = self.db.fetchall("""
            SELECT query, COUNT(*) as count
            FROM query_logs
            WHERE user_id = ?
            GROUP BY query
            ORDER BY count DESC
            LIMIT 5
        """, (user_id,))
        
        # 시간대별 활동
        activity_by_hour = self.db.fetchall("""
            SELECT strftime('%H', timestamp) as hour, COUNT(*) as count
            FROM query_logs
            WHERE user_id = ?
            GROUP BY hour
            ORDER BY hour
        """, (user_id,))
        
        return {
            "total_queries": total_queries,
            "top_topics": top_topics,
            "activity_by_hour": activity_by_hour
        }
```

## 실습 프로젝트: 완전한 연구 어시스턴트 구축

```python
# main.py
import asyncio
from typing import Dict, List
import uvicorn

class CompleteResearchAssistant:
    """완전한 연구 어시스턴트 시스템"""
    
    def __init__(self):
        # 컴포넌트 초기화
        self.workflow = self._initialize_workflow()
        self.cache = ResearchCache()
        self.analytics = UsageAnalytics(db_connection)
        self.parallel_processor = ParallelProcessor()
    
    def _initialize_workflow(self):
        """워크플로우 초기화"""
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        
        llm = ChatOpenAI(model="gpt-4", temperature=0.3)
        embeddings = OpenAIEmbeddings()
        
        workflow = ResearchAssistantWorkflow(llm, embeddings)
        return workflow.workflow.compile()
    
    async def process_research_request(
        self, 
        request: ResearchRequest
    ) -> ResearchResponse:
        """연구 요청 처리"""
        
        # 캐시 확인
        cache_key = self.cache.get_cache_key(
            request.query, 
            {"language": request.language}
        )
        
        cached = self.cache.get(cache_key)
        if cached:
            return ResearchResponse(**cached)
        
        # 워크플로우 실행
        state = {
            "query": request.query,
            "language": request.language,
            "user_id": request.user_id,
            "papers": [],
            "summaries": {},
            "insights": [],
            "references": []
        }
        
        result = await self.workflow.ainvoke(state)
        
        # 결과 캐싱
        self.cache.set(cache_key, result)
        
        # 분석 추적
        self.analytics.track_query(
            request.user_id,
            request.query,
            len(result["papers"])
        )
        
        return ResearchResponse(**result)
    
    async def stream_research_progress(
        self, 
        request: ResearchRequest,
        websocket
    ):
        """연구 진행 상황 스트리밍"""
        
        state = {
            "query": request.query,
            "language": request.language,
            "user_id": request.user_id,
            "papers": [],
            "summaries": {},
            "insights": [],
            "references": []
        }
        
        # 스트리밍 실행
        async for chunk in self.workflow.astream(state):
            # 진행 상황 전송
            await websocket.send_json({
                "type": "progress",
                "data": chunk
            })
            
            # 약간의 지연으로 UI 업데이트 부드럽게
            await asyncio.sleep(0.1)
        
        # 완료 알림
        await websocket.send_json({
            "type": "complete",
            "data": state
        })

# FastAPI 앱 설정
app = FastAPI(
    title="AI Research Assistant",
    description="Comprehensive research assistant powered by LangGraph",
    version="1.0.0"
)

# 글로벌 어시스턴트 인스턴스
assistant = CompleteResearchAssistant()

@app.on_event("startup")
async def startup_event():
    """앱 시작 이벤트"""
    # 필요한 초기화 작업
    print("Research Assistant started successfully")

@app.post("/api/research")
async def research_endpoint(request: ResearchRequest):
    """메인 연구 엔드포인트"""
    return await assistant.process_research_request(request)

@app.websocket("/ws/research")
async def websocket_endpoint(websocket: WebSocket):
    """웹소켓 엔드포인트"""
    await websocket.accept()
    
    try:
        while True:
            data = await websocket.receive_json()
            request = ResearchRequest(**data)
            
            await assistant.stream_research_progress(
                request, 
                websocket
            )
            
    except Exception as e:
        await websocket.send_json({
            "type": "error",
            "message": str(e)
        })
    finally:
        await websocket.close()

@app.get("/api/analytics/popular-topics")
async def get_popular_topics(days: int = 7):
    """인기 주제 조회"""
    return assistant.analytics.get_popular_topics(days)

@app.get("/api/analytics/user/{user_id}")
async def get_user_analytics(user_id: str):
    """사용자 분석 조회"""
    return assistant.analytics.user_activity_report(user_id)

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
```

## 실습 과제

1. 논문 추천 시스템 추가 구현
2. 협업 기능 고도화 (실시간 편집, 버전 관리)
3. 다중 언어 지원 확장
4. 모바일 앱 개발
5. 기계학습 기반 쿼리 개선 시스템 구축

## 요약

- 실전 프로젝트를 통해 LangChain/LangGraph의 모든 기능 활용
- 멀티 에이전트 시스템으로 복잡한 작업 분산 처리
- 성능 최적화와 확장성을 고려한 설계
- 사용자 경험을 위한 실시간 피드백 구현
- 분석과 모니터링으로 지속적인 개선

## 다음 장 예고

다음 장에서는 LangChain과 LangGraph 개발의 베스트 프랙티스와 고급 패턴들을 종합적으로 정리하겠습니다.

---

[← 이전: Chapter 10](chapter10.md) | [다음: Chapter 12 →](chapter12.md)