# Chapter 2: 설치와 환경 설정

## 학습 목표

이 장을 마치면 다음을 할 수 있게 됩니다:
- LangChain과 LangGraph 설치하기
- 개발 환경 구성하기
- API 키 설정 및 관리하기
- 프로젝트 구조 설정하기

## 2.1 시스템 요구사항

### 최소 요구사항

- **Python**: 3.8 이상 (3.10+ 권장)
- **메모리**: 4GB RAM 이상
- **디스크**: 1GB 이상의 여유 공간
- **운영체제**: Windows 10+, macOS 10.14+, Linux (Ubuntu 18.04+)

### 권장 개발 도구

- **IDE**: VS Code, PyCharm
- **패키지 관리**: pip, conda, poetry
- **버전 관리**: Git

## 2.2 Python 환경 설정

### 가상 환경 생성

```bash
# venv 사용
python -m venv langchain-env

# 활성화 (Windows)
langchain-env\Scripts\activate

# 활성화 (macOS/Linux)
source langchain-env/bin/activate

# conda 사용 (선택사항)
conda create -n langchain-env python=3.10
conda activate langchain-env
```

### Poetry 사용 (권장)

```bash
# Poetry 설치
curl -sSL https://install.python-poetry.org | python3 -

# 프로젝트 초기화
poetry new langchain-project
cd langchain-project

# 의존성 추가
poetry add langchain langchain-openai langgraph
```

## 2.3 패키지 설치

### 기본 설치

```bash
# 기본 패키지
pip install langchain langchain-openai langgraph

# 추가 의존성
pip install python-dotenv chromadb tiktoken
```

### 전체 설치 (모든 통합 포함)

```bash
# 모든 통합 패키지 포함
pip install 'langchain[all]'

# 특정 통합만 설치
pip install 'langchain[openai,anthropic]'
```

### requirements.txt 생성

```txt
langchain==0.1.0
langchain-openai==0.0.2
langgraph==0.0.20
python-dotenv==1.0.0
chromadb==0.4.22
tiktoken==0.5.2
pandas==2.1.4
numpy==1.26.3
```

## 2.4 API 키 설정

### 환경 변수 파일 생성

`.env` 파일 생성:

```bash
# OpenAI
OPENAI_API_KEY=sk-...

# Anthropic (선택사항)
ANTHROPIC_API_KEY=sk-ant-...

# Google AI (선택사항)
GOOGLE_API_KEY=...

# LangSmith (추적용, 선택사항)
LANGCHAIN_TRACING_V2=true
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
LANGCHAIN_API_KEY=ls__...
LANGCHAIN_PROJECT=my-project
```

### Python에서 환경 변수 로드

```python
import os
from dotenv import load_dotenv

# .env 파일 로드
load_dotenv()

# API 키 확인
openai_api_key = os.getenv("OPENAI_API_KEY")
if not openai_api_key:
    raise ValueError("OPENAI_API_KEY가 설정되지 않았습니다!")
```

## 2.5 프로젝트 구조

### 권장 프로젝트 구조

```
langchain-project/
├── .env                    # 환경 변수
├── .gitignore             # Git 무시 파일
├── README.md              # 프로젝트 설명
├── requirements.txt       # 의존성 목록
├── pyproject.toml        # Poetry 설정 (선택사항)
├── src/
│   ├── __init__.py
│   ├── chains/           # LangChain 체인
│   │   ├── __init__.py
│   │   └── basic_chain.py
│   ├── graphs/           # LangGraph 워크플로우
│   │   ├── __init__.py
│   │   └── workflow.py
│   ├── agents/           # 에이전트
│   │   ├── __init__.py
│   │   └── research_agent.py
│   ├── tools/            # 커스텀 도구
│   │   ├── __init__.py
│   │   └── custom_tool.py
│   └── utils/            # 유틸리티 함수
│       ├── __init__.py
│       └── helpers.py
├── tests/                # 테스트
│   ├── __init__.py
│   ├── test_chains.py
│   └── test_graphs.py
├── notebooks/            # Jupyter 노트북
│   └── experiments.ipynb
└── data/                 # 데이터 파일
    └── sample.txt
```

### .gitignore 설정

```gitignore
# 환경 변수
.env
.env.local

# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
env/
venv/
ENV/

# IDE
.vscode/
.idea/
*.swp
*.swo

# Jupyter
.ipynb_checkpoints/

# 데이터
data/
*.db
*.sqlite

# 로그
logs/
*.log

# macOS
.DS_Store
```

## 2.6 개발 환경 설정

### VS Code 설정

`.vscode/settings.json`:

```json
{
    "python.defaultInterpreterPath": "${workspaceFolder}/venv/bin/python",
    "python.linting.enabled": true,
    "python.linting.pylintEnabled": true,
    "python.formatting.provider": "black",
    "editor.formatOnSave": true,
    "python.testing.pytestEnabled": true
}
```

### 개발 도구 설치

```bash
# 코드 포맷터
pip install black isort

# 린터
pip install pylint flake8

# 테스트
pip install pytest pytest-cov pytest-asyncio

# 타입 체크
pip install mypy
```

## 2.7 설치 확인

### 설치 테스트 스크립트

```python
# test_installation.py
import sys
print(f"Python 버전: {sys.version}")

try:
    import langchain
    print(f"LangChain 버전: {langchain.__version__}")
except ImportError:
    print("LangChain이 설치되지 않았습니다!")

try:
    import langgraph
    print(f"LangGraph 버전: {langgraph.__version__}")
except ImportError:
    print("LangGraph가 설치되지 않았습니다!")

try:
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI()
    response = llm.invoke("Say 'Installation successful!'")
    print(f"OpenAI 연결 성공: {response.content}")
except Exception as e:
    print(f"OpenAI 연결 실패: {e}")
```

### Jupyter 환경 설정

```bash
# Jupyter 설치
pip install jupyter ipykernel

# 커널 등록
python -m ipykernel install --user --name langchain-env

# Jupyter 실행
jupyter notebook
```

## 2.8 Docker 환경 (선택사항)

### Dockerfile

```dockerfile
FROM python:3.10-slim

WORKDIR /app

# 시스템 의존성
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Python 의존성
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 애플리케이션 코드
COPY . .

# 환경 변수
ENV PYTHONPATH=/app

CMD ["python", "src/main.py"]
```

### docker-compose.yml

```yaml
version: '3.8'

services:
  app:
    build: .
    volumes:
      - .:/app
    env_file:
      - .env
    ports:
      - "8000:8000"
    
  # 벡터 DB (선택사항)
  chroma:
    image: chromadb/chroma
    ports:
      - "8001:8000"
    volumes:
      - chroma_data:/chroma/chroma

volumes:
  chroma_data:
```

## 2.9 문제 해결

### 일반적인 문제와 해결책

#### 1. pip 설치 오류

```bash
# pip 업그레이드
python -m pip install --upgrade pip

# 캐시 정리
pip cache purge
```

#### 2. OpenAI API 키 오류

```python
# API 키 디버깅
import os
print(f"API Key exists: {'OPENAI_API_KEY' in os.environ}")
print(f"API Key length: {len(os.getenv('OPENAI_API_KEY', ''))}")
```

#### 3. 메모리 부족

```python
# 청크 크기 조정
from langchain.text_splitter import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,  # 작게 조정
    chunk_overlap=200
)
```

## 실습 과제

1. 가상 환경 생성 및 패키지 설치
2. .env 파일 생성 및 API 키 설정
3. 프로젝트 구조 생성
4. 설치 테스트 스크립트 실행
5. 첫 번째 LLM 호출 테스트

## 요약

- Python 3.8+ 환경에서 가상 환경 사용 권장
- pip 또는 poetry를 통한 패키지 설치
- 환경 변수를 통한 안전한 API 키 관리
- 체계적인 프로젝트 구조로 확장성 확보
- 개발 도구 설정으로 생산성 향상

## 다음 장 예고

다음 장에서는 LangChain을 사용하여 첫 번째 체인을 만들고, 프롬프트 템플릿, LLM, 출력 파서를 연결하는 방법을 배워보겠습니다.

---

[← 이전: Chapter 1](chapter01.md) | [다음: Chapter 3 →](chapter03.md)