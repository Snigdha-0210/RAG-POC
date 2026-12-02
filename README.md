# RAG-POC

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-1.x-1C3C3C?logo=langchain&logoColor=white)](https://www.langchain.com/)
[![Scikit-learn](https://img.shields.io/badge/Retrieval-TF--IDF%20Cosine-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Groq](https://img.shields.io/badge/LLM-Groq%20API-F55036)](https://groq.com/)
[![Technical Report](https://img.shields.io/badge/Report-PDF-D93025?logo=adobeacrobatreader&logoColor=white)](RAG_POC_Report.pdf)

A hands-on **Retrieval-Augmented Generation (RAG) Proof of Concept** for PDF-based question answering. Built with **LangChain**, **PyPDF**, **Scikit-learn (TF-IDF + cosine similarity)**, and **Groq (`openai/gpt-oss-20b`)**, with strict grounding instructions to reduce hallucinations and abstain on out-of-scope queries.

> **Full Technical Report:** [RAG_POC_Report.pdf](RAG_POC_Report.pdf) &nbsp;|&nbsp; **Engineering Notes:** [POC_NOTES.md](POC_NOTES.md)

---

## Table of Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Retrieval & Grounding Pipeline](#retrieval--grounding-pipeline)
- [End-to-End Request Lifecycle](#end-to-end-request-lifecycle)
- [Repository Structure](#repository-structure)
- [Tech Stack](#tech-stack)
- [Preliminary Evaluation](#preliminary-evaluation)
- [Technical Report (PDF)](#technical-report-pdf)
- [Getting Started](#getting-started)
- [POC Roadmap](#poc-roadmap)
- [License](#license)

---

## Overview

This repository implements an end-to-end RAG baseline over `data/sample.pdf` (a 5-page reference guide on RAG POC concepts and workflow):

1. **PDF Ingestion Inspection (`ingest.py`)** — Demonstrates loading `data/sample.pdf` with `PyPDFLoader` and splitting pages into overlapping text chunks via `RecursiveCharacterTextSplitter`.
2. **End-to-End RAG Assistant (`embeddings.py`)** — Loads the PDF, splits it into 15 chunks (`chunk_size=800`, `chunk_overlap=120`), indexes chunks with `TfidfVectorizer`, applies targeted keyword expansion for Phase 8/9 queries, retrieves the top-5 chunks via `cosine_similarity`, and generates grounded answers using `ChatGroq(model="openai/gpt-oss-20b", temperature=0)`.

> **Why TF-IDF for the baseline?** As documented in [POC_NOTES.md](POC_NOTES.md), Windows Application Control blocked `torch_python.dll` for local PyTorch/HuggingFace embeddings and Chroma's default ONNX model download timed out. TF-IDF + cosine similarity provided an immediate, dependency-light lexical baseline to validate the full RAG loop.

---

## System Architecture

```mermaid
flowchart TB
    classDef implemented fill:#e6f4ea,stroke:#1e8e3e,stroke-width:2px,color:#0d652d
    classDef data fill:#fef7e0,stroke:#f9ab00,stroke-width:2px,color:#b06000
    classDef future fill:#e8f0fe,stroke:#1a73e8,stroke-width:2px,stroke-dasharray: 5 5,color:#174ea6

    subgraph ING["1. Offline Ingestion & Lexical Indexing"]
        direction TB
        PDF[("data/sample.pdf\n5 Pages")]:::data
        LOAD["PyPDFLoader\nExtract Page Text"]:::implemented
        SPLIT["RecursiveCharacterTextSplitter\nchunk_size=800 | chunk_overlap=120\n-> 15 Chunks"]:::implemented
        TFIDF["TfidfVectorizer\nFit Chunk Matrix"]:::implemented

        PDF --> LOAD --> SPLIT --> TFIDF
    end

    subgraph RET["2. Online Retrieval & Grounded Generation (embeddings.py)"]
        direction TB
        USER(["User Question"]):::data
        QEXP["Query Expansion\nPhase 8 / Phase 9 Keywords"]:::implemented
        QVEC["TF-IDF Query Transform"]:::implemented
        COS["Cosine Similarity\nTop-5 Chunks"]:::implemented
        PROMPT["Strict Grounded Prompt\nAnswer Only From Context"]:::implemented
        LLM["Groq LLM\nopenai/gpt-oss-20b, temp=0"]:::implemented
        OUT(["Grounded Answer or Safe Abstention\n+ Similarity Scores"]):::implemented

        USER --> QEXP --> QVEC --> COS --> PROMPT --> LLM --> OUT
    end

    subgraph NEXT["3. Future Iteration"]
        direction TB
        SEM["Semantic Embeddings + ChromaDB\nLarger Multi-PDF Eval Set"]:::future
    end

    TFIDF -->|"Chunk Vectors"| COS
    TFIDF -.->|"Upgrade Path"| SEM
```

---

## Retrieval & Grounding Pipeline

```mermaid
flowchart LR
    A["Question Input"] --> B{"Matches Phase 8\nor Phase 9?"}
    B -->|"Yes"| C["Append Domain Keywords\n(review/report/demo or go/iterate/stop)"]
    B -->|"No"| D["Keep Original Query"]
    C --> E["vectorizer.transform()"]
    D --> E
    E --> F["cosine_similarity()\nSelect Top-5 Chunks"]
    F --> G{"Answer Present\nin Top-5 Context?"}
    G -->|"Yes"| H["Concise Grounded Answer\n(No Unsupported Assumptions)"]
    G -->|"No"| I["Abstain:\n'I could not find that information\nin the provided document.'"]
```

---

## End-to-End Request Lifecycle

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant App as RAG CLI (embeddings.py)
    participant TFIDF as Scikit-learn TF-IDF
    participant Groq as Groq API (openai/gpt-oss-20b)

    rect rgb(235, 248, 239)
        Note over App,TFIDF: Startup Indexing
        App->>App: Load .env (GROQ_API_KEY) & data/sample.pdf
        App->>App: Split into 15 chunks (800 chars, 120 overlap)
        App->>TFIDF: fit_transform(texts) -> chunk_vectors
    end

    rect rgb(238, 244, 255)
        Note over User,Groq: Interactive Q&A Loop
        User->>App: Enter question
        App->>App: Apply Phase 8/9 query expansion (if matched)
        App->>TFIDF: Transform query & compute cosine similarity
        TFIDF-->>App: Top-5 chunks + similarity scores
        App->>Groq: Send strict system prompt + top-5 context + question
        Groq-->>App: Grounded answer or abstention
        App-->>User: Print answer & top-5 chunk similarity scores
    end
```

---

## Repository Structure

```text
RAG-POC/
├── data/
│   └── sample.pdf          # Sample 5-page PDF on RAG POC concepts & workflow
├── ingest.py               # Standalone PDF loading & chunking inspection script
├── embeddings.py           # End-to-end TF-IDF retrieval + Groq LLM Q&A assistant
├── RAG_POC_Report.pdf      # Formal 5-page technical report with architecture diagram
├── POC_NOTES.md            # Development notes & baseline architecture decisions
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template (GROQ_API_KEY)
├── .gitignore              # Excludes .env, venv/, __pycache__/, local DBs & caches
├── LICENSE                 # MIT License
└── README.md               # Project documentation & Mermaid architecture diagrams
```

---

## Tech Stack

| Component | Technology / Package | Role |
| :--- | :--- | :--- |
| **Language** | Python 3.12 | Core runtime |
| **Document Loader** | `langchain-community` (`PyPDFLoader`) + `pypdf` | Extracts text page-by-page from PDF files |
| **Text Splitting** | `langchain-text-splitters` (`RecursiveCharacterTextSplitter`) | Splits documents into overlapping chunks (`800` / `120`) |
| **Retrieval** | `scikit-learn` (`TfidfVectorizer`, `cosine_similarity`) | Lexical vectorization and top-5 similarity ranking |
| **LLM & Prompting** | `langchain-groq` (`ChatGroq` — `openai/gpt-oss-20b`), `langchain-core` | Grounded answer generation and abstention |
| **Configuration** | `python-dotenv` | Loads `GROQ_API_KEY` from `.env` |

---

## Preliminary Evaluation

Tested on a small 6-question evaluation set (`chunk_size=800`, `chunk_overlap=120`, `top_k=5`, strict grounded prompt):

| Test Question | Expected Behaviour | Observed Result |
| :--- | :--- | :--- |
| *What are the outputs of Phase 7?* | Identify test results, examples, and observations | Pass — accurate & concise |
| *What happens during Phase 8?* | Explain review and presentation stage | Pass — concise, no unsupported additions |
| *What are the three possible decisions in Phase 9?* | Retrieve and explain Go, Iterate, and Stop | Pass — accurate |
| *What should a team do if its RAG POC fails?* | Explain iterate or stop decision | Pass — accurate |
| *What is the purpose of chunk overlap?* | Abstain (not explained in `sample.pdf`) | Pass — abstained |
| *Who won the 2024 Olympics?* | Abstain (out of scope) | Pass — abstained |

> See [RAG_POC_Report.pdf](RAG_POC_Report.pdf) for full implementation details, observations, and limitations.

---

## Technical Report (PDF)

A formatted 5-page technical report documenting the full POC—Introduction, Problem Statement, Objectives, Technologies Used, System Architecture (with flowchart diagram), Implementation Details, Testing & Evaluation, Observations, Limitations, Conclusion, and Future Improvements—is included directly in the repository:

- **View in GitHub:** [RAG_POC_Report.pdf](RAG_POC_Report.pdf)
- **Direct Download (PDF):** [Download RAG_POC_Report.pdf](https://github.com/Snigdha-0210/RAG-POC/raw/main/RAG_POC_Report.pdf)

| Document | Format | Description |
| :--- | :--- | :--- |
| [RAG_POC_Report.pdf](RAG_POC_Report.pdf) | PDF (5 pages) | Complete RAG POC Technical Report & Architecture Diagram |
| [POC_NOTES.md](POC_NOTES.md) | Markdown | Development notes, environment findings & baseline decisions |

---

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/Snigdha-0210/RAG-POC.git
cd RAG-POC
```

### 2. Create & Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Copy `.env.example` to `.env` and add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

### 5. Run Document Ingestion Check (Optional)

```bash
python ingest.py
```

### 6. Run the RAG Assistant

```bash
python embeddings.py
```

Type any question about `data/sample.pdf` at the prompt, or type `exit` to quit.

---

## POC Roadmap

- [x] **Step 1:** PDF document loading and recursive text chunking (`ingest.py`)
- [x] **Step 2:** TF-IDF lexical retrieval & cosine similarity baseline (`embeddings.py`)
- [x] **Step 3:** Groq LLM integration (`openai/gpt-oss-20b`) with strict grounded prompting
- [x] **Step 4:** Chunking (`800/120`), `top_k=5`, query expansion tuning & POC report ([RAG_POC_Report.pdf](RAG_POC_Report.pdf))
- [ ] **Step 5:** Multi-PDF support, golden test set evaluation, and semantic embeddings / ChromaDB comparison

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
