# RAG-POC

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-1.x-1C3C3C?logo=langchain&logoColor=white)](https://www.langchain.com/)
[![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-FF6F00)](https://www.trychroma.com/)

A hands-on **Retrieval-Augmented Generation (RAG) Proof of Concept** demonstrating step-by-step document ingestion, recursive text chunking, and local vector embedding generation over PDF documents using **LangChain** and **ChromaDB**.

---

## Table of Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Ingestion & Embedding Pipeline](#ingestion--embedding-pipeline)
- [End-to-End Request Lifecycle](#end-to-end-request-lifecycle)
- [Repository Structure](#repository-structure)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
- [POC Roadmap](#poc-roadmap)
- [License](#license)

---

## Overview

This repository implements the foundational building blocks of a modular RAG pipeline in incremental, easy-to-follow Python scripts:

1. **PDF Ingestion & Chunking (`ingest.py`)** — Loads `data/sample.pdf` (a 5-page reference guide on RAG POC concepts and workflow) using `PyPDFLoader` and splits it into 21 overlapping passages via `RecursiveCharacterTextSplitter` (`chunk_size=500`, `chunk_overlap=50`).
2. **Vector Embedding Generation (`embeddings.py`)** — Converts parsed document chunks into dense semantic vector representations using ChromaDB's `DefaultEmbeddingFunction()` (`ONNXMiniLM_L6_V2`).

---

## System Architecture

The diagram below illustrates the full RAG POC architecture, highlighting **currently implemented** modules alongside the **planned retrieval & generation** layers.

```mermaid
flowchart TB
    classDef implemented fill:#e6f4ea,stroke:#1e8e3e,stroke-width:2px,color:#0d652d
    classDef planned fill:#e8f0fe,stroke:#1a73e8,stroke-width:2px,stroke-dasharray: 5 5,color:#174ea6
    classDef data fill:#fef7e0,stroke:#f9ab00,stroke-width:2px,color:#b06000

    subgraph ING["1. Offline Ingestion & Embedding Pipeline"]
        direction TB
        PDF[("data/sample.pdf\n(5 Pages)")]:::data
        LOAD["PyPDFLoader\n(ingest.py)"]:::implemented
        SPLIT["RecursiveCharacterTextSplitter\nchunk_size=500 | overlap=50\n-> 21 Chunks"]:::implemented
        EMB["Chroma DefaultEmbeddingFunction\nONNX MiniLM-L6-v2\n(embeddings.py)"]:::implemented

        PDF --> LOAD --> SPLIT --> EMB
    end

    subgraph VEC["2. Vector Storage Layer"]
        direction TB
        CHROMA[("ChromaDB Collection\nPersistent Vector Index")]:::planned
    end

    subgraph RET["3. Online Retrieval & Generation Pipeline"]
        direction TB
        USER(["User Question"]):::data
        QEMB["Query Embedding\n(Same Embedding Space)"]:::planned
        SEARCH["Top-k Similarity Search"]:::planned
        PROMPT["Prompt Augmentation\n(Query + Retrieved Chunks)"]:::planned
        LLM["LLM Inference\n(LangChain + Groq)"]:::planned
        UI(["Grounded Answer\n(CLI / Streamlit UI)"]):::planned

        USER --> QEMB --> SEARCH --> PROMPT --> LLM --> UI
    end

    EMB --> CHROMA
    CHROMA -.->|"Top-k Relevant Chunks"| SEARCH
```

> **Legend:** Solid green boxes represent implemented modules in this repository; dashed blue boxes represent the next planned RAG stages.

---

## Ingestion & Embedding Pipeline

Detailed module-level data flow across `ingest.py` and `embeddings.py`:

```mermaid
flowchart LR
    A["data/sample.pdf\n5 Pages"] -->|"PyPDFLoader.load()"| B["Document Objects\n5 Page Documents"]
    B -->|"RecursiveCharacterTextSplitter\nchunk_size=500, chunk_overlap=50"| C["Text Chunks\n21 Overlapping Chunks"]
    C -->|"ingest.py"| D["Console Inspection\nChunk Count & Content"]
    C -->|"embeddings.py\nDefaultEmbeddingFunction()"| E["Dense Embedding Vector\nchunk[0].page_content"]
    E --> F["Vector Inspection\nDimensions & First 10 Values"]
```

---

## End-to-End Request Lifecycle

Sequence of interactions from document indexing through grounded question answering:

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Ingest as Ingestion (ingest.py)
    participant Embed as Embedding Model (ONNX MiniLM)
    participant VectorDB as ChromaDB (Vector Store)
    participant LLM as LLM (Groq / LangChain)

    rect rgb(235, 248, 239)
        Note over Ingest,Embed: Phase 1 - Document Parsing & Vectorization (Implemented)
        Ingest->>Ingest: Load data/sample.pdf via PyPDFLoader
        Ingest->>Ingest: Split into 21 chunks (500 chars, 50 overlap)
        Ingest->>Embed: Pass chunk text to DefaultEmbeddingFunction()
        Embed-->>Ingest: Return dense embedding vector
    end

    rect rgb(238, 244, 255)
        Note over User,LLM: Phase 2 - Indexing, Retrieval & Generation (Next Phase)
        Embed->>VectorDB: Store chunk text, metadata & embeddings
        User->>VectorDB: Submit natural language query
        VectorDB-->>LLM: Retrieve top-k most similar chunks
        LLM-->>User: Generate answer grounded in retrieved context
    end
```

---

## Repository Structure

```text
RAG-POC/
├── data/
│   └── sample.pdf          # Sample 5-page PDF on RAG POC concepts & workflow
├── ingest.py               # Loads PDF and splits text into overlapping chunks
├── embeddings.py           # Generates vector embeddings using ChromaDB DefaultEmbeddingFunction
├── requirements.txt        # Python dependencies for ingestion, embeddings & full RAG stack
├── .gitignore              # Excludes virtual environments, caches, secrets & local DBs
├── LICENSE                 # MIT License
└── README.md               # Project documentation & architecture diagrams
```

---

## Tech Stack

| Component | Technology / Package | Role |
| :--- | :--- | :--- |
| **Language** | Python 3.12 | Core runtime |
| **Document Loader** | `langchain-community` (`PyPDFLoader`) + `pypdf` | Extracts text page-by-page from PDF files |
| **Text Splitting** | `langchain-text-splitters` (`RecursiveCharacterTextSplitter`) | Splits documents into overlapping chunks |
| **Embeddings** | `chromadb` (`DefaultEmbeddingFunction` / `onnxruntime`) | Generates local dense text embeddings |
| **Extended Stack** | `langchain`, `langchain-chroma`, `langchain-groq`, `langchain-huggingface`, `sentence-transformers`, `streamlit` | Pre-configured dependencies for vector persistence, LLM inference, and UI |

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

### 4. Run Document Ingestion & Chunking

```bash
python ingest.py
```

Expected output:
```text
PDF loaded successfully!
Total pages: 5

Total chunks created: 21

--- Chunk 1 ---
...
```

### 5. Run Embedding Generation

> **Note:** On the first run, ChromaDB downloads the local ONNX `all-MiniLM-L6-v2` embedding model weights (requires internet access once, then runs locally from cache).

```bash
python embeddings.py
```

Expected output:
```text
Embedding generated successfully!
Vector dimensions: <dim>
First 10 values: [...]
```

---

## POC Roadmap

- [x] **Step 1:** PDF document loading and recursive text chunking (`ingest.py`)
- [x] **Step 2:** Local embedding vector generation (`embeddings.py`)
- [ ] **Step 3:** Persist all chunk embeddings into a ChromaDB vector store (`langchain-chroma`)
- [ ] **Step 4:** Build similarity search retriever & LLM QA chain (`langchain-groq`)
- [ ] **Step 5:** Add interactive chat interface (`streamlit`) and golden test set evaluation

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
