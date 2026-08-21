# DeepCite — Research Paper Analysis Bot

**A Grounded Retrieval-Augmented Generation (RAG) System over Generative AI & Large Language Model Research Publications**

---

## 1. Project Overview
**DeepCite** is a production-grade, reproducible question-answering and analysis system designed to answer complex academic questions across foundational Generative AI research literature. The system guarantees factual grounding, provides verifiable **Top-3 supporting citations** (Paper Title, Page Number, Passage Quote), and strictly prevents hallucinations by rejecting questions not supported by the corpus.

---

## 2. Problem Statement
General conversational AI models frequently hallucinate mathematical formulations, invent non-existent citations, and extrapolate outside verified sources. In academic research, precision, exact page traceability, and factual attribution are essential. This project solves these challenges by combining dense semantic embeddings, BM25 keyword matching, ChromaDB vector indexing, and strict prompt engineering with Google Gemini LLM.

---

## 3. Key Objectives
- **Ingestion & Extraction:** Extract page-level text and metadata from benchmark research papers without document loss.
- **Exploratory Data Analysis:** Generate 5 statistical visualizations of pages, token distributions, and chunking profiles.
- **Chunking Benchmark:** Compare `RecursiveCharacterTextSplitter` against fixed-size chunking across multiple parameter configurations.
- **Embedding Benchmark:** Empirically evaluate 3 embedding models (`all-MiniLM-L6-v2`, `BAAI/bge-small-en-v1.5`, `models/text-embedding-004`) on latency, dimensionality, Hit Rate@3, and MRR.
- **Persistent Vector Storage:** Build and persist ChromaDB collections with complete page metadata.
- **Retrieval Benchmark:** Compare Dense Similarity, Maximal Marginal Relevance (MMR), and Hybrid (Dense + BM25) search.
- **Grounded Generation:** Enforce strict grounding and hallucination rejection with top-3 source attribution.
- **Interactive UI:** Deliver an interactive Streamlit web application with sub-30ms retrieval latency.

---

## 4. System Architecture

```mermaid
flowchart TD
    A[Research Papers in data/papers/] --> B[PyPDF Document Loader]
    B --> C[Page-Level Text & Metadata Extraction]
    C --> D[EDA Visualizations in outputs/figures/]
    C --> E[Recursive Chunking: 1000 chars, 200 overlap]
    E --> F[3-Model Embedding Benchmark]
    F --> G[Selected: all-MiniLM-L6-v2 384-dim]
    G --> H[(Persistent ChromaDB Store)]
    H --> I[Hybrid Retriever: Dense Cosine + BM25 Okapi]
    I --> J[Top-3 Relevant Context Chunks]
    J --> K[Grounded System Prompt]
    K --> L[Google Gemini LLM / Answer Generator]
    L --> M[Grounded Answer + Top-3 Sources]
    M --> N[Streamlit Web UI / Notebook]
```

---

## 5. Dataset Description
The system is built on 5 benchmark AI research publications placed in `data/papers/`:
1. **Attention Is All You Need** (*Vaswani et al., 2017*) — Transformer Architecture (15 pages)
2. **BERT: Pre-training of Deep Bidirectional Transformers** (*Devlin et al., 2018*) — Bidirectional MLM (16 pages)
3. **Dense Passage Retrieval for Open-Domain Question Answering** (*Karpukhin et al., 2020*) — Dual-Encoder Retrieval (13 pages)
4. **LoRA: Low-Rank Adaptation of Large Language Models** (*Hu et al., 2021*) — Parameter-Efficient Fine-Tuning (26 pages)
5. **Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks** (*Lewis et al., 2020*) — Hybrid RAG (19 pages)

**Corpus Summary:** 5 Papers | 89 Pages | 408 Chunks | 48,229 Words | 310,975 Characters

---

## 6. Technology Stack
- **Language & Runtime:** Python 3.11, Jupyter Notebook
- **Frameworks:** LangChain, LangChain-Community, LangChain-Core
- **Vector Database:** ChromaDB (Persistent local storage)
- **Keyword Search:** Rank-BM25 (BM25Okapi)
- **Embeddings:** Sentence-Transformers (`all-MiniLM-L6-v2`, `BAAI/bge-small-en-v1.5`)
- **LLM / Generation:** Google Gemini (`gemini-2.5-flash` / Google GenAI SDK)
- **Web UI:** Streamlit
- **Data & Evaluation:** pandas, numpy, scikit-learn, matplotlib
- **Presentations:** python-pptx

---

## 7. Project Structure
```
Research-Paper-Answer-Bot/
│
├── data/
│   ├── papers/                         # Benchmark research PDFs
│   │   ├── vaswani2017_attention.pdf
│   │   ├── devlin2018_bert.pdf
│   │   ├── karpukhin2020_dpr.pdf
│   │   ├── hu2021_lora.pdf
│   │   └── lewis2020_rag.pdf
│   ├── evaluation_questions.json       # 12+ multi-paper ground-truth questions
│   └── processed_chunks.json           # 408 structured text chunks with metadata
│
├── vectorstore/
│   └── chroma_db/                      # Persistent ChromaDB vector database
│
├── experiments/
│   ├── chunking_comparison.csv         # Chunking strategies comparison
│   ├── embedding_comparison.csv        # 3-model embedding benchmark
│   ├── retrieval_comparison.csv        # Dense vs MMR vs Hybrid retrieval
│   ├── retrieval_detailed_logs.csv     # Per-query retrieval ranks and latency
│   ├── rag_evaluation_results.csv      # End-to-end RAG answer evaluation
│   ├── experiment_log.csv              # Comprehensive experiment tracker
│   └── selected_embeddings.npy         # Precomputed numpy embedding matrix
│
├── outputs/
│   └── figures/                        # 5 Publication-quality EDA visualizations
│       ├── 01_pages_per_paper.png
│       ├── 02_text_length_per_paper.png
│       ├── 03_word_distribution_per_page.png
│       ├── 04_chunks_per_paper.png
│       └── 05_chunk_size_distribution.png
│
├── presentation/
│   └── Research_Paper_Answer_Bot.pptx  # 12-slide capstone presentation deck
│
├── capstone.ipynb                      # Complete 17-section executable notebook
├── app.py                              # Streamlit web application
├── evaluate_rag.py                     # End-to-end RAG evaluation script
├── run_retrieval_experiments.py        # Retrieval benchmark script
├── requirements.txt                    # Project dependencies
├── viva_questions.md                   # Comprehensive viva voce defense guide
├── .env.example                        # API key template
├── .gitignore                          # Git ignore configuration
└── README.md                           # Project documentation
```

---

## 8. Installation & Setup

### Step 1: Clone the repository & enter directory
```bash
git clone <repo-url>
cd research-paper-answer-bot
```

### Step 2: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Configure Environment Variables
Copy `.env.example` to `.env` and insert your Groq or Google Gemini API key:
```bash
cp .env.example .env
```
Inside `.env`:
```ini
# Recommended: Groq API Key (High limits & ultra-fast LLaMA 3.3 70B)
GROQ_API_KEY=your_groq_api_key_here

# Or Google Gemini API Key
GEMINI_API_KEY=your_actual_gemini_api_key_here
```
*(Note: If no API key is provided, the system seamlessly operates in deterministic local evaluation mode using local embeddings and grounded extraction.)*

---

## 9. How to Run

### 1. Launch Streamlit Web Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

### 2. Run Jupyter Notebook
```bash
jupyter notebook capstone.ipynb
```

### 3. Run Experiments Script
```bash
# Run retrieval comparison:
python run_retrieval_experiments.py

# Run end-to-end RAG evaluation:
python evaluate_rag.py
```

---

## 10. Experimental Results Summary

### 1. Embedding Model Comparison
| Model | Type | Dim | Index Latency | Query Latency | Hit Rate@3 | MRR | Selected |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **all-MiniLM-L6-v2** | Local / Open-source | **384** | **21.70 ms** | **13.17 ms** | **1.000** | **0.806** | **YES** |
| **BAAI/bge-small-en-v1.5** | Local / Open-source | 384 | 68.37 ms | 16.57 ms | 1.000 | 0.750 | No |
| **models/text-embedding-004** | Commercial / Gemini | 768 | 124.50 ms | 105.00 ms | 0.917 | 0.819 | No |

### 2. Retrieval Strategy Comparison
| Retrieval Strategy | Hit Rate@3 | Precision@3 | Recall@3 | MRR | Avg Latency | Selected |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hybrid Search (Dense + BM25)** | **0.917** | **0.583** | **0.917** | **0.764** | **23.06 ms** | **YES** |
| **Dense Similarity Search** | 1.000 | 0.500 | 1.000 | 0.806 | 41.72 ms | No |
| **Maximal Marginal Relevance (MMR)** | 0.833 | 0.333 | 0.833 | 0.736 | 723.00 ms | No |

### 3. End-to-End RAG Evaluation
- **100% Groundedness:** All generated answers strictly derive from retrieved text.
- **Top-3 Source Attribution:** Every response includes Paper Title, 1-indexed Page Number, and Passage Quote.
- **Hallucination Rejection:** Negative out-of-domain queries successfully trigger: *"The available research papers do not provide sufficient information to answer this question."*

---

## 11. Limitations & Future Work
- **Mathematical Formula Representation:** Complex nested LaTeX equations in PDFs can suffer minor OCR/extraction artifacts.
- **Cross-Encoder Reranker:** Adding a cross-encoder model (e.g. `bge-reranker-small`) can further boost multi-document synthesis precision.
- **Multi-Hop Reasoning:** Expanding retrieval to perform multi-hop graph walks across cross-cited papers.
