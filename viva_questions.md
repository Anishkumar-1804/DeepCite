# Viva Voce & Technical Defense Preparation Guide
## Research Paper Answer Bot — GenAI Pinnacle Plus Capstone Project

This document contains comprehensive, technically rigorous, and concise answers to all potential viva questions covering every component of the **Research Paper Answer Bot** implementation.

---

## 1. Python & Core Programming

### Q1. What are lists and dictionaries in Python, and how were they utilized in this project?
- **List:** An ordered, mutable collection of heterogeneous items. In this project, lists were used to store raw document page objects, split text chunks, candidate embedding arrays, and retrieved query results.
- **Dictionary:** An unordered (insertion-ordered in Python 3.7+), mutable mapping of unique keys to values with $O(1)$ average time complexity for lookups. Dictionaries were used to structure page-level metadata (`{"paper_title": "...", "source_file": "...", "page_number": int, "chunk_id": "..."}`) and configuration parameters.

### Q2. How are functions and classes used across the codebase?
- **Functions:** Provide modular, reusable procedures (e.g., `dense_search()`, `mmr_search()`, `hybrid_search()`, `generate_grounded_answer()`).
- **Classes:** Used via object-oriented abstractions from libraries such as `SentenceTransformer`, `chromadb.PersistentClient`, `BM25Okapi`, and `RecursiveCharacterTextSplitter`.

### Q3. How is exception handling implemented?
- Implemented using `try...except...finally` blocks around PDF extraction, API network calls (`google-genai`), and database queries to ensure graceful fallbacks and prevent abrupt application crashes when API keys or network sockets are unavailable.

### Q4. Which libraries are used in this project?
- **PDF Extraction:** `pypdf`, LangChain `PyPDFLoader`
- **Text Splitting:** `langchain-text-splitters`
- **Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`, `BAAI/bge-small-en-v1.5`)
- **Vector Database:** `chromadb` (Persistent client mode with HNSW indexing)
- **Keyword Retrieval:** `rank-bm25` (`BM25Okapi`)
- **LLM / Generation:** `google-genai` / `langchain-google-genai`
- **Data & Math:** `pandas`, `numpy`, `scikit-learn`
- **Visualization:** `matplotlib`
- **Web UI:** `streamlit`
- **Presentation:** `python-pptx`

---

## 2. Text Chunking & Preprocessing

### Q5. Why do we need to chunk research documents?
1. **Embedding Context Limits:** Embedding models have maximum sequence length limits (e.g., 256–512 tokens for MiniLM, 8192 for Gemini). A full 20-page research paper cannot be embedded as a single vector without severe truncation.
2. **Retrieval Precision:** Chunking isolates specific concepts (e.g., attention formula, LoRA rank equation) so the retriever returns the exact relevant passage rather than an entire irrelevant multi-page document.

### Q6. What is chunk size and chunk overlap?
- **Chunk Size:** The maximum number of characters or tokens contained in a single text segment.
- **Chunk Overlap:** The number of shared characters/tokens between consecutive chunks to ensure sentences or thoughts that span across boundaries are not fragmented.

### Q7. What happens when chunks are too small or too large?
- **Too Small (< 200 chars):** Lacks surrounding context, resulting in fragmented sentences, lost semantic meaning, and poor embedding representations.
- **Too Large (> 2000 chars):** Dilutes key technical facts in extraneous text, increases noise, and risks exceeding embedding token windows.

### Q8. Why did you select `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)`?
- It splits hierarchically using `["\n\n", "\n", " ", ""]`, prioritizing paragraph boundaries before falling back to sentence or word splits.
- In our chunking experiment, it yielded **408 coherent chunks** with an average length of **914.8 characters (~142 words)**, perfectly matching the semantic density of academic research papers.

---

## 3. Embedding Models

### Q9. What is an embedding and why do we need embeddings?
- An embedding is a dense vector of real numbers in a continuous vector space that captures the semantic and contextual meaning of text.
- Text strings cannot be directly compared mathematically; embeddings allow us to compute mathematical similarity (e.g., cosine similarity) between natural language queries and document chunks.

### Q10. What is Cosine Similarity?
- The cosine of the angle between two non-zero vectors in an inner product space:
  $$\text{Cosine Similarity}(u, v) = \frac{u \cdot v}{\|u\|_2 \|v\|_2}$$
- When vectors are L2-normalized ($\|u\| = 1$), cosine similarity simplifies directly to the dot product ($u \cdot v$), ranging from $-1$ (opposite) to $+1$ (identical).

### Q11. Why did you compare 3 embedding models?
- To evaluate trade-offs between **lightweight local efficiency**, **dense academic relevance**, and **hosted commercial scalability**.
- The models compared were:
  1. `sentence-transformers/all-MiniLM-L6-v2` (Local lightweight, 384-dim)
  2. `BAAI/bge-small-en-v1.5` (Local dense BGE family, 384-dim)
  3. `models/text-embedding-004` (Google Gemini hosted commercial API, 768-dim)

### Q12. Why did you select `all-MiniLM-L6-v2` as the primary embedding model?
- **Empirical Evidence:** Achieved **100% Hit Rate@3** and **0.806 MRR** across all 12 benchmark questions.
- **Ultra-low Latency:** **21.7ms index latency** and **13.2ms query latency**, running 3x faster than BGE with zero external API dependencies, making it optimal for local reproducibility and instant Streamlit execution.

---

## 4. Vector Database (ChromaDB)

### Q13. What is ChromaDB and why use it?
- ChromaDB is an open-source, lightweight embedding database designed specifically for AI/LLM applications.
- It provides fast, local nearest-neighbor search using Hierarchical Navigable Small World (HNSW) graphs, with built-in metadata filtering and SQLite-based persistence without requiring cloud infrastructure or Docker.

### Q14. How are embeddings and metadata stored?
- Embeddings are stored in high-dimensional vector index structures (`hnsw`), while text documents and associated dictionary metadata (`paper_title`, `source_file`, `page_number`, `chunk_id`) are indexed in local SQLite tables within `vectorstore/chroma_db`.

---

## 5. Retrieval Strategies & Evaluation

### Q15. What is Dense Retrieval?
- Encoding queries and passages into dense vectors and retrieving the nearest neighbors based on vector similarity (cosine or L2 distance). Captures synonyms and semantic meaning.

### Q16. What is BM25?
- **BM25 (Best Matching 25):** A probabilistic keyword ranking algorithm based on Term Frequency (TF) and Inverse Document Frequency (IDF) with document length normalization. Excels at exact technical keyword, symbol, and acronym matching.

### Q17. What is Maximal Marginal Relevance (MMR)?
- A retrieval algorithm that optimizes both **relevance** to the query and **diversity** among selected documents:
  $$\text{MMR} = \arg\max_{d_i \in R \setminus S} \left[ \lambda \cdot \text{Sim}(d_i, q) - (1 - \lambda) \max_{d_j \in S} \text{Sim}(d_i, d_j) \right]$$
- Prevents the retriever from returning 3 duplicate chunks from the same page.

### Q18. What is Hybrid Search and why was it selected?
- Hybrid Search combines dense vector similarity scores ($S_{\text{dense}}$) with normalized BM25 keyword scores ($S_{\text{BM25}}$):
  $$S_{\text{hybrid}} = \alpha \cdot S_{\text{dense}} + (1 - \alpha) \cdot S_{\text{BM25}}$$
- **Selection Reason:** Achieved the highest **Precision@3 (0.583)** and fastest latency (**23.06ms**). Dense search finds conceptual passages, while BM25 guarantees hits on specific mathematical terms (e.g., $QK^T/\sqrt{d_k}$, $W = W_0 + BA$).

### Q19. What are Hit Rate@K, Precision@K, Recall@K, and MRR?
- **Hit Rate@K:** Proportion of queries where at least one correct ground-truth document appears in the top-$K$ retrieved results.
- **Precision@K:** Proportion of the top-$K$ retrieved documents that are truly relevant: $\frac{|\text{Relevant} \cap \text{Retrieved}_K|}{K}$.
- **Recall@K:** Proportion of total relevant documents retrieved in the top-$K$: $\frac{|\text{Relevant} \cap \text{Retrieved}_K|}{|\text{Total Relevant}|}$.
- **Mean Reciprocal Rank (MRR):** The average of reciprocal ranks of the first relevant document: $\frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}$.

---

## 6. Retrieval-Augmented Generation (RAG) & Grounding

### Q20. What is RAG and why use it over Fine-Tuning?
- **RAG:** Dynamically fetches relevant knowledge from an external database at query time and passes it into the LLM context prompt.
- **Advantages over Fine-Tuning:**
  1. **Source Attribution:** Provides verifiable citations and page numbers.
  2. **Hallucination Prevention:** Direct grounding in source text.
  3. **Zero Retraining Cost:** Documents can be added, updated, or removed instantly without expensive GPU retraining.

### Q21. What is Grounding and how does your system reduce Hallucinations?
- **Grounding:** Constraining the LLM to generate statements supported exclusively by retrieved text passages.
- **Hallucination Reduction:** Enforced through a strict system prompt instructing the model to never extrapolate outside the text and mandating the exact rejection phrase: *"The available research papers do not provide sufficient information to answer this question"* when information is missing.

### Q22. How are the Top-3 Supporting Sources formatted?
- Each generated answer includes:
  1. **Paper Title** (from metadata)
  2. **PDF Page Number** (exact 1-indexed page)
  3. **Supporting Passage** (quoted text chunk)

---

## 7. Streamlit Stretch Goal & Architecture Decisions

### Q23. How is the Streamlit app optimized for performance?
- Utilizes `@st.cache_resource` to load the ChromaDB vector database, SentenceTransformer weights, and BM25 index once into memory during startup. Subsequent queries execute in under **25 milliseconds** without reloading files.

### Q24. Why did you use local ChromaDB and Gemini API instead of complex cloud infrastructure?
- Satisfies the academic capstone principle of **simplicity, explainability, and 100% local reproducibility** without unnecessary Docker, Kubernetes, or cloud subscription dependencies.
