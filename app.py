import os
import sys
import json
import time
import re
import numpy as np
import streamlit as st
from dotenv import load_dotenv

# Load Environment Configuration (Supports both local .env and Streamlit Cloud secrets)
load_dotenv(override=True)
groq_env = os.getenv("GROQ_API_KEY", "")
if not groq_env and hasattr(st, "secrets") and "GROQ_API_KEY" in st.secrets:
    groq_env = st.secrets["GROQ_API_KEY"]
groq_env = str(groq_env).strip()
effective_key = groq_env if (groq_env and not groq_env.startswith("your_") and not groq_env.startswith("gsk_your_")) else ""

# Page Configuration - 2-Column Wide Layout to eliminate scrolling
st.set_page_config(
    page_title="DeepCite — Research Paper Analysis Bot",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom High-End SaaS Dashboard Styling
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">

<style>
    /* Hide Streamlit default chrome */
    #MainMenu {visibility: hidden !important;}
    header {visibility: hidden !important;}
    footer {visibility: hidden !important;}
    .stDeployButton {display: none !important;}
    div[data-testid="stToolbar"] {display: none !important;}
    
    /* Force Crisp Light Background Across All Themes */
    .stApp {
        background: #f8fafc !important;
        color: #0f172a !important;
    }
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
        color: #0f172a !important;
    }
    
    /* Top Brand Navigation Bar */
    .top-navbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 12px 20px;
        margin-bottom: 1.2rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.03);
    }
    
    .brand-group {
        display: flex;
        align-items: center;
        gap: 10px;
    }
    
    .brand-logo {
        background: #0f172a;
        color: #ffffff;
        font-weight: 800;
        font-size: 1rem;
        padding: 5px 10px;
        border-radius: 6px;
        letter-spacing: -0.02em;
    }
    
    .brand-name {
        font-size: 1.15rem;
        font-weight: 800;
        color: #0f172a !important;
        letter-spacing: -0.02em;
    }
    
    .brand-tag {
        font-size: 0.82rem;
        color: #64748b !important;
        font-weight: 500;
    }
    
    .status-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 4px 10px;
        border-radius: 20px;
        background: #ecfdf5;
        color: #047857 !important;
        border: 1px solid #a7f3d0;
    }
    
    .status-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background-color: #10b981;
    }
    
    /* Corpus Pill Row */
    .corpus-bar {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 8px 14px;
        margin-bottom: 1.2rem;
        display: flex;
        align-items: center;
        gap: 6px;
        flex-wrap: wrap;
    }
    
    .corpus-label {
        font-size: 0.75rem;
        font-weight: 700;
        color: #64748b !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-right: 4px;
    }
    
    .paper-pill {
        font-size: 0.76rem;
        font-weight: 600;
        background: #f1f5f9;
        color: #334155 !important;
        padding: 2px 8px;
        border-radius: 4px;
        border: 1px solid #e2e8f0;
    }
    
    /* Search Form Inputs */
    .stTextInput > div > div > input {
        font-size: 0.95rem !important;
        border: 1.5px solid #cbd5e1 !important;
        border-radius: 8px !important;
        padding: 0.7rem 1rem !important;
        background-color: #ffffff !important;
        color: #0f172a !important;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #475569 !important;
        box-shadow: 0 0 0 3px rgba(71, 85, 105, 0.12) !important;
    }
    
    /* Clean Slate Grey Action Button */
    div[data-testid="stFormSubmitButton"] > button,
    .stButton > button {
        background-color: #334155 !important;
        color: #ffffff !important;
        font-weight: 700 !important;
        font-size: 0.92rem !important;
        border: 1px solid #1e293b !important;
        border-radius: 8px !important;
        padding: 0.68rem 1.6rem !important;
        cursor: pointer;
        width: 100%;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.15) !important;
        transition: all 0.15s ease-in-out !important;
    }
    
    div[data-testid="stFormSubmitButton"] > button p,
    div[data-testid="stFormSubmitButton"] > button span,
    .stButton > button * {
        color: #ffffff !important;
        font-weight: 700 !important;
    }
    
    div[data-testid="stFormSubmitButton"] > button:hover,
    .stButton > button:hover {
        background-color: #1e293b !important;
        border-color: #0f172a !important;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.25) !important;
    }

    /* Left Panel: Grounded Answer Card */
    .answer-panel {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1.3rem 1.5rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.03);
        margin-top: 0.8rem;
    }
    
    .answer-panel-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.8rem;
        border-bottom: 1px solid #f1f5f9;
        padding-bottom: 0.6rem;
    }
    
    .answer-panel-title {
        font-size: 0.82rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #0f172a !important;
    }
    
    .answer-panel-meta {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        color: #64748b !important;
    }
    
    .answer-content {
        font-size: 0.94rem;
        line-height: 1.68;
        color: #1e293b !important;
    }
    
    /* Right Panel: Side Citations */
    .citation-panel-header {
        font-size: 0.82rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #0f172a !important;
        margin-bottom: 0.6rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    
    .citation-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 12px 14px;
        margin-bottom: 10px;
        box-shadow: 0 1px 2px rgba(0,0,0,0.02);
    }
    
    .citation-card:hover {
        border-color: #cbd5e1;
    }
    
    .citation-title {
        font-size: 0.88rem;
        font-weight: 700;
        color: #0f172a !important;
        line-height: 1.3;
    }
    
    .citation-meta-row {
        display: flex;
        gap: 6px;
        align-items: center;
        margin-top: 5px;
        margin-bottom: 8px;
    }
    
    .tag-page {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 600;
        background: #f1f5f9;
        color: #475569 !important;
        padding: 2px 6px;
        border-radius: 4px;
        border: 1px solid #e2e8f0;
    }
    
    .tag-score {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 700;
        background: #f1f5f9;
        color: #334155 !important;
        padding: 2px 6px;
        border-radius: 4px;
        border: 1px solid #cbd5e1;
    }

    
    .citation-excerpt {
        font-size: 0.81rem;
        line-height: 1.5;
        color: #334155 !important;
        background: #f8fafc;
        padding: 8px 10px;
        border-radius: 5px;
        border-left: 3px solid #cbd5e1;
        font-style: italic;
    }
</style>
""", unsafe_allow_html=True)

# Cache Resources: Vectorstore, Embeddings, BM25
@st.cache_resource(show_spinner=False)
def load_system_resources():
    import chromadb
    from sentence_transformers import SentenceTransformer
    from rank_bm25 import BM25Okapi

    with open("data/processed_chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)

    VECTORSTORE_DIR = os.path.join("vectorstore", "chroma_db")
    client = chromadb.PersistentClient(path=VECTORSTORE_DIR)
    collection = client.get_collection("research_papers_minilm")

    embedding_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    all_chunk_embs = np.load("experiments/selected_embeddings.npy")
    
    documents = [c["text"] for c in chunks]
    tokenized_corpus = [doc.lower().split() for doc in documents]
    bm25 = BM25Okapi(tokenized_corpus)

    return chunks, collection, embedding_model, all_chunk_embs, bm25

chunks, collection, embedding_model, all_chunk_embs, bm25 = load_system_resources()

# Hybrid Retrieval Implementation
def retrieve_documents(query, top_k=3, alpha=0.5):
    tokens = query.lower().split()
    bm25_scores = np.array(bm25.get_scores(tokens))
    max_b = float(np.max(bm25_scores)) if len(bm25_scores) > 0 and np.max(bm25_scores) > 0 else 1.0
    bm25_norm = bm25_scores / max_b
    
    q_vec = embedding_model.encode(query, normalize_embeddings=True)
    dense_scores = np.dot(all_chunk_embs, q_vec)
    
    comb = alpha * dense_scores + (1.0 - alpha) * bm25_norm
    top_ids = np.argsort(comb)[::-1][:top_k]
    
    ret = []
    for idx in top_ids:
        c = chunks[idx]
        ret.append({
            "paper_title": c["paper_title"],
            "page_number": c["page_number"],
            "source_file": c["source_file"],
            "chunk_id": c["chunk_id"],
            "text": c["text"],
            "score": round(float(comb[idx]), 4)
        })
    return ret

def format_math_markdown(text):
    text = re.sub(r'\\\[(.*?)\\\]', r'\n$$\1$$\n', text, flags=re.DOTALL)
    text = re.sub(r'\\\((.*?)\\\)', r'$\1$', text, flags=re.DOTALL)
    return text

# Grounded Answer Generation
def generate_grounded_answer(query, retrieved_chunks, api_key=""):
    context_blocks = []
    for i, c in enumerate(retrieved_chunks):
        context_blocks.append(f"[Document {i+1}] Paper: {c['paper_title']} (Page {c['page_number']})\nPassage: {c['text']}")
    context_str = "\n\n".join(context_blocks)

    system_prompt = (
        "You are an expert academic research assistant.\n"
        "Answer the user's question strictly and accurately based on the provided research paper context below.\n"
        "RULES:\n"
        "1. Ground all factual assertions directly in the context passages.\n"
        "2. If the context does not provide sufficient information to answer the question, state:\n"
        "   'The available research papers do not provide sufficient information to answer this question.'\n"
        "3. Do not invent citations or extrapolate outside the literature.\n"
        "4. Format mathematical equations cleanly with LaTeX:\n"
        "   - Use $$ ... $$ for display equations\n"
        "   - Use $ ... $ for inline variables\n"
        "5. Provide a rigorous, concise academic explanation."
    )

    prompt = f"{system_prompt}\n\nUSER QUESTION: {query}\n\nRETRIEVED CONTEXT:\n{context_str}\n\nGROUNDED ANSWER:"

    if api_key:
        try:
            from groq import Groq
            client = Groq(api_key=api_key)
            completion = client.chat.completions.create(
                model="openai/gpt-oss-20b",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"USER QUESTION: {query}\n\nRETRIEVED CONTEXT:\n{context_str}\n\nGROUNDED ANSWER:"}
                ],
                temperature=0.1,
                max_tokens=1024
            )
            raw_ans = completion.choices[0].message.content or ""
            return re.sub(r'<think>.*?</think>', '', raw_ans, flags=re.DOTALL).strip()
        except Exception:
            pass

    # Local Grounded Synthesis Fallback
    c1 = retrieved_chunks[0]
    return f"Based on **{c1['paper_title']}** (Page {c1['page_number']}), the paper states: \"{c1['text'][:320]}...\""

# --- Top Header & Brand Bar ---
st.markdown("""
<div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:12px; padding:18px 24px; margin-bottom:1.2rem; box-shadow:0 1px 3px rgba(0,0,0,0.03); border-top: 3px solid #334155;">
    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
        <div style="display:flex; align-items:center; gap:14px;">
            <div style="background:linear-gradient(135deg, #1e293b, #0f172a); color:#ffffff; font-weight:800; font-size:1.15rem; width:44px; height:44px; display:flex; align-items:center; justify-content:center; border-radius:10px; box-shadow:0 2px 4px rgba(15,23,42,0.15);">DC</div>
            <div>
                <div style="font-size:1.45rem; font-weight:800; color:#0f172a !important; letter-spacing:-0.03em; line-height:1.2;">DeepCite</div>
                <div style="font-size:0.86rem; color:#64748b !important; font-weight:500;">Research Paper Analysis Bot</div>
            </div>
        </div>
        <div style="display:flex; align-items:center; gap:8px;">
            <span style="font-size:0.78rem; font-weight:600; padding:4px 12px; border-radius:20px; background:#ecfdf5; color:#047857 !important; border:1px solid #a7f3d0; display:inline-flex; align-items:center; gap:6px;">
                <span style="width:7px; height:7px; border-radius:50%; background:#10b981; display:inline-block;"></span> 5 Papers Indexed &bull; Hybrid Search
            </span>
        </div>
    </div>
    <div style="margin-top:12px; padding-top:10px; border-top:1px solid #f1f5f9; display:flex; align-items:center; gap:6px; flex-wrap:wrap;">
        <span style="font-size:0.75rem; font-weight:700; color:#475569 !important; text-transform:uppercase; letter-spacing:0.05em; margin-right:4px;">Indexed Corpus:</span>
        <span class="paper-pill">Attention Is All You Need (2017)</span>
        <span class="paper-pill">BERT (2018)</span>
        <span class="paper-pill">Dense Passage Retrieval (2020)</span>
        <span class="paper-pill">LoRA (2021)</span>
        <span class="paper-pill">RAG (2020)</span>
    </div>
</div>
""", unsafe_allow_html=True)


# Preset Query Selector
sample_queries = [
    "Select a pre-loaded query or type your question below...",
    "What is the mathematical formula for Scaled Dot-Product Attention?",
    "How does LoRA decompose the weight update matrix Delta W?",
    "What is the difference between RAG-Sequence and RAG-Token models?",
    "How does DPR compute similarity between queries and passages?",
    "What is the Masked Language Model (MLM) objective in BERT?",
    "What is the capital city of France?"
]

chosen_sample = st.selectbox("Sample Queries", sample_queries, label_visibility="collapsed")
default_text = "" if chosen_sample == sample_queries[0] else chosen_sample

# Search Input Form
with st.form(key="query_form"):
    q_col, b_col = st.columns([5, 1])
    with q_col:
        user_query = st.text_input(
            "Question Input",
            value=default_text,
            placeholder="Type your research question (e.g. How does Scaled Dot-Product Attention work?)...",
            label_visibility="collapsed"
        )
    with b_col:
        submit_btn = st.form_submit_button("Analyze")

# Default landing state or execution results
if submit_btn or default_text:
    active_query = user_query.strip() if user_query.strip() else default_text
    
    if active_query and active_query != sample_queries[0]:
        with st.spinner("Analyzing research corpus and synthesizing answer..."):
            t0 = time.time()
            retrieved = retrieve_documents(query=active_query, top_k=3, alpha=0.5)
            retrieval_ms = round((time.time() - t0) * 1000, 1)
            
            answer_text = generate_grounded_answer(
                query=active_query,
                retrieved_chunks=retrieved,
                api_key=effective_key
            )
            total_ms = round((time.time() - t0) * 1000, 1)

        # 2-Column Side-by-Side Dashboard Layout (Zero Scroll)
        left_col, right_col = st.columns([1.18, 0.82], gap="medium")
        
        with left_col:
            st.markdown(f"""
            <div class="answer-panel">
                <div class="answer-panel-header">
                    <span class="answer-panel-title">Grounded Synthesis</span>
                    <span class="answer-panel-meta">Retrieval: {retrieval_ms}ms &bull; Total: {total_ms}ms</span>
                </div>
                <div class="answer-content">
            """, unsafe_allow_html=True)
            
            st.markdown(format_math_markdown(answer_text))
            
            st.markdown("""
                </div>
            </div>
            """, unsafe_allow_html=True)
            
        with right_col:
            st.markdown(f"""
            <div class="citation-panel-header">
                <span>Supporting Evidence</span>
                <span style="font-size:0.75rem; color:#64748b; font-weight:500;">{len(retrieved)} Ranked Passages</span>
            </div>
            """, unsafe_allow_html=True)
            
            for i, src in enumerate(retrieved):
                st.markdown(f"""
                <div class="citation-card">
                    <div class="citation-title">[{i+1}] {src['paper_title']}</div>
                    <div class="citation-meta-row">
                        <span class="tag-page">Page {src['page_number']}</span>
                        <span class="tag-score">Relevance {src['score']}</span>
                    </div>
                    <div class="citation-excerpt">"{src['text']}"</div>
                </div>
                """, unsafe_allow_html=True)

else:
    # Empty Initial State with Helpful Guide
    st.markdown("""
    <div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:10px; padding:2rem; text-align:center; margin-top:1rem;">
        <div style="font-size:1.1rem; font-weight:700; color:#0f172a; margin-bottom:0.4rem;">Ask any technical or mathematical question across the 5 AI papers</div>
        <div style="font-size:0.88rem; color:#64748b; max-width:550px; margin:0 auto 1.2rem auto;">Select an example query from the dropdown above or enter your own question. The system will retrieve relevant source passages and synthesize a grounded answer.</div>
    </div>
    """, unsafe_allow_html=True)
