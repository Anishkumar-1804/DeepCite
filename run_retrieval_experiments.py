import os
import sys
import json
import time
import chromadb
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import numpy as np
import pandas as pd

def main():
    print("--- Starting Retrieval Experiments ---", flush=True)
    
    with open("data/processed_chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)
    with open("data/evaluation_questions.json", "r", encoding="utf-8") as f:
        eval_questions = json.load(f)
    print(f"Loaded {len(chunks)} chunks and {len(eval_questions)} questions.", flush=True)

    client = chromadb.PersistentClient(path=os.path.join("vectorstore", "chroma_db"))
    col = client.get_collection("research_papers_minilm")
    print(f"Connected to ChromaDB. Count: {col.count()}", flush=True)

    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    all_chunk_embs = np.load("experiments/selected_embeddings.npy")
    
    documents = [c["text"] for c in chunks]
    tokenized_corpus = [doc.lower().split() for doc in documents]
    bm25 = BM25Okapi(tokenized_corpus)

    def dense_search(query, top_k=3):
        q_emb = model.encode([query], normalize_embeddings=True).tolist()
        res = col.query(query_embeddings=q_emb, n_results=top_k, include=["documents", "metadatas", "distances"])
        ret = []
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            ret.append({
                "paper_title": meta["paper_title"],
                "page_number": meta["page_number"],
                "source_file": meta["source_file"],
                "chunk_id": meta["chunk_id"],
                "text": doc,
                "score": round(float(1.0 - dist), 4)
            })
        return ret

    def mmr_search(query, top_k=3, fetch_k=15, lambda_mult=0.5):
        q_vec = model.encode(query, normalize_embeddings=True)
        res = col.query(query_embeddings=[q_vec.tolist()], n_results=fetch_k, include=["documents", "metadatas", "distances"])
        cand_docs = res["documents"][0]
        cand_metas = res["metadatas"][0]
        if not cand_docs:
            return []
        cand_embs = model.encode(cand_docs, normalize_embeddings=True)
        q_sims = np.dot(cand_embs, q_vec)
        
        selected = [int(np.argmax(q_sims))]
        unselected = [i for i in range(len(cand_docs)) if i != selected[0]]
        
        while len(selected) < min(top_k, len(cand_docs)) and unselected:
            scores = []
            for u in unselected:
                rel = float(q_sims[u])
                max_sim = float(max([np.dot(cand_embs[u], cand_embs[s]) for s in selected]))
                mmr_s = lambda_mult * rel - (1.0 - lambda_mult) * max_sim
                scores.append((mmr_s, u))
            scores.sort(key=lambda x: x[0], reverse=True)
            best = scores[0][1]
            selected.append(best)
            unselected.remove(best)
            
        ret = []
        for idx in selected:
            ret.append({
                "paper_title": cand_metas[idx]["paper_title"],
                "page_number": cand_metas[idx]["page_number"],
                "source_file": cand_metas[idx]["source_file"],
                "chunk_id": cand_metas[idx]["chunk_id"],
                "text": cand_docs[idx],
                "score": round(float(q_sims[idx]), 4)
            })
        return ret

    def hybrid_search(query, top_k=3, alpha=0.5):
        tokens = query.lower().split()
        bm25_scores = np.array(bm25.get_scores(tokens))
        max_b = float(np.max(bm25_scores)) if len(bm25_scores) > 0 and np.max(bm25_scores) > 0 else 1.0
        bm25_norm = bm25_scores / max_b
        
        q_vec = model.encode(query, normalize_embeddings=True)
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

    strats = [
        ("Dense Similarity Search", dense_search, "Cosine vector search over ChromaDB persistent store"),
        ("Maximal Marginal Relevance (MMR)", mmr_search, "Balances semantic relevance & passage diversity (lambda=0.5)"),
        ("Hybrid Search (Dense + BM25)", hybrid_search, "Combines dense semantic vectors with BM25 keyword matching (alpha=0.5)")
    ]

    summary_results = []
    detailed_logs = []

    for name, func, notes in strats:
        print(f"\nEvaluating: {name}...", flush=True)
        hits_3 = 0
        hits_1 = 0
        prec_sum = 0.0
        rec_sum = 0.0
        mrr_sum = 0.0
        lats = []

        for q in eval_questions:
            t0 = time.time()
            ret = func(q["question"], top_k=3)
            lat = (time.time() - t0) * 1000
            lats.append(lat)

            match_count = 0
            rank_hit = None
            for r_idx, doc in enumerate(ret):
                if doc["paper_title"] == q["expected_paper"] and abs(doc["page_number"] - q["expected_page"]) <= 1:
                    match_count += 1
                    if rank_hit is None:
                        rank_hit = r_idx + 1

            if rank_hit == 1:
                hits_1 += 1
            if rank_hit is not None and rank_hit <= 3:
                hits_3 += 1
                mrr_sum += (1.0 / rank_hit)

            prec = match_count / 3.0
            rec = 1.0 if match_count > 0 else 0.0
            prec_sum += prec
            rec_sum += rec

            detailed_logs.append({
                "strategy": name,
                "question_id": q["id"],
                "question": q["question"],
                "expected_paper": q["expected_paper"],
                "expected_page": q["expected_page"],
                "top1_paper": ret[0]["paper_title"] if ret else "",
                "top1_page": ret[0]["page_number"] if ret else 0,
                "rank_found": rank_hit if rank_hit else "Miss",
                "latency_ms": round(lat, 2)
            })

        n = len(eval_questions)
        h3 = round(hits_3 / n, 3)
        p3 = round(prec_sum / n, 3)
        r3 = round(rec_sum / n, 3)
        m = round(mrr_sum / n, 3)
        avg_l = round(float(np.mean(lats)), 2)

        print(f" -> Hit Rate@3: {h3}, Precision@3: {p3}, Recall@3: {r3}, MRR: {m}, Latency: {avg_l}ms", flush=True)

        summary_results.append({
            "strategy": name,
            "hit_rate_at_3": h3,
            "precision_at_3": p3,
            "recall_at_3": r3,
            "mrr": m,
            "avg_latency_ms": avg_l,
            "notes": notes,
            "selected": (name == "Hybrid Search (Dense + BM25)")
        })

    df_res = pd.DataFrame(summary_results)
    df_res.to_csv("experiments/retrieval_comparison.csv", index=False)
    pd.DataFrame(detailed_logs).to_csv("experiments/retrieval_detailed_logs.csv", index=False)
    print("\n--- Final Retrieval Comparison Table ---", flush=True)
    print(df_res.to_string(index=False), flush=True)
    print("\nSUCCESS: All retrieval experiments completed and CSVs saved!", flush=True)

if __name__ == '__main__':
    main()
