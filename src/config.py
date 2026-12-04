# Configuration values carried over from the final RAG_CONFIG cell
# in RAG_backup.ipynb. Change these only after validating the impact.

RAG_CONFIG = {
    "embedding_model": "all-MiniLM-L6-v2",
    "chunking": {
        "target_tokens": 200,
        "max_tokens": 240,
        "overlap_tokens": 30,
        "model_max_tokens": 256,
    },
    "retrieval": {
        "semantic_search": True,
        "keyword_search": True,
        "candidate_k": 20,
        "per_query_k": 20,
        "rrf_constant": 60,
        "final_top_k": 5,
    },
    "reranker": {
        "model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "enabled": True,
    },
    "generation": {
        "model": "gemini-3.5-flash-lite",
        "temperature": 0.2,
    },
}
