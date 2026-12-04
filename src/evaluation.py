import numpy as np


def precision_at_k(retrieved_ids, relevant_ids, k=5):
    if k <= 0:
        raise ValueError("k must be greater than zero.")
    retrieved = retrieved_ids[:k]
    relevant_count = sum(chunk_id in relevant_ids for chunk_id in retrieved)
    return relevant_count / k


def recall_at_k(retrieved_ids, relevant_ids, k=5):
    if not relevant_ids:
        return 0.0
    retrieved = retrieved_ids[:k]
    relevant_count = sum(chunk_id in relevant_ids for chunk_id in retrieved)
    return relevant_count / len(relevant_ids)


def mean_reciprocal_rank(retrieved_ids, relevant_ids):
    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_ids:
            return 1 / rank
    return 0.0


def ndcg_at_k(retrieved_ids, relevant_ids, k=5):
    retrieved = retrieved_ids[:k]
    dcg = sum(
        1 / np.log2(rank + 1)
        for rank, chunk_id in enumerate(retrieved, start=1)
        if chunk_id in relevant_ids
    )
    ideal_count = min(len(relevant_ids), k)
    idcg = sum(
        1 / np.log2(rank + 1)
        for rank in range(1, ideal_count + 1)
    )
    return dcg / idcg if idcg > 0 else 0.0
