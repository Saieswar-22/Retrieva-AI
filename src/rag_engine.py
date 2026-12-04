import re
import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from google import genai

from src.pdf_processing import (
    extract_pdfs,
    segment_document,
    create_adaptive_chunks,
)


def tokenize_text(text):
    return re.findall(r"\b\w+\b", text.lower())


class RAGEngine:
    def __init__(self, embedding_model, reranker, api_key, config):
        self.embedding_model = embedding_model
        self.reranker = reranker
        self.client = genai.Client(api_key=api_key)
        self.config = config
        self.final_chunks = []
        self.index = None
        self.bm25 = None
        self.extraction_errors = []
        self.structured_pages = []

    def build_index(self, pdf_payloads):
        if not pdf_payloads:
            raise ValueError("Upload at least one PDF.")

        self.structured_pages, self.extraction_errors = extract_pdfs(pdf_payloads)
        if not self.structured_pages:
            raise ValueError("No PDF pages could be read.")

        content_units = segment_document(self.structured_pages)
        if not content_units:
            raise ValueError(
                "No extractable text was found in the uploaded PDFs. "
                "The current notebook pipeline does not include OCR."
            )

        chunk_cfg = self.config["chunking"]
        self.final_chunks = create_adaptive_chunks(
            content_units=content_units,
            tokenizer=self.embedding_model.tokenizer,
            target_tokens=chunk_cfg["target_tokens"],
            max_tokens=chunk_cfg["max_tokens"],
            overlap_tokens=chunk_cfg["overlap_tokens"],
            model_max_tokens=chunk_cfg["model_max_tokens"],
        )

        if not self.final_chunks:
            raise ValueError("Chunking produced no chunks.")

        chunk_texts = [chunk["text"] for chunk in self.final_chunks]
        embeddings = self.embedding_model.encode(
            chunk_texts,
            batch_size=64,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

        tokenized_corpus = [
            tokenize_text(chunk["text"])
            for chunk in self.final_chunks
        ]
        self.bm25 = BM25Okapi(tokenized_corpus)

        non_text_pages = sum(
            1 for page in self.structured_pages if not page["has_text"]
        )

        return {
            "pdf_count": len(pdf_payloads),
            "page_count": len(self.structured_pages),
            "chunk_count": len(self.final_chunks),
            "non_text_pages": non_text_pages,
            "extraction_errors": self.extraction_errors,
            "vector_count": self.index.ntotal,
            "vector_dimension": self.index.d,
        }

    def hybrid_retrieve(
        self,
        query,
        top_k=5,
        candidate_k=20,
        rrf_constant=60,
    ):
        if self.index is None or self.bm25 is None:
            raise RuntimeError("Build the PDF index before asking questions.")

        query_tokens = tokenize_text(query)
        candidate_k = min(candidate_k, len(self.final_chunks))

        query_embedding = self.embedding_model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

        _, semantic_indices = self.index.search(query_embedding, candidate_k)
        semantic_ranking = [
            int(idx) for idx in semantic_indices[0] if idx != -1
        ]

        bm25_scores = self.bm25.get_scores(query_tokens)
        keyword_indices = np.argsort(bm25_scores)[::-1][:candidate_k]
        keyword_ranking = [int(idx) for idx in keyword_indices]

        rrf_scores = {}
        for rank, idx in enumerate(semantic_ranking, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + (
                1 / (rrf_constant + rank)
            )
        for rank, idx in enumerate(keyword_ranking, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + (
                1 / (rrf_constant + rank)
            )

        ranked_indices = sorted(
            rrf_scores,
            key=rrf_scores.get,
            reverse=True,
        )

        results = []
        for idx in ranked_indices[:top_k]:
            chunk = self.final_chunks[idx]
            results.append({
                "score": float(rrf_scores[idx]),
                "chunk_id": chunk["chunk_id"],
                "source": chunk["source"],
                "page_start": chunk["page_start"],
                "page_end": chunk["page_end"],
                "text": chunk["text"],
            })
        return results

    @staticmethod
    def build_query_variants(query):
        original = query.strip().rstrip("?")
        topic = re.sub(
            r"^(what is|what are|define|explain|describe|tell me about)\s+",
            "",
            original,
            flags=re.IGNORECASE,
        ).strip()

        variants = [
            original,
            topic,
            f"Methods and techniques for {topic}",
            f"Approaches to {topic}",
        ]
        return list(dict.fromkeys(q for q in variants if q))

    def expanded_hybrid_retrieve(
        self,
        query,
        top_k=5,
        per_query_k=20,
        candidate_k=20,
        rrf_constant=60,
    ):
        query_variants = self.build_query_variants(query)
        fused_results = {}

        for search_query in query_variants:
            results = self.hybrid_retrieve(
                search_query,
                top_k=per_query_k,
                candidate_k=candidate_k,
                rrf_constant=rrf_constant,
            )

            for rank, chunk in enumerate(results, start=1):
                chunk_id = chunk["chunk_id"]
                if chunk_id not in fused_results:
                    fused_results[chunk_id] = chunk.copy()
                    fused_results[chunk_id]["fusion_score"] = 0.0

                fused_results[chunk_id]["fusion_score"] += (
                    1 / (rrf_constant + rank)
                )

        merged_results = sorted(
            fused_results.values(),
            key=lambda item: item["fusion_score"],
            reverse=True,
        )
        return merged_results[:top_k]

    def rerank_chunks(self, query, candidate_chunks, top_k=5):
        if not candidate_chunks:
            return []

        pairs = [[query, chunk["text"]] for chunk in candidate_chunks]
        scores = self.reranker.predict(pairs)

        reranked = []
        for chunk, score in zip(candidate_chunks, scores):
            updated = chunk.copy()
            updated["rerank_score"] = float(score)
            reranked.append(updated)

        reranked.sort(
            key=lambda item: item["rerank_score"],
            reverse=True,
        )
        return reranked[:top_k]

    def retrieve_and_rerank(self, query):
        retrieval_cfg = self.config["retrieval"]
        candidates = self.expanded_hybrid_retrieve(
            query=query,
            top_k=retrieval_cfg["per_query_k"],
            per_query_k=retrieval_cfg["per_query_k"],
            candidate_k=retrieval_cfg["candidate_k"],
            rrf_constant=retrieval_cfg["rrf_constant"],
        )

        if self.config["reranker"]["enabled"]:
            return self.rerank_chunks(
                query,
                candidates,
                top_k=retrieval_cfg["final_top_k"],
            )
        return candidates[:retrieval_cfg["final_top_k"]]

    @staticmethod
    def prepare_context(retrieved_chunks):
        context_parts = []
        source_map = {}

        for i, chunk in enumerate(retrieved_chunks, start=1):
            source_id = f"Source {i}"
            source_map[source_id] = {
                "book": chunk["source"],
                "page_start": chunk["page_start"],
                "page_end": chunk["page_end"],
                "score": chunk.get("score"),
                "chunk_id": chunk["chunk_id"],
            }

            context_parts.append(f"""
[{source_id}]

Book: {chunk['source']}
Pages: {chunk['page_start']} - {chunk['page_end']}
Similarity Score: {chunk.get('score', 'N/A')}

Content:
{chunk['text']}

----------------------------------------
""")

        return "\n".join(context_parts), source_map

    @staticmethod
    def create_rag_prompt(query, context):
        return f"""
You are a helpful AI assistant that answers questions
using information from the provided PDF documents.

STRICT INSTRUCTIONS:

1. Answer using ONLY the retrieved context.
2. Never use outside knowledge or assumptions.
3. Do not invent facts, explanations, or examples.
4. Every factual claim must be supported by the context.
5. Cite sources using their exact IDs, such as [Source 1].
6. Use only source IDs explicitly provided in the context.
7. Do not create or modify source IDs.
8. Do not write book names or page numbers yourself.
9. If the context provides partial information,
   clearly explain what information is available
   and what is missing.
10. If the answer cannot be found in the context,
    respond: "The provided documents do not contain
    sufficient information to answer this question."
11. Use simple and clear language.
12. Organize the answer using headings and bullet points.
13. Place citations immediately after the claims
    they support.

RETRIEVED CONTEXT:

{context}

USER QUESTION:

{query}

ANSWER:
"""

    @staticmethod
    def validate_citations(answer, source_map):
        cited_numbers = set(re.findall(r"\[Source (\d+)\]", answer or ""))
        valid_numbers = {
            match.group(1)
            for key in source_map
            if (match := re.search(r"Source (\d+)", key))
        }
        valid_citations = cited_numbers.intersection(valid_numbers)
        invalid_citations = cited_numbers - valid_numbers

        return {
            "cited_sources": sorted(cited_numbers, key=int),
            "valid_citations": sorted(valid_citations, key=int),
            "invalid_citations": sorted(invalid_citations, key=int),
            "citation_validity": len(invalid_citations) == 0,
        }

    def ask_question(self, query):
        if self.index is None:
            raise RuntimeError("Process PDFs before asking questions.")

        retrieved_chunks = self.retrieve_and_rerank(query)
        context, source_map = self.prepare_context(retrieved_chunks)
        prompt = self.create_rag_prompt(query, context)

        generation_cfg = self.config["generation"]
        response = self.client.models.generate_content(
            model=generation_cfg["model"],
            contents=prompt,
            config={"temperature": generation_cfg["temperature"]},
        )

        answer = response.text or "The model returned an empty response."
        citation_report = self.validate_citations(answer, source_map)

        return {
            "question": query,
            "answer": answer,
            "retrieved_chunks": retrieved_chunks,
            "source_map": source_map,
            "citation_report": citation_report,
            "context": context,
        }
