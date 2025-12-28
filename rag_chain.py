from langchain_classic.chains import RetrievalQA
from langchain_community.vectorstores import PGVector
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate

from config import *
from streaming_handler import StreamingHandler
from bm25_retriever import BM25ChunkRetriever

import numpy as np
from scipy.stats import entropy


def rrf_fuse(list_a, list_b, key_fn, k=60):
    """Reciprocal Rank Fusion (robust hybrid fusion)."""
    scores = {}
    docs_map = {}

    def add(docs):
        for rank, doc in enumerate(docs, start=1):
            key = key_fn(doc)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            docs_map[key] = doc

    add(list_a)
    add(list_b)

    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [docs_map[key] for key, _ in fused]


def adaptive_chunk_selection(chunks, similarities, query):
    """
    ACB: choose k based on similarity distribution, drop gaps, and query length.
    """
    sims = np.array(similarities, dtype=float)
    if len(sims) == 0:
        return [], 0, 0.0

    # sort by similarity high->low (we assume bigger is better)
    order = np.argsort(-sims)
    sims_sorted = sims[order]
    chunks_sorted = [chunks[i] for i in order]

    # normalize for entropy
    probs = sims_sorted - sims_sorted.min() + 1e-9
    probs = probs / probs.sum()
    ent = float(entropy(probs))

    # gap-based cutoff
    gaps = np.diff(sims_sorted)
    k = len(chunks_sorted)

    # if there is a sharp drop, cut there
    if len(gaps) > 0:
        # gaps are negative (dropping), find most negative drop
        drop_idx = int(np.argmin(gaps)) + 1
        # only cut if drop is meaningful
        if gaps[drop_idx - 1] < -0.15:
            k = drop_idx

    # query-length heuristic
    qlen = len(query.split())
    if qlen <= 3:
        k = min(k, 3)
    elif qlen <= 10:
        k = min(k, 5)
    else:
        k = min(k, 8)

    k = max(2, min(k, len(chunks_sorted)))
    return chunks_sorted[:k], k, ent


def create_rag_chain(send_token=None, collection_name=COLLECTION_NAME, retrieval_mode="fixed"):
    # 1) Vector store + retriever
    vectorstore = PGVector(
        embedding_function=OllamaEmbeddings(model=EMBEDDING_MODEL),
        collection_name=collection_name,
        connection_string=PGVECTOR_CONNECTION_STRING,
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

    # 2) BM25 retriever
    bm25 = BM25ChunkRetriever(collection_name=collection_name)

    # 3) LLM (streaming optional)
    if send_token:
        handler = StreamingHandler(send_token)
        llm = OllamaLLM(
            model="docbot",
            streaming=True,
            callbacks=[handler],
            temperature=0.1,
            model_kwargs={"think": True, "stream_reasoning": True},
        )
    else:
        llm = OllamaLLM(
            model="docbot",
            temperature=0.1,
            model_kwargs={"think": True, "stream_reasoning": True},
        )

    # 4) Hybrid retrieval (BM25 + vector) + ACB
    def custom_get_relevant_documents(query, *, run_manager=None, **kwargs):
        # semantic candidates
        vec_docs_with_scores = retriever.vectorstore.similarity_search_with_score(query, k=20)
        vec_docs = []
        for doc, score in vec_docs_with_scores:
            # pgvector score might be distance (smaller better) -> convert to "similarity-like"
            sim_like = float(-score)
            vec_docs.append(
                Document(
                    page_content=doc.page_content,
                    metadata={**(doc.metadata or {}), "vector_score": float(score), "similarity": sim_like},
                )
            )

        # bm25 candidates
        bm25_docs = bm25.get_relevant_documents(query, k=10)

        # fuse
        fused = rrf_fuse(
            bm25_docs,
            vec_docs,
            key_fn=lambda d: d.page_content[:200],
        )

        # attach a similarity value for preview/logging
        for d in fused:
            if "similarity" not in (d.metadata or {}):
                d.metadata["similarity"] = float(d.metadata.get("bm25", 0.0))

        if retrieval_mode == "adaptive":
            texts = [d.page_content for d in fused[:20]]
            sims = [float(d.metadata.get("similarity", 0.0)) for d in fused[:20]]
            selected_texts, k, ent = adaptive_chunk_selection(texts, sims, query)
            return [Document(page_content=t, metadata={"similarity": float(sims[i]) if i < len(sims) else 0.0, "entropy": ent})
                    for i, t in enumerate(selected_texts)]

        return fused[:TOP_K]

    retriever._get_relevant_documents = custom_get_relevant_documents

    # 5) Prompt (must be {context} + {question})
    with open("prompt_template.txt", "r", encoding="utf-8") as f:
        template_text = f.read().strip()

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=template_text,
    )

    # 6) RETURN the chain (this was missing in your file)
    return RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type_kwargs={"prompt": prompt},
    )
