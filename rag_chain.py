from langchain.chains import RetrievalQA
from langchain_community.vectorstores import PGVector
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from config import *
from streaming_handler import StreamingHandler
from langchain_core.documents import Document

import numpy as np
from scipy.stats import entropy


#  Adaptive Chunk Selection Function
# ============================================================
def adaptive_chunk_selection(chunks, similarities, query,
                             θ_gap=0.1, ε_entropy=0.8, k_max=10):
    sims = np.array(similarities)
    sims = (sims - sims.min()) / (sims.max() - sims.min() + 1e-9)

    p = sims / (sims.sum() + 1e-9)
    sim_entropy = entropy(p, base=2)
    diffs = np.abs(np.diff(sims))
    stop_k = len(chunks)

    # Heuristic A: stop if large similarity drop after i-th chunk
    for i, d in enumerate(diffs, start=1):
        if d > θ_gap and i >= 2:
            stop_k = i
            break

    # Heuristic B: low entropy → high confidence in top chunks
    if sim_entropy < ε_entropy:
        stop_k = min(stop_k, 3)

    # Heuristic C: adjust for query length
    q_len = len(query.split())
    if q_len > 15:       # long question → more context
        stop_k = min(stop_k + 1, k_max)
    elif q_len < 6:      # short, simple question
        stop_k = max(stop_k - 1, 2)

    selected_chunks = chunks[:stop_k]
    return selected_chunks, stop_k, sim_entropy


#  Adaptive Retrieval Wrapper
# ============================================================

def retrieve_chunks(query, retriever, mode="adaptive", top_n=10):
    "Retrieves and returns a list of Document objects for both adaptive and fixed modes."

    docs_with_scores = retriever.vectorstore.similarity_search_with_score(query, k=top_n)

    # Extract documents and scores
    docs = [doc for doc, _ in docs_with_scores]
    sims = [score for _, score in docs_with_scores]

    if mode == "adaptive":
        # Prepare for selection
        texts = [d.page_content for d in docs]
        selected_texts, k, ent = adaptive_chunk_selection(texts, sims, query)

        # Always return Document objects
        selected_docs = []
        for i in range(min(k, len(selected_texts))):
            selected_docs.append(
                Document(page_content=selected_texts[i],
                         metadata={"similarity": float(sims[i])})
            )

        print(f"🔍 Adaptive mode → selected {len(selected_docs)} chunks (entropy={ent:.3f})")
        return selected_docs

    else:
        # Fixed mode: always top-K Document objects
        selected_docs = []
        for i in range(min(TOP_K, len(docs))):
            d = docs[i]
            selected_docs.append(
                Document(page_content=d.page_content,
                         metadata={"similarity": float(sims[i])})
            )

        print(f"📘 Fixed mode → using top {len(selected_docs)} chunks")
        return selected_docs



#  RAG Chain Constructor
# ============================================================
def create_rag_chain(send_token=None, collection_name=COLLECTION_NAME,
                     retrieval_mode="fixed"):
    " retrieval_mode: 'adaptive' or 'fixed' "

    # Connect to PGVector
    vectorstore = PGVector(
        embedding_function=OllamaEmbeddings(model=EMBEDDING_MODEL),
        collection_name=collection_name,
        connection_string=PGVECTOR_CONNECTION_STRING
    )

    # Create retriever but we override its behavior dynamically
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

    # Build LLM with streaming handler if needed
    if send_token:
        handler = StreamingHandler(send_token)
        llm = OllamaLLM(model="docbot", streaming=True, callbacks=[handler])
    else:
        llm = OllamaLLM(model="docbot")

    # --- Custom Retrieval Function ---
    def custom_get_relevant_documents(query, *, run_manager=None, **kwargs):
        return retrieve_chunks(query, retriever, mode=retrieval_mode)


    # Monkey-patch retriever
    retriever._get_relevant_documents = custom_get_relevant_documents

    return RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
