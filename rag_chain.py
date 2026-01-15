from langchain_classic.chains import RetrievalQA
from langchain_community.vectorstores import PGVector
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate

# === IMPORTS FOR SENTINEL ===
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F

from config import *
from streaming_handler import StreamingHandler
from bm25_retriever import BM25ChunkRetriever

# Path to the fine-tuned model
SENTINEL_MODEL_PATH = "Mehd1SLH/LF_BERT_v1" 

# === SENTINEL FILTER CLASS ===
class SentinelFilter:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(SentinelFilter, cls).__new__(cls)
            cls._instance.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            print(f"🛡️ Loading Sentinel Model on {cls._instance.device}...")
            cls._instance.tokenizer = AutoTokenizer.from_pretrained(SENTINEL_MODEL_PATH)
            cls._instance.model = AutoModelForSequenceClassification.from_pretrained(SENTINEL_MODEL_PATH)
            cls._instance.model.to(cls._instance.device)
            cls._instance.model.eval()
            print("✅ Sentinel Model Loaded.")
        return cls._instance

    def filter_documents(self, query: str, documents: list[Document], threshold: float = 0.5) -> list[Document]:
        """
        Uses TinyBERT to score pairs. Returns docs with score >= threshold.
        """
        if not documents:
            return []

        pairs = [[query, doc.page_content] for doc in documents]

        with torch.no_grad():
            inputs = self.tokenizer(
                pairs, 
                padding=True, 
                truncation=True, 
                max_length=512, 
                return_tensors="pt"
            ).to(self.device)

            outputs = self.model(**inputs)
            probs = F.softmax(outputs.logits, dim=-1)
            relevance_scores = probs[:, 1].tolist()

        filtered_docs = []
        for doc, score in zip(documents, relevance_scores):
            if score >= threshold:
                doc.metadata["sentinel_score"] = score
                filtered_docs.append(doc)
        
        return filtered_docs

def rrf_fuse(list_a, list_b, key_fn, k=60):
    """Reciprocal Rank Fusion."""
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

def create_rag_chain(send_token=None, collection_name=COLLECTION_NAME, enable_filtering=False):
    # 1) Vector store + retriever
    vectorstore = PGVector(
        embedding_function=OllamaEmbeddings(model=EMBEDDING_MODEL),
        collection_name=collection_name,
        connection_string=PGVECTOR_CONNECTION_STRING,
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K * 2}) 

    # 2) BM25 retriever
    bm25 = BM25ChunkRetriever(collection_name=collection_name)
    
    # 3) Initialize Sentinel
    sentinel = SentinelFilter() if enable_filtering else None

    # 4) LLM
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

    # 5) Hybrid retrieval + Sentinel Filtering + Early Exit
    def custom_get_relevant_documents(query, *, run_manager=None, **kwargs):
        # A. Semantic candidates
        vec_docs_with_scores = retriever.vectorstore.similarity_search_with_score(query, k=20)
        vec_docs = [Document(page_content=d.page_content, metadata={**(d.metadata or {}), "vector_score": float(score)}) for d, score in vec_docs_with_scores]

        # B. Keyword candidates
        bm25_docs = bm25.get_relevant_documents(query, k=20)

        # C. Fusion (RRF)
        fused = rrf_fuse(bm25_docs, vec_docs, key_fn=lambda d: d.page_content[:200])
        candidates = fused[:15] 

        # D. Sentinel Filtering & Early Exit
        if enable_filtering and sentinel:
            # Use a strict threshold (e.g. 0.5 or 0.7 depending on your preference)
            final_docs = sentinel.filter_documents(query, candidates, threshold=0.5)
            
            # === EARLY EXIT IMPLEMENTATION ===
            if not final_docs:
                print("⛔ Sentinel blocked all context. Triggering Early Exit.")
                # We return a single 'System Alert' document.
                # This forces the LLM to see an instruction to REFUSE rather than hallucinate.
                return [Document(
                    page_content="SYSTEM_ALERT: The retrieval system found no relevant documents for this query. The Sentinel Gatekeeper has blocked all retrieved context as irrelevant. You must explicitly state: 'Information Not Found' and do not attempt to answer.",
                    metadata={"sentinel_status": "EARLY_EXIT", "sentinel_score": 0.0}
                )]
        else:
            final_docs = candidates

        return final_docs[:TOP_K]

    retriever._get_relevant_documents = custom_get_relevant_documents

    # 6) Prompt
    try:
        with open("prompt_template.txt", "r", encoding="utf-8") as f:
            template_text = f.read().strip()
    except FileNotFoundError:
        template_text = "Context: {context}\n\nQuestion: {question}\n\nAnswer:"

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=template_text,
    )

    return RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type_kwargs={"prompt": prompt},
    )