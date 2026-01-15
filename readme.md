#  DocBot : Hybrid Local RAG with Semantic Gatekeeping

**DocBot** is a secure, local Retrieval-Augmented Generation (RAG) chatbot designed for privacy-first document reasoning. By combining **keyword-based search**, **semantic vector search**, and a **lightweight BERT-based classifier**, DocBot ensures high-precision context retrieval while minimizing hallucinations..

---

##  Key Features

###  Hybrid Retrieval Engine
- Dense Retrieval: Local embeddings via nomic-embed-text stored in pgvector.
- Sparse Retrieval: Keyword search using the BM25 algorithm for exact term matching.
- RRF Fusion: Uses Reciprocal Rank Fusion (RRF) to combine and rerank results from both search methods for superior relevance.

###  Lightweight Semantic Filtering
- TinyBERT Gatekeeper: A fine-tuned TinyBERT_General_4L_312D model acts as a binary classifier (Project Sentinel) to score retrieved chunks against the user query.
- Hallucination Protection: Automatically filters out "distractor" chunks that do not meet the relevance threshold.
- Early Exit Safety: If the Sentinel Filter rejects all retrieved context, the system triggers an "Early Exit" to prevent the LLM from hallucinating an answer, forcing a polite refusal instead.

###  Metrics & Logging
Every session is automatically logged to `/logs/` with:
| Field | Description |
|-------|--------------|
| `Sentinel Scores` | The specific relevance probability for every retrieved chunk. |
| `Latency` | Time to first token (averaging ~5ms for Sentinel inference). |
| `Token Statistics` | Precise breakdown of prompt, context, and output tokens. |

Logs can be exported to CSV directly from the UI.

---

##  Interface Overview

| Section | Description |
|----------|--------------|
|  **Upload PDF** | Loads and embeds a document into pgvector |
|  **Filtering switch** | Toggle the **Enable Sentinel Semantic Filtering** checkbox in the UI to activate the TinyBERT classifier |
|  **Chat Window** | Real-time interactive chat with streamed tokens |
|  **Save Conversation** | Exports all session logs to CSV |
|  **Reset Context** | Clears conversation and reloads chain |

---

##  Architecture

```
Gradio UI  →  Hybrid Retriever (BM25 + Vector)  →  Sentinel (TinyBERT Filter)
                                                ↘
                                                 LLM (Qwen 3 1.7B via Ollama)
```

Main components:
| File | Role |
|------|------|
| `app.py` | Launches Gradio UI, handles chat streaming, CSV logging |
| `rag_chain.py` | Builds RAG pipeline + Orchestrates Hybrid Fusion, Sentinel filtering, and Early Exit logic |
| `bm25_retriever.py` | Handles SQL-based keyword retrieval for the hybrid pipeline |
| `streaming_handler.py` | Sends new tokens to UI in real time |
| `ingest.py` | PDF parsing, pgvector embedding, and chunk caching |
| `config.py` | Database/model configuration |
| `Modelfile` | Custom Ollama model wrapper (`Context: {context}\nQuestion: {input}`) |


---

##  Setup Guide

### 1️⃣ Install Ollama
<https://ollama.com/download>

```bash
ollama pull qwen3:1.7b
ollama pull nomic-embed-text
ollama create docbot -f Modelfile
```

### 2️⃣ Environment
```bash
python -m venv venv
source venv/bin/activate   # (Windows: venv\Scripts\activate)
pip install -r requirements.txt
```

### 3️⃣ Database
```bash
docker compose up -d       # Starts PostgreSQL + pgvector
```

### 4️⃣ Run DocBot
```bash
python app.py
```
Then open → [http://127.0.0.1:7860](http://127.0.0.1:7860)

---

##  Tech Stack

| Layer | Technology |
|-------|-------------|
| LLM | Qwen 3 1.7B (Ollama) |
| Embeddings | nomic-embed-text-v1 |
| Vector DB | PostgreSQL + pgvector |
| Keyword Search | BM25Okapi (rank_bm25) |
| Rank Fusion | Reciprocal Rank Fusion (RRF) |
| Classifier | LF_BERT_v1 (Fine-tuned TinyBERT 4L) |
| Framework | LangChain |
| Frontend | Gradio 4.x |
| Language | Python 3.10+ |

---

##  Privacy & Security
Everything runs **locally** : all embeddings, storage, and inference happen on your machine.  
No internet connection or API keys required.

---

##  References

1. Qwen 3 1.7B Model — Alibaba/Ollama (2025)
2. TinyBERT: Distilling BERT for Natural Language Understanding — Huawei Noah’s Ark Lab
3. nomic-embed-text: A Truly Open Embedding Model — Nomic AI (2024)
4. LangChain Documentation — LangChain AI (2025)
5. PGVector: Open-source Vector Similarity Search for Postgres
6. Project Sentinel: Fine-tuned Binary Classifier — Mehd1SLH/sentinel-weighted-v1
7. Okapi BM25 Ranking & RRF Logic — rank_bm25 & Custom Implementation

---

**Built with ❤️ for privacy-first research and efficient document reasoning.**
