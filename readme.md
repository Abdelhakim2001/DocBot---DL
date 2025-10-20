# 📄 DocBot : Adaptive Local RAG Chatbot (Ollama + pgvector + LangChain)

**DocBot** is a fully local Retrieval-Augmented Generation (RAG) chatbot that lets you **chat with your own PDF documents** securely and efficiently — no cloud APIs, no data leaks.  
It now integrates **Adaptive Context Budgeting (ACB)**, a heuristic method that dynamically selects how many chunks to retrieve per query based on **similarity entropy**, **similarity gap**, and **query length**, balancing **accuracy**, **latency**, and **token cost**.

---

## 🧠 Key Features

### 🔍 Core RAG Pipeline
- PDF ingestion, chunking, and embedding (`512 tokens / 64 overlap` default)
- Local embeddings via **nomic-embed-text**
- Vector search with **pgvector (PostgreSQL)**
- Context-aware responses from **Qwen 3 1.7B** via **Ollama**
- **Token-streaming responses** through a custom threaded callback (`StreamingHandler`)
- **Session-based chunk stores** : each upload creates its own `chunks_<hash>` collection

### 🧮 Adaptive Context Budgeting (ACB)
- Dynamic selection of `k` chunks instead of a fixed top-k
- Heuristics based on:
  - **Similarity gap (θ_gap = 0.1)** : stop when semantic drop is large  
  - **Entropy (ε_entropy = 0.8)** : stop early if retrieval confidence is high  
  - **Query length** : longer questions expand context window  
- Produces variable-sized prompts that reduce redundancy and speed up inference  
- Automatically logs selected k and entropy per query  

### 🧾 Metrics & Logging
Every session is automatically logged to `/logs/` with:
| Field | Description |
|-------|--------------|
| `timestamp` | Query timestamp |
| `doc_name` | Collection name |
| `retrieval_mode` | `fixed` / `adaptive` |
| `question`, `response` | Cleaned text |
| `selected_k` | Number of chunks used |
| `similarities` | Similarity list |
| `entropy` | Normalized entropy of retrieved chunks |
| `latency_sec` | Time to first token |
| `prompt_*_tokens`, `output_tokens`, `total_tokens` | Token statistics |

Logs can be exported to CSV directly from the UI.

---

## 🖥️ Interface Overview

| Section | Description |
|----------|--------------|
| 📂 **Upload PDF** | Loads and embeds a document into pgvector |
| 🔄 **Retrieval Mode** | Switch between `fixed` (top-k) and `adaptive` (ACB) |
| 💬 **Chat Window** | Real-time interactive chat with streamed tokens |
| 💾 **Save Conversation** | Exports all session logs to CSV |
| 🧹 **Reset Context** | Clears conversation and reloads chain |

---

## 🧱 Architecture

```
Gradio UI  →  LangChain RAG Chain  →  Ollama LLM (Qwen 3 1.7B)
             ↘  pgvector store (PostgreSQL)
                ↘  nomic-embed-text embeddings
```

Main components:
| File | Role |
|------|------|
| `app.py` | Launches Gradio UI, handles chat streaming, CSV logging |
| `rag_chain.py` | Builds RAG pipeline + adaptive/fixed retrieval |
| `streaming_handler.py` | Sends new tokens to UI in real time |
| `ingest.py` | Parses and embeds PDFs |
| `config.py` | Database/model configuration |
| `Modelfile` | Custom Ollama model wrapper (`Context: {context}\nQuestion: {input}`) |


---

## 🧰 Setup Guide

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

## 🧠 Tech Stack

| Layer | Technology |
|-------|-------------|
| LLM | Qwen 3 1.7B (Ollama) |
| Embeddings | nomic-embed-text-v1 |
| Vector DB | PostgreSQL + pgvector |
| Framework | LangChain |
| Frontend | Gradio 4.x |
| Language | Python 3.11+ |

---

## 🛡️ Privacy & Security
Everything runs **locally** : all embeddings, storage, and inference happen on your machine.  
No internet connection or API keys required.

---

## 📚 References
1. Qwen 3 1.7B Model — Ollama  
2. nomic-embed-text Model — Ollama  
3. LangChain Documentation (2024)  
4. PGVector GitHub (2024)  
5. El Mehdi, S. (2025). *Adaptive Context Budgeting for Efficient and Secure Local RAG Pipelines: A DocBot Case Study.*

---

**Built with ❤️ for privacy-first research and efficient document reasoning.**
