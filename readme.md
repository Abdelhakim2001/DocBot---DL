# 📄 DocBot — Local PDF Chatbot with RAG (Ollama + pgvector)

DocBot is a local AI-powered assistant that allows you to **chat with your own PDF documents** using Retrieval-Augmented Generation (RAG). It uses:

* 🧠 A **locally hosted Qwen 1.7B LLM** via [Ollama](https://ollama.com/)
* 🧬 **nomic-embed-text** to embed PDF chunks
* 📃 **pgvector (PostgreSQL)** to store and search document vectors
* 🧹 **LangChain** for chaining retrieval and response
* 💽 **Gradio** for a real-time chat interface with streamed tokens

---

## 🚀 Features

* 📂 Upload and parse any PDF
* ✂️ Automatic chunking (512 tokens with 64 overlap)
* 🔗 Embedding via `nomic-embed-text`
* 📃 Storage and similarity search using `pgvector`
* 💬 Ask questions in a streaming chat interface
* 🔄 Reset document and regenerate embeddings
* 🌐 Works entirely offline

---

## 🛠️ Setup Instructions

### 1. Install Ollama

👉 [https://ollama.com/download](https://ollama.com/download)

```bash
ollama list
```

### 2. Pull Required Models

```bash
ollama pull qwen3:1.7b
ollama pull nomic-embed-text
```

---

### 3. Create the DocBot Model

Make sure your `Modelfile` is in place:

```bash
ollama create docbot -f Modelfile
ollama list
```

Expected:

```
docbot  ...  qwen3:1.7b
```

---

### 4. Set Up Python Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

---

### 5. Launch the App

```bash
python app.py
```

Open your browser:
📍 [http://127.0.0.1:7860](http://127.0.0.1:7860)

---

## 📁 Project Structure

```bash
├── app.py                  # Gradio chat interface with streaming
├── config.py               # Configuration constants
├── ingest.py               # PDF loader, chunker, embedder
├── rag_chain.py            # RAG chain setup with streaming
├── streaming_handler.py    # Custom LangChain token stream handler
├── Modelfile               # Ollama custom model definition
├── prompt_template.txt     # Basic prompt wrapper (future enhancement)
├── requirements.txt        # Dependencies
├── docker-compose.yml      # (Optional) for DB setup
└── readme.md               # You are here
```

---

## 🧠 Tech Stack

* **LLM**: Qwen 1.7B via Ollama
* **Embedding**: nomic-embed-text
* **Vector DB**: pgvector (PostgreSQL)
* **RAG Framework**: LangChain
* **Frontend**: Gradio 4.x
* **Backend**: Python

---

## 🛡️ Privacy First

Everything runs locally — no external calls, no cloud APIs.

---

## 🧪 Dev Commands

```bash
# Run LLM + Embedder
ollama run qwen3:1.7b
ollama run nomic-embed-text

# Create chatbot model
ollama create docbot -f Modelfile

# Start interface
python app.py
```

---

Built for researchers, developers, and privacy-first PDF analysis ✨
