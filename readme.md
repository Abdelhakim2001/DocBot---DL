# 📄 DocBot — Local PDF Chatbot with RAG (Ollama + pgvector)

DocBot is a local AI-powered assistant that allows you to **chat with your own PDF documents** using Retrieval-Augmented Generation (RAG). It uses:

* 🧠 A **locally hosted Qwen 1.7B LLM** via [Ollama](https://ollama.com/)
* 🔍 **nomic-embed-text** to embed PDF chunks
* 🗃️ **pgvector (PostgreSQL)** to store and search document vectors
* 🖥️ **Gradio** for a simple chat interface

---

## 🚀 Features

* 📂 Upload a PDF document
* ✂️ Automatically extract and chunk its content
* 🔗 Embed chunks using `nomic-embed-text` (via Ollama)
* 🧠 Store and search embeddings using `pgvector`
* 💬 Ask questions and get answers from your document
* 🌐 Works offline — no external API needed

---

## 🛠️ Setup Instructions

### 1. Install Ollama

Download and install Ollama:
👉 [https://ollama.com/download](https://ollama.com/download)

Start the Ollama daemon and verify:

```bash
ollama list
```

### 2. Pull the Required Models

```bash
ollama pull qwen3:1.7b
ollama pull nomic-embed-text
```

---

### 3. Create the Custom Model (docbot)

Make sure your `Modelfile` contains the desired behavior, then run:

```bash
ollama create docbot -f Modelfile
```

To verify:

```bash
ollama list
```

You should see:

```
docbot      ...       qwen3:1.7b
```

---

### 4. Install Python Dependencies

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

---

### 5. Start the Chat Interface

```bash
python app.py
```

Open your browser at:
📍 [http://127.0.0.1:7860](http://127.0.0.1:7860)

---

## 📁 Project Structure

```txt
├── app.py                # Gradio chat interface
├── Modelfile             # Ollama model definition for docbot
├── prompt_template.txt   # Prompt formatting template
├── requirements.txt      # Python dependencies
├── readme.md             # You're here

```

---

## 📚 Upcoming Features

* 📥 PDF upload + chunking + embedding (under development)
* 🔄 LangChain integration for complete RAG flow
* 📊 Embedding visualizer using `visual.html`

---

## 🧠 Tech Stack

* **LLM**: Qwen 1.7B via Ollama
* **Embedding**: nomic-embed-text via Ollama
* **Vector DB**: pgvector (PostgreSQL with vector extension)
* **Frontend**: Gradio 4.x
* **Backend**: Python (LangChain planned)

---

## 🛡️ Local & Private

All inference and embeddings run locally. Your documents never leave your machine.

---

## 🧪 Sample Commands

```bash
# Start base models
ollama run qwen3:1.7b
ollama run nomic-embed-text

# Create your chatbot
ollama create docbot -f Modelfile

# Launch the UI
python app.py
```

---

Built for offline research, learning, and document summarization ✨
