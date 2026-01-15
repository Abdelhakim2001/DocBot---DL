import gradio as gr
from gradio import update
from langchain_ollama import OllamaEmbeddings
from rag_chain import create_rag_chain
from ingest import ingest_pdf, clear_vector_store
import re, html, queue, threading, time, csv, os, json
from datetime import datetime
from config import COLLECTION_NAME

# === Global variables ===
LOG_BUFFER = []
qa_chain = None
current_collection_name = None
filtering_enabled = False  # Changed from retrieval_mode

os.makedirs("logs", exist_ok=True)

# === Initialization ===
clear_vector_store()

def warm_up_embeddings():
    print("🚀 Warming up embedding model...")
    model = OllamaEmbeddings(model="nomic-embed-text")
    model.embed_query("warmup")
    print("✅ Embedding model warmed up and ready.")

warm_up_embeddings()


# === Utility ===
def clean_for_csv(text: str) -> str:
    """Sanitize text for clean one-line CSV export."""
    import html, re
    text = re.sub(r"<.*?>", "", text)
    text = text.replace("\n", " ").replace("\r", " ")
    text = text.replace(",", ";").replace('"', "'")
    return html.unescape(text.strip())

def estimate_tokens(text: str) -> int:
    """ Approximate token count based on average 4 characters per token. """
    return max(1, len(text) // 4)


# === RAG Reset ===
def reset_qa_chain(send_token=None, collection_name=None):
    global qa_chain, filtering_enabled
    use_collection = collection_name or current_collection_name or COLLECTION_NAME
    # Pass filtering_enabled instead of retrieval_mode
    qa_chain = create_rag_chain(
        send_token=send_token,
        collection_name=use_collection,
        enable_filtering=filtering_enabled 
    )


# === PDF Upload ===
def handle_upload(file):
    global current_collection_name
    if file is None:
        return "⚠️ No file selected."
    try:
        count = ingest_pdf(file.name)
        import hashlib
        filehash = hashlib.sha256(open(file.name, "rb").read()).hexdigest()
        current_collection_name = f"chunks_{filehash[:8]}"
        reset_qa_chain(collection_name=current_collection_name)
        return f"✅ {count} chunks ready from {current_collection_name}."
    except Exception as e:
        return f"❌ Upload failed: {str(e)}"


# === Reset Context & Save ===
def handle_reset():
    reset_qa_chain()
    return "🧠 Chat context reset. Ready for a new document!"


def save_logs_to_csv():
    """Write all logged interactions to a timestamped CSV file."""
    global LOG_BUFFER, filtering_enabled
    if not LOG_BUFFER:
        print("ℹ️ No logs to save.")
        return "ℹ️ No data to save."

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"logs/session_filter_{filtering_enabled}_{ts}.csv"

    fieldnames = [
        "timestamp", "doc_name", "filtering_enabled",
        "question", "response", "selected_k",
        "sentinel_scores", "latency_sec",
        "prompt_question_tokens", "prompt_context_tokens",
        "prompt_tokens", "output_tokens", "total_tokens"
    ]

    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(LOG_BUFFER)

    print(f"💾 Saved {len(LOG_BUFFER)} entries to {filename}")
    LOG_BUFFER.clear()
    return f"💾 Results saved to {filename}"


# === Retrieve Chunks ===
def get_retrieved_chunks(query):
    global qa_chain
    try:
        retriever = qa_chain.retriever
        docs = retriever.invoke(query)
        if not docs:
            return []
        from langchain_core.documents import Document
        if isinstance(docs[0], str):
            docs = [Document(page_content=d, metadata={"similarity": 0.0}) for d in docs]
        return docs
    except Exception as e:
        print(f"⚠️ Retrieval preview error: {e}")
        return []


# === Chat Stream with Token Logging ===
def chat_stream(query, history):
    global qa_chain, filtering_enabled, LOG_BUFFER
    if history is None: history = ""

    q = queue.Queue()
    response_buffer = []
    submission_time = time.time()
    first_token_time = None
    latency_display = ""

    reset_qa_chain(send_token=lambda t: q.put(t))
    
    # 1️⃣ Retrieve relevant chunks (Preview)
    retrieved_chunks = get_retrieved_chunks(query)
    preview_html = ""
    if retrieved_chunks:
        preview_html = "<details style='margin-top:8px;'><summary>📚 <b>Retrieved Context</b></summary>"
        for i, ch in enumerate(retrieved_chunks, 1):
            # Show Sentinel Score if available, else standard info
            score_label = "Sentinel Score" if "sentinel_score" in ch.metadata else "Score"
            score_val = ch.metadata.get("sentinel_score", ch.metadata.get("vector_score", 0.0))
            
            snippet = html.escape(ch.page_content[:300]).replace("\n", " ")
            preview_html += f"<div style='margin:4px 0; color:#ccc; font-size:small;'>[{i}] {score_label}: {score_val:.4f} <br> {snippet}...</div>"
        preview_html += "</details>"

    def stream_tokens(token):
        nonlocal first_token_time, latency_display
        if first_token_time is None and token.strip():
            first_token_time = time.time()
            latency = first_token_time - submission_time
            latency_display = f"<div style='color:gray; font-size:small'>⚡ Response started after {latency:.2f} sec</div>"
        q.put(token)

    reset_qa_chain(send_token=stream_tokens)
    
    # === ⏳ Show temporary "thinking" message ===
    yield "", history + f"<b>👤 You:</b> {query}<br><i>🤖 Thinking...</i>"

    # 3️⃣ Background inference
    def run_chain():
        qa_chain.invoke({"query": query})
        q.put(None)

    threading.Thread(target=run_chain).start()

    # 4️⃣ Streaming + dynamic UI
    streamed_text = ""
    while True:
        token = q.get()
        if token is None:
            break
        response_buffer.append(token)
        streamed_text = ''.join(response_buffer)
        temp_display = streamed_text

        formatted = html.escape(temp_display)
        formatted = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", formatted)
        formatted = (
            formatted.replace("\n", "<br>")
            .replace("•", "• ")
            .replace("- ", "<li>")
            .replace("<li>", "</li><li>")
        )
        formatted = f"<ul>{formatted}</li></ul>" if "<li>" in formatted else formatted
        
        filter_status = "ON" if filtering_enabled else "OFF"
        
        new_entry = (
            f"<b>👤 You:</b> {query}<br>"
            f"<div style='color:gray; font-size:small'>Sentinel Filtering: <b>{filter_status}</b></div>"
            f"<div style='padding: 10px; margin-top: 5px; border-left: 4px solid #6c63ff;'>"
            f"<b>🤖 DocBot:</b><br>{latency_display}{formatted}{preview_html}</div><br><br>"
        )

        yield "", history + new_entry

    # 5️⃣ Log results
    if retrieved_chunks:
        latency = round(first_token_time - submission_time, 3) if first_token_time else 0.0
        clean_response = re.sub(r"<think>.*?</think>", "", streamed_text, flags=re.DOTALL)
        clean_response = re.sub(r"Thinking\.*.*?done thinking\.*", "", clean_response, flags=re.DOTALL | re.IGNORECASE).strip()

        prompt_question_tokens = estimate_tokens(query)
        prompt_context_tokens = estimate_tokens(" ".join(ch.page_content for ch in retrieved_chunks))
        prompt_tokens = prompt_question_tokens + prompt_context_tokens
        output_tokens = estimate_tokens(clean_response)
        total_tokens = prompt_tokens + output_tokens

        entry = {
            "timestamp": datetime.now().isoformat(),
            "doc_name": current_collection_name,
            "filtering_enabled": filtering_enabled,
            "question": clean_for_csv(query),
            "response": clean_for_csv(clean_response),
            "selected_k": len(retrieved_chunks),
            "sentinel_scores": [ch.metadata.get("sentinel_score", -1.0) for ch in retrieved_chunks],
            "latency_sec": latency,
            "prompt_question_tokens": prompt_question_tokens,
            "prompt_context_tokens": prompt_context_tokens,
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens
        }
        LOG_BUFFER.append(entry)
        print(f"🧾 Logged QA pair (Filtering: {filtering_enabled}) latency={latency}s k={entry['selected_k']}")


# === Gradio Interface ===
with gr.Blocks(css="""
    #controls {
        display: flex;
        flex-direction: row;
        justify-content: space-between;
        gap: 2rem;
    }
    #left, #right { flex: 1; }
""") as demo:

    gr.Markdown("## 📄 DocBot — Chat with Your PDF (Sentinel Enhanced)")

    # === Top Controls ===
    with gr.Row(elem_id="controls"):
        with gr.Column(elem_id="left"):
            pdf_file = gr.File(label="📁 Upload a PDF", file_types=[".pdf"])
            upload_status = gr.Textbox(label="Status", interactive=False)

        with gr.Column(elem_id="right"):
            # === CHANGED: Checkbox for Filtering ===
            filter_checkbox = gr.Checkbox(
                value=False,
                label="Enable Sentinel Semantic Filtering (TinyBERT)",
                info="Filters out hallucinations and irrelevant chunks."
            )

            def set_filter_mode(enabled):
                global filtering_enabled
                filtering_enabled = enabled
                return f"✅ Sentinel Filtering: {'Enabled' if enabled else 'Disabled'}"

            mode_output = gr.Textbox(label="System Status", interactive=False)
            filter_checkbox.change(fn=set_filter_mode, inputs=filter_checkbox, outputs=mode_output)

            save_button = gr.Button("💾 Save Conversation to CSV")
            save_output = gr.Textbox(label="Save Status", interactive=False)

    # === Chat Section ===
    gr.Markdown("---")
    gr.Markdown("### 💬 Chat with Your Document")

    chat_log = gr.HTML(label="Chat Log")
    message = gr.Textbox(label="Ask your document")
    clear_btn = gr.ClearButton([message, chat_log])

    reset_button = gr.Button("🔄 Reset Conversation Context")
    reset_button.click(fn=handle_reset, outputs=upload_status).then(
        lambda: ("", ""), None, [message, chat_log]
    )

    def save_conversation():
        return save_logs_to_csv()

    save_button.click(fn=save_conversation, outputs=save_output).then(
        lambda: ("", ""), None, [message, chat_log]
    )

    pdf_file.change(handle_upload, inputs=pdf_file, outputs=upload_status)
    message.submit(chat_stream, [message, chat_log], [message, chat_log])

demo.launch()