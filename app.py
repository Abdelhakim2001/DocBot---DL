import gradio as gr
from gradio import update
from langchain_ollama import OllamaEmbeddings
from rag_chain import create_rag_chain
from ingest import ingest_pdf, clear_vector_store
import re, html, queue, threading, time
from config import COLLECTION_NAME

clear_vector_store()

def warm_up_embeddings():
    print("🚀 Warming up embedding model...")
    model = OllamaEmbeddings(model="nomic-embed-text")
    # trigger a dummy embedding to load the model in memory
    model.embed_query("warmup")
    print("✅ Embedding model warmed up and ready.")

warm_up_embeddings()

# Reseting and re-creating the RAG pipeline.
qa_chain = None
current_collection_name = None
retrieval_mode = "fixed"  # fixed or adaptive

def reset_qa_chain(send_token=None, collection_name=None):
    global qa_chain, retrieval_mode
    use_collection = collection_name or current_collection_name or COLLECTION_NAME
    qa_chain = create_rag_chain(
        send_token=send_token,
        collection_name=use_collection,
        retrieval_mode=retrieval_mode
    )




# when a PDF is uploaded,run ingestion it and rebuild the RAG pipeline and return the number of chunks created.
def handle_upload(file):
    global current_collection_name
    if file is None:
        return "⚠️ No file selected."
    try:
        count = ingest_pdf(file.name)

        # derive the collection name for this file
        import hashlib
        filehash = hashlib.sha256(open(file.name, "rb").read()).hexdigest()
        current_collection_name = f"chunks_{filehash[:8]}"   # <-- remember it

        reset_qa_chain(collection_name=current_collection_name)  # <-- build chain on that collection
        return f"✅ {count} chunks ready."
    except Exception as e:
        return f"❌ Upload failed: {str(e)}"



# Clears the vector store and resets the chain.
def handle_reset():
    reset_qa_chain()  # ✅ Only resets context
    return "🧠 Chat context reset. Ready for a new document!"

def get_retrieved_chunks(query):
    """ Retrieves chunks from current retriever according to the active mode.
    Returns a list of Document objects. """
    
    global qa_chain
    try:
        retriever = qa_chain.retriever
        docs = retriever.get_relevant_documents(query)
        if not docs:
            return []
        # Always return Document objects
        if isinstance(docs[0], str):
            # Wrap raw strings as Document objects for consistency
            from langchain_core.documents import Document
            docs = [Document(page_content=d, metadata={"similarity": 0.0}) for d in docs]
        return docs
    except Exception as e:
        print(f"⚠️ Retrieval preview error: {e}")
        return []




def chat_stream(query, history):
    global qa_chain, retrieval_mode

    # 1: Retrieve chunks for display
    retrieved_chunks = get_retrieved_chunks(query)
    preview_html = ""
    if retrieved_chunks:
        preview_html = "<details style='margin-top:8px;'><summary>📚 <b>Retrieved Context</b></summary>"
        for i, ch in enumerate(retrieved_chunks, 1):
            score = ch.metadata.get("similarity", 0.0)
            snippet = html.escape(ch.page_content[:300]).replace("\n", " ")
            preview_html += f"<div style='margin:4px 0; color:#ccc; font-size:small;'>[{i}] ({score:.2f}) {snippet}...</div>"


    # 2: Token streaming setup
    q = queue.Queue()
    response_buffer = []
    submission_time = time.time()
    first_token_time = None
    latency_display = ""

    def stream_tokens(token):
        nonlocal first_token_time, latency_display
        if first_token_time is None:
            first_token_time = time.time()
            latency = first_token_time - submission_time
            latency_display = f"<div style='color:gray; font-size:small'>⚡ Response started after {latency:.2f} sec</div>"
        q.put(token)

    reset_qa_chain(send_token=stream_tokens)

    # 3: Background inference thread
    def run_chain():
        qa_chain.invoke({"query": query})
        q.put(None)

    threading.Thread(target=run_chain).start()

    # 4: Stream tokens back
    while True:
        token = q.get()
        if token is None:
            break
        response_buffer.append(token)
        streamed = ''.join(response_buffer)

        # Hide thinking content
        temp_response = streamed
        think_match = re.search(r"<think>(.*?)</think>", temp_response, re.DOTALL)
        if think_match:
            thinking = think_match.group(1).strip()
            temp_response = re.sub(r"<think>.*?</think>", "", temp_response, flags=re.DOTALL).strip()
            thinking_html = f"""
                <details style="background-color: #2c2c2c; padding: 10px; border-radius: 6px; margin: 5px 0;">
                <summary style="cursor: pointer; font-weight: bold; color: white;">🤖 Thinking...</summary>
                <div style="margin-top: 8px; color: white;">{thinking}</div>
                </details>
                """
        else:
            thinking_html = ""

        temp_response = html.escape(temp_response)
        temp_response = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", temp_response)
        formatted = (
            temp_response.replace("\n", "<br>")
            .replace("•", "• ")
            .replace("- ", "<li>")
            .replace("<li>", "</li><li>")
        )
        formatted = f"<ul>{formatted}</li></ul>" if "<li>" in formatted else formatted

        # 5: Combine all sections
        new_entry = (
            f"<b>👤 You:</b> {query}<br>"
            f"<div style='color:gray; font-size:small'>Mode: <b>{retrieval_mode}</b></div>"
            f"{thinking_html}"
            f"<div style='padding: 10px; margin-top: 5px; border-left: 4px solid #6c63ff;'>"
            f"<b>🤖 DocBot:</b><br>{latency_display}{formatted}{preview_html}</div><br><br>"
        )

        yield "", history + new_entry


# Gradio Interface
with gr.Blocks(css="""
    #controls {
        display: flex;
        flex-direction: row;
        justify-content: space-between;
        gap: 2rem;
    }
    #left, #right {
        flex: 1;
    }
    """) as demo:

    gr.Markdown("## 📄 DocBot — Chat with Your PDF")

    # --- Top control row ---
    with gr.Row(elem_id="controls"):
        # LEFT: File upload
        with gr.Column(elem_id="left"):
            pdf_file = gr.File(label="📁 Upload a PDF", file_types=[".pdf"])
            upload_status = gr.Textbox(label="Status", interactive=False)

        # RIGHT: Retrieval mode selector
        with gr.Column(elem_id="right"):
            mode_selector = gr.Dropdown(
                choices=["adaptive", "fixed"],
                value="adaptive",
                label="Retrieval Mode (Context Budgeting)"
            )
            def set_mode(mode):
                global retrieval_mode
                retrieval_mode = mode
                return f"✅ Retrieval mode set to: {mode}"

            mode_output = gr.Textbox(label="Mode Status", interactive=False)
            mode_selector.change(fn=set_mode, inputs=mode_selector, outputs=mode_output)

    # --- Chat Section Below ---
    gr.Markdown("---")
    gr.Markdown("### 💬 Chat with Your Document")

    chat_log = gr.HTML(label="Chat Log")
    message = gr.Textbox(label="Ask your document")
    clear_btn = gr.ClearButton([message, chat_log])

    # clears message and chat history
    reset_button = gr.Button("🔄 Reset Conversation Context")
    reset_button.click(fn=handle_reset, outputs=upload_status).then(
        lambda: ("", ""), None, [message, chat_log]  
    )

    pdf_file.change(handle_upload, inputs=pdf_file, outputs=upload_status)
    message.submit(chat_stream, [message, chat_log], [message, chat_log])


demo.launch()