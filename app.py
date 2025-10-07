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
def reset_qa_chain(send_token=None, collection_name=None):
    global qa_chain
    # fall back to default only if nothing is set yet
    use_collection = collection_name or current_collection_name or COLLECTION_NAME
    qa_chain = create_rag_chain(send_token=send_token, collection_name=use_collection)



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
        return f"✅ {count} chunks ready from {current_collection_name}."
    except Exception as e:
        return f"❌ Upload failed: {str(e)}"



# Clears the vector store and resets the chain.
def handle_reset():
    reset_qa_chain()  # ✅ Only resets context
    return "🧠 Chat context reset. Ready for a new document!"



def chat_stream(query, history):

    # Creating a queue to hold the streamed tokens and a buffer to accumulate them.
    q = queue.Queue()
    response_buffer = []

    # Tracking Latency
    submission_time = time.time()
    first_token_time = None
    latency_display = ""  # ✅ Initialize outside so it's accessible later

    # Streaming Tokens Callback
    def stream_tokens(token):
        nonlocal first_token_time, latency_display
        if first_token_time is None:
            first_token_time = time.time()
            latency = first_token_time - submission_time
            latency_display = f"<div style='color:gray; font-size:small'>⚡ Response started after {latency:.2f} sec</div>"
        q.put(token)

    # Rebuilding RAG Chain with Callback
    reset_qa_chain(send_token=stream_tokens)

    # Launch LLM chain in Background
    def run_chain():
        qa_chain.invoke({"query": query})
        q.put(None)

    # Starting the RAG chain in a separate thread, so UI stays responsive.
    threading.Thread(target=run_chain).start()


    # Streaming Response Back to User
    while True:
        token = q.get()
        if token is None:
            break
        response_buffer.append(token)
        streamed = ''.join(response_buffer)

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

        new_entry = (
            f"<b>👤 You:</b> {query}<br>"
            f"{thinking_html}"
            f"<div style='padding: 10px; margin-top: 5px; border-left: 4px solid #6c63ff;'>"
            f"<b>🤖 DocBot:</b><br>{latency_display}{formatted}</div><br><br>"
        )

        yield "", history + new_entry


# Gradio Interface
with gr.Blocks() as demo:
    gr.Markdown("## 📄 DocBot — Chat with Your PDF")

    pdf_file = gr.File(label="Upload a PDF", file_types=[".pdf"])
    upload_status = gr.Textbox(label="Status", interactive=False)

    chat_log = gr.HTML(label="Chat Log")
    message = gr.Textbox(label="Ask your document")
    clear_btn = gr.ClearButton([message, chat_log])

    reset_button = gr.Button("🔄 Reset Conversation Context")
    reset_button.click(fn=handle_reset, outputs=upload_status).then(
        lambda: ("", ""), None, [message, chat_log]  # clears message and chat history
    )

    pdf_file.change(handle_upload, inputs=pdf_file, outputs=upload_status)
    message.submit(chat_stream, [message, chat_log], [message, chat_log])

demo.launch()