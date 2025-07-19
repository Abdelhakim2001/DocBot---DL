import gradio as gr
from rag_chain import create_rag_chain
from ingest import ingest_pdf, clear_vector_store
import re , html

qa_chain = create_rag_chain()

def handle_upload(file):
    count = ingest_pdf(file.name)
    return f"✅ {count} chunks embedded and stored."

def chat(query, history):
    print(f"Received query: {query}")
    response = qa_chain.run(query)
    print(f"Generated response: {response}")

    # Extract <think>...</think> section if exists
    think_match = re.search(r"<think>(.*?)</think>", response, re.DOTALL)
    if think_match:
        thinking = think_match.group(1).strip()
        response = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip()
        thinking_html = f"""
            <details style="background-color: #2c2c2c; padding: 10px; border-radius: 6px; margin: 5px 0;">
            <summary style="cursor: pointer; font-weight: bold; color: white;">🤖 Thinking...</summary>
            <div style="margin-top: 8px; color: white;">{thinking}</div>
            </details>
            """
    else:
        thinking_html = ""

    # Escape HTML for safety
    response = html.escape(response)

    # Convert **bold** Markdown to <b>...</b>
    response = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", response)

    # Format lists and line breaks
    formatted_response = (
        response
        .replace("\n", "<br>")
        .replace("•", "• ")
        .replace("- ", "<li>")
        .replace("<li>", "</li><li>")  # separates each <li>
    )
    formatted_response = f"<ul>{formatted_response}</li></ul>" if "<li>" in formatted_response else formatted_response

    # Final HTML block
    new_entry = (
        f"<b>👤 You:</b> {query}<br>"
        f"{thinking_html}"
        f"<div style='padding: 10px; margin-top: 5px; border-left: 4px solid #6c63ff;'>"
        f"<b>🤖 DocBot:</b><br>{formatted_response}</div><br><br>"
    )
    history += new_entry
    return "", history

with gr.Blocks() as demo:
    gr.Markdown("## 📄 DocBot — Chat with Your PDF")

    pdf_file = gr.File(label="Upload a PDF", file_types=[".pdf"])
    upload_status = gr.Textbox(label="Status", interactive=False)

    def handle_reset():
        clear_vector_store()
        return "🗑️ Vector store cleared. Ready for new PDF."

    reset_button = gr.Button("🔄 Reset Document Embeddings")
    reset_button.click(fn=handle_reset, outputs=upload_status)

    pdf_file.change(handle_upload, inputs=pdf_file, outputs=upload_status)

    chat_log = gr.HTML(label="Chat Log")
    message = gr.Textbox(label="Ask your document")
    clear_btn = gr.ClearButton([message, chat_log])

    message.submit(chat, [message, chat_log], [message, chat_log])


demo.launch()
