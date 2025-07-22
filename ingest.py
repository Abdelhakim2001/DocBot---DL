from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import PGVector
from langchain_ollama import OllamaEmbeddings
from sqlalchemy import create_engine, text
from config import *

def ingest_pdf(pdf_path):

    # Reading and converting the pdf into document objects
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    # Removing null bytes and characters that could crash the model or DB from content
    for doc in documents:
        if hasattr(doc, 'page_content'):
            doc.page_content = doc.page_content.replace('\x00', '')

    # Splitting the documents into smaller chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(documents)

    # Loading the Ollama embeddings model
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    PGVector.from_documents(
        documents=chunks,
        embedding=embeddings,
        connection_string=PGVECTOR_CONNECTION_STRING,
        collection_name=COLLECTION_NAME,
        pre_delete_collection=True
    )
    return len(chunks)

# Function to clear the vector store (both embeddings and collection metadata)
def clear_vector_store():
    try:
        engine = create_engine(PGVECTOR_CONNECTION_STRING)
        with engine.connect() as conn:
            conn.execute(text("DELETE FROM langchain_pg_embedding WHERE collection_id IN (SELECT uuid FROM langchain_pg_collection WHERE name = :name)"), {"name": COLLECTION_NAME})
            conn.execute(text("DELETE FROM langchain_pg_collection WHERE name = :name"), {"name": COLLECTION_NAME})
            conn.commit()
        print("✅ Vector store cleared.")
    except Exception as e:
        print(f"❌ SQL deletion failed: {e}")

