from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import PGVector
from langchain_ollama import OllamaEmbeddings
from sqlalchemy import create_engine, text
from config import *
import hashlib, os
from sqlalchemy import create_engine, text

# --- Ensure the pdf_cache table exists on startup ---
def init_cache_table():
    engine = create_engine(PGVECTOR_CONNECTION_STRING)
    with engine.connect() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS pdf_cache (
                id SERIAL PRIMARY KEY,
                filename TEXT,
                filehash TEXT UNIQUE,
                collection_name TEXT,
                chunk_count INT,
                created_at TIMESTAMP DEFAULT NOW()
            );
        """))
        conn.commit()
    print("✅ pdf_cache table is ready.")

# Call this once at module import
init_cache_table()


def compute_pdf_hash(pdf_path):
    with open(pdf_path, "rb") as f:
        pdf_bytes = f.read()
    return hashlib.sha256(pdf_bytes).hexdigest()


def ingest_pdf(pdf_path):
    engine = create_engine(PGVECTOR_CONNECTION_STRING)
    filehash = compute_pdf_hash(pdf_path)
    basename = os.path.basename(pdf_path)
    collection_name = f"chunks_{filehash[:8]}"  # unique per file

    # ✅ Check cache first
    with engine.connect() as conn:
        existing = conn.execute(
            text("SELECT chunk_count FROM pdf_cache WHERE filehash = :h"),
            {"h": filehash},
        ).fetchone()

        if existing:
            print(f"📂 Cached version found for {basename}. Using collection {collection_name}.")
            return existing[0]

    # 🧩 Read and process the PDF
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    for doc in documents:
        if hasattr(doc, "page_content"):
            doc.page_content = doc.page_content.replace("\x00", "")

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(documents)

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    # ✅ Create a new collection just for this file (no pre_delete!)
    PGVector.from_documents(
        documents=chunks,
        embedding=embeddings,
        connection_string=PGVECTOR_CONNECTION_STRING,
        collection_name=collection_name,
        pre_delete_collection=False,
    )

    # ✅ Record in cache
    with engine.connect() as conn:
        conn.execute(
            text(
                "INSERT INTO pdf_cache (filename, filehash, collection_name, chunk_count) VALUES (:f, :h, :c, :n)"
            ),
            {"f": basename, "h": filehash, "c": collection_name, "n": len(chunks)},
        )
        conn.commit()

    print(f"✅ Embedded {basename} into {collection_name} and cached.")
    return len(chunks)


# Function to clear the vector store (both embeddings and collection metadata)
def clear_vector_store():
    """
    Fully clears all pgvector embeddings, collections, and cached metadata.
    Called only once at app startup.
    """
    try:
        engine = create_engine(PGVECTOR_CONNECTION_STRING)
        with engine.connect() as conn:
            # Delete all embeddings
            conn.execute(text("DELETE FROM langchain_pg_embedding"))
            conn.execute(text("DELETE FROM langchain_pg_collection"))
            conn.execute(text("DELETE FROM pdf_cache"))  # optional if using cache
            conn.commit()
        print("🧹 Database cleared on startup.")
    except Exception as e:
        print(f"❌ SQL deletion failed: {e}")



