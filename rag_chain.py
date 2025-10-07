from langchain.chains import RetrievalQA
from langchain_community.vectorstores import PGVector
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from config import *
from streaming_handler import StreamingHandler

def create_rag_chain(send_token=None, collection_name=COLLECTION_NAME):

    # Connecting to the PGVector collection that stores the document embeddings
    vectorstore = PGVector(
        embedding_function=OllamaEmbeddings(model=EMBEDDING_MODEL),
        collection_name=collection_name,
        connection_string=PGVECTOR_CONNECTION_STRING
    )

    # Creating a retriever to find the top k relevant chunks for each query.
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

    # If a token is provided, use the StreamingHandler to stream the response.
    if send_token:
        handler = StreamingHandler(send_token)
        llm = OllamaLLM(model="docbot", streaming=True, callbacks=[handler])

    # Otherwise, use the OllamaLLM without streaming.
    else:
        llm = OllamaLLM(model="docbot")

    # Returning a complete RAG chain that answers queries using the retriever and LLM.
    return RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
