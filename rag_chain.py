from langchain.chains import RetrievalQA
from langchain_community.vectorstores import PGVector
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from config import *
from streaming_handler import StreamingHandler

def create_rag_chain(send_token=None):
    vectorstore = PGVector(
        embedding_function=OllamaEmbeddings(model=EMBEDDING_MODEL),
        collection_name=COLLECTION_NAME,
        connection_string=PGVECTOR_CONNECTION_STRING
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

    if send_token:
        handler = StreamingHandler(send_token)
        llm = OllamaLLM(model="docbot", streaming=True, callbacks=[handler])
    else:
        llm = OllamaLLM(model="docbot")

    return RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
