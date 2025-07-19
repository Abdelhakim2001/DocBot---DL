from langchain.chains import RetrievalQA
from langchain_community.vectorstores import PGVector
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from config import *

def create_rag_chain():
    vectorstore = PGVector(
        embedding_function=OllamaEmbeddings(model=EMBEDDING_MODEL),
        collection_name=COLLECTION_NAME,
        connection_string=PGVECTOR_CONNECTION_STRING
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    llm = OllamaLLM(model="docbot")
    return RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
