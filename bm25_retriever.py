from rank_bm25 import BM25Okapi
from sqlalchemy import create_engine, text
from langchain_core.documents import Document
from config import PGVECTOR_CONNECTION_STRING

import re

def _tokenize(s: str):
    # basic tokenizer, good enough for English/French mixed PDFs
    return re.findall(r"\w+", s.lower())

class BM25ChunkRetriever:
    def __init__(self, collection_name: str):
        self.collection_name = collection_name
        self.engine = create_engine(PGVECTOR_CONNECTION_STRING)
        self._bm25 = None
        self._docs = []

    def _load_corpus(self):
        with self.engine.connect() as conn:
            rows = conn.execute(
                text("""SELECT chunk_index, content
                        FROM doc_chunks
                        WHERE collection_name = :c
                        ORDER BY chunk_index ASC"""),
                {"c": self.collection_name},
            ).fetchall()

        self._docs = [Document(page_content=r[1], metadata={"chunk_index": r[0]}) for r in rows]
        corpus_tokens = [_tokenize(d.page_content) for d in self._docs]
        self._bm25 = BM25Okapi(corpus_tokens)

    def get_relevant_documents(self, query: str, k: int = 8):
        if self._bm25 is None:
            self._load_corpus()
        scores = self._bm25.get_scores(_tokenize(query))
        # top-k indices by score
        top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        out = []
        for i in top_idx:
            d = self._docs[i]
            out.append(Document(
                page_content=d.page_content,
                metadata={**d.metadata, "bm25": float(scores[i])}
            ))
        return out
