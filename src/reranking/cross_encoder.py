import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from sentence_transformers import CrossEncoder
from config import settings

class LocalReranker:
    """
    Uses a local HuggingFace Cross-Encoder to re-score and sort retrieved chunks 
    based on their true semantic relevance to the query.
    """
    def __init__(self, model_name: str = settings.RERANKER_MODEL, top_n: int = settings.RERANKER_TOP_N):
        print(f"[*] Initializing Cross-Encoder Reranker: '{model_name}'")
        self.model = CrossEncoder(model_name)
        self.top_n = top_n

    def rerank(self, query: str, chunks: list) -> list:
        if not chunks:
            return []
            
        print(f"[*] Reranking {len(chunks)} chunks to find the best {self.top_n}...")
        pairs = [[query, chunk.page_content] for chunk in chunks]
        scores = self.model.predict(pairs)
        scored_chunks = list(zip(chunks, scores))
        scored_chunks.sort(key=lambda x: x[1], reverse=True)
        top_chunks = [chunk for chunk, score in scored_chunks[:self.top_n]]
        return top_chunks
