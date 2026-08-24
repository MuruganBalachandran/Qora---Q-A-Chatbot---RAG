from sentence_transformers import CrossEncoder

class LocalReranker:
    """
    Uses a local HuggingFace Cross-Encoder to re-score and sort retrieved chunks 
    based on their true semantic relevance to the query.
    """
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", top_n: int = 3):
        print(f"[*] Initializing Cross-Encoder Reranker: '{model_name}'")
        # Load the CrossEncoder model
        self.model = CrossEncoder(model_name)
        self.top_n = top_n

    def rerank(self, query: str, chunks: list) -> list:
        """
        Takes a query and a list of Langchain Document chunks, scores them, 
        and returns the top N most relevant chunks.
        """
        if not chunks:
            return []
            
        print(f"[*] Reranking {len(chunks)} chunks to find the best {self.top_n}...")
        
        # Format the input for the CrossEncoder: a list of (query, chunk_text) pairs
        pairs = [[query, chunk.page_content] for chunk in chunks]
        
        # Get the scores for each pair from the ML model
        scores = self.model.predict(pairs)
        
        # Combine the chunks with their new accuracy scores
        scored_chunks = list(zip(chunks, scores))
        
        # Sort the chunks by score in descending order (highest score first)
        scored_chunks.sort(key=lambda x: x[1], reverse=True)
        
        # Return only the top N documents (dropping the scores from the output)
        top_chunks = [chunk for chunk, score in scored_chunks[:self.top_n]]
        
        return top_chunks
