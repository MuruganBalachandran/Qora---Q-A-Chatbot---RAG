from langchain_community.embeddings import HuggingFaceEmbeddings

class LocalEmbedder:
    """
    A wrapper class for our embedding model.
    By centralizing this here, if we ever want to switch to OpenAI, Cohere, 
    or a different local model, we only need to change this one file.
    """
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        print(f"[*] Initializing Embedding Model: '{model_name}'")
        # Initialize the HuggingFace embeddings
        # all-MiniLM-L6-v2 is an excellent, fast model for general text retrieval
        self.embeddings = HuggingFaceEmbeddings(model_name=model_name)
        
    def get_embedder(self):
        """
        Returns the raw Langchain Embeddings object so it can be passed into ChromaDB.
        """
        return self.embeddings
