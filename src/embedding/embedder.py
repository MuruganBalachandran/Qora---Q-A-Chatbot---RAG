import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from langchain_huggingface import HuggingFaceEmbeddings
from config import settings

class LocalEmbedder:
    """
    A wrapper class for our embedding model.
    By centralizing this here, if we ever want to switch to OpenAI, Cohere, 
    or a different local model, we only need to change this one file.
    """
    def __init__(self, model_name: str = settings.EMBEDDING_MODEL):
        print(f"[*] Initializing Embedding Model: '{model_name}'")
        # Initialize the HuggingFace embeddings
        self.embeddings = HuggingFaceEmbeddings(model_name=model_name)
        
    def get_embedder(self):
        """
        Returns the raw Langchain Embeddings object so it can be passed into ChromaDB.
        """
        return self.embeddings
