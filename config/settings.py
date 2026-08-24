import os

# Base directory of the project (Root of the repository)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 1. PATH CONFIGURATIONS
RAW_DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
VECTOR_DB_DIR = os.path.join(BASE_DIR, "data", "vectordb")

# 2. INGESTION (CHUNKING) CONFIGURATIONS
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# 3. MODEL CONFIGURATIONS
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
GENERATION_MODEL = "llama3"

# 4. RETRIEVAL CONFIGURATIONS
RETRIEVER_K = 10         # Number of chunks to initially fetch via fast vector search
RERANKER_TOP_N = 3       # Number of chunks to keep after deep semantic reranking
