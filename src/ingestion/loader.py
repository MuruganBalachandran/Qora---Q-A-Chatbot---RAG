import os
import re
from typing import List
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_core.documents import Document

# Define the path to the raw data folder
RAW_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "data", "raw")

def clean_text(text: str) -> str:
    """
    Cleans the raw text extracted from documents to improve LLM generation quality.
    """
    if not text:
        return ""
        
    # 1. Remove hyphenation at the end of lines
    text = re.sub(r'-\n+', '', text)
    
    # 2. Replace multiple newlines and spaces with a single space. 
    text = re.sub(r'\s+', ' ', text)
    
    # 3. Strip leading and trailing whitespace
    return text.strip()

def load_and_clean_documents(data_dir: str = RAW_DATA_DIR) -> List[Document]:
    """
    Loads all PDF documents from the raw data directory and cleans their text content.
    """
    print(f"Looking for documents in: {data_dir}")
    
    # Setup the DirectoryLoader to find all PDFs and load them using PyPDFLoader
    loader = DirectoryLoader(
        data_dir, 
        glob="**/*.pdf", 
        loader_cls=PyPDFLoader,
        show_progress=True
    )
    
    print("[*] Loading raw documents...")
    try:
        raw_documents = loader.load()
    except Exception as e:
        print(f"[!] Error loading documents: {e}")
        return []
        
    if not raw_documents:
        print("[!] No PDFs found in the 'data/raw' directory. Please add some PDFs to test.")
        return []
        
    print(f"[+] Loaded {len(raw_documents)} total pages across all PDFs.")
    
    # Clean the documents
    print("[*] Cleaning document text...")
    cleaned_documents = []
    for doc in raw_documents:
        cleaned_text = clean_text(doc.page_content)
        
        if cleaned_text:
            cleaned_doc = Document(page_content=cleaned_text, metadata=doc.metadata)
            cleaned_documents.append(cleaned_doc)
        
    print(f"[+] Data cleaning complete. Yielded {len(cleaned_documents)} clean pages.")
    return cleaned_documents

if __name__ == "__main__":
    docs = load_and_clean_documents()
    if docs:
        print("\n--- Preview of First Cleaned Page ---")
        print(f"Source: {docs[0].metadata.get('source')}")
        print("-" * 40)
        preview = docs[0].page_content[:500]
        print(preview + "..." if len(docs[0].page_content) > 500 else preview)
        print("-" * 40)
