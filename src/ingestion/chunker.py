import sys
import os
from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# Adding src to sys.path so we can import from ingestion during testing
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class DocumentChunker:
    """
    Handles the splitting of loaded documents into manageable chunks for the LLM.
    Uses a hybrid approach (RecursiveCharacterTextSplitter) to respect paragraph 
    and sentence boundaries rather than just fixed-length cuts.
    """
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Initialize the splitter with our hierarchical logic
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            is_separator_regex=False,
        )

    def split(self, documents: List[Document]) -> List[Document]:
        """
        Splits a list of Documents into chunks.
        """
        if not documents:
            print("[!] No documents provided to the chunker.")
            return []
            
        print(f"[*] Splitting {len(documents)} document pages into chunks...")
        print(f"   (Settings: chunk_size={self.chunk_size}, overlap={self.chunk_overlap})")
        
        chunks = self.splitter.split_documents(documents)
        
        print(f"[+] Created {len(chunks)} chunks from {len(documents)} pages.")
        return chunks

if __name__ == "__main__":
    # Test the chunking process by importing our data loader
    try:
        from ingestion.loader import load_and_clean_documents
        
        docs = load_and_clean_documents()
        if docs:
            chunker = DocumentChunker()
            chunks = chunker.split(docs)
            
            if chunks:
                print(f"\n--- Preview of First Chunk ---")
                print(f"Size: {len(chunks[0].page_content)} characters")
                print(f"Metadata: {chunks[0].metadata}")
                print("-" * 40)
                preview = chunks[0].page_content[:500]
                print(preview + "..." if len(chunks[0].page_content) > 500 else preview)
                print("-" * 40)
    except ImportError as e:
        print(f"Test failed due to import error: {e}")
