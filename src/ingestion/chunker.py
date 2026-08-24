import sys
import os
from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config import settings

class DocumentChunker:
    """
    Handles the splitting of loaded documents into manageable chunks for the LLM.
    Uses a hybrid approach (RecursiveCharacterTextSplitter) to respect paragraph 
    and sentence boundaries rather than just fixed-length cuts.
    """
    def __init__(self, chunk_size: int = settings.CHUNK_SIZE, chunk_overlap: int = settings.CHUNK_OVERLAP):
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
