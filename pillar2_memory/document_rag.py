"""
StoicLM — Advanced Document RAG
================================
Ingests PDFs, text files, and markdown into a vector database (ChromaDB),
then retrieves and heavily scrutinizes them using a Cross-Encoder ML model
to eliminate hallucinations.

Usage:
    rag = DocumentRAG(chroma_client)
    rag.ingest_file("research_paper.pdf")
    results = rag.search("What is the main conclusion?", top_k=3)
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

try:
    from sentence_transformers import CrossEncoder
except ImportError:
    CrossEncoder = None

class DocumentRAG:
    """Advanced Retrieval-Augmented Generation pipeline."""
    
    def __init__(
        self,
        chroma_client,
        collection_name: str = "knowledge_base",
        cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    ):
        """
        Initialize the Document RAG system.
        
        Args:
            chroma_client: A chromadb.PersistentClient instance.
            collection_name: Name of the collection to store documents.
            cross_encoder_model: HuggingFace model ID for the reranker.
        """
        self.chroma = chroma_client
        self.collection = self.chroma.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        
        if CrossEncoder:
            self.reranker = CrossEncoder(cross_encoder_model, max_length=512)
        else:
            print("[RAG] WARNING: sentence-transformers not installed. Reranking disabled.")
            self.reranker = None
            
        self.chunk_size = 1000
        self.chunk_overlap = 200

    def ingest_file(self, file_path: str | Path) -> int:
        """Parse, chunk, and ingest a file into the knowledge base."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Cannot find file: {path}")

        print(f"[RAG] Ingesting {path.name}...")
        
        # 1. Parse text
        text = ""
        if path.suffix.lower() == ".pdf":
            if not fitz:
                raise ImportError("pymupdf is required to read PDFs. Install with: uv add pymupdf")
            doc = fitz.open(path)
            for page in doc:
                text += page.get_text() + "\n"
        else:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
                
        # 2. Semantic Chunking
        chunks = self._chunk_text(text)
        if not chunks:
            print("[RAG] Warning: File was empty.")
            return 0
            
        # 3. Add to Vector DB
        ids = [str(uuid.uuid4()) for _ in chunks]
        metadatas = [{"source": path.name, "chunk_index": i} for i in range(len(chunks))]
        
        self.collection.add(
            documents=chunks,
            metadatas=metadatas,
            ids=ids
        )
        print(f"[RAG] Successfully ingested {len(chunks)} chunks from {path.name}.")
        return len(chunks)

    def search(
        self,
        query: str,
        top_k: int = 3,
        fetch_k: int = 15,
        relevance_threshold: float = -1.0
    ) -> List[Dict[str, Any]]:
        """
        Search for relevant information using Cross-Encoder reranking.
        
        Args:
            query: The user's question.
            top_k: Final number of results to return.
            fetch_k: Initial number of results to retrieve from ChromaDB.
            relevance_threshold: Minimum cross-encoder score to be kept.
            
        Returns:
            List of dictionaries containing 'text', 'source', and 'score'.
        """
        # 1. Initial Retrieval (Vector Search)
        results = self.collection.query(
            query_texts=[query],
            n_results=fetch_k
        )
        
        if not results["documents"] or not results["documents"][0]:
            return []
            
        retrieved_docs = results["documents"][0]
        retrieved_metas = results["metadatas"][0]
        
        # If no reranker, just return top_k
        if not self.reranker:
            final_results = []
            for doc, meta in zip(retrieved_docs[:top_k], retrieved_metas[:top_k]):
                final_results.append({
                    "text": doc,
                    "source": meta["source"],
                    "score": 0.0
                })
            return final_results
            
        # 2. Cross-Encoder Reranking
        # The cross encoder scores pairs of (query, document)
        pairs = [[query, doc] for doc in retrieved_docs]
        scores = self.reranker.predict(pairs)
        
        # 3. Sort by score
        scored_docs = list(zip(scores, retrieved_docs, retrieved_metas))
        scored_docs.sort(key=lambda x: x[0], reverse=True)
        
        # 4. Filter and return
        final_results = []
        for score, doc, meta in scored_docs:
            if score >= relevance_threshold:
                final_results.append({
                    "text": doc,
                    "source": meta["source"],
                    "score": float(score)
                })
                if len(final_results) >= top_k:
                    break
                    
        return final_results

    def _chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping chunks."""
        words = text.split()
        chunks = []
        
        # Simple word-based chunking with overlap
        # ~1000 words is roughly 1300 tokens
        i = 0
        while i < len(words):
            chunk = " ".join(words[i:i + self.chunk_size])
            if chunk.strip():
                chunks.append(chunk)
            i += self.chunk_size - self.chunk_overlap
            
        return chunks
