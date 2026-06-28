import json
from typing import Dict, Any
from .tool_registry import Tool

def build_knowledge_search_tool(document_rag) -> Tool:
    """
    Builds a Tool for searching the Document RAG knowledge base.
    Requires a DocumentRAG instance injected at runtime.
    """
    
    def search_knowledge_base(query: str) -> str:
        if not document_rag:
            return "Error: Document RAG system is not initialized. Cannot search documents."
            
        try:
            results = document_rag.search(query, top_k=3, fetch_k=10, relevance_threshold=-5.0)
            if not results:
                return "No relevant information found in the knowledge base."
                
            formatted = []
            for i, res in enumerate(results, 1):
                formatted.append(f"--- Document {i} (Source: {res['source']}) ---\n{res['text']}\n")
                
            return "\n".join(formatted)
        except Exception as e:
            return f"Error searching knowledge base: {e}"

    class KnowledgeSearchTool(Tool):
        @property
        def name(self) -> str:
            return "search_knowledge_base"
            
        @property
        def description(self) -> str:
            return "Search through the user's uploaded documents, PDFs, and knowledge base. Use this whenever the user asks about their own files or specific internal knowledge."
            
        @property
        def parameters_schema(self) -> dict:
            return {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The specific question or search query to find in the documents."
                    }
                },
                "required": ["query"]
            }
            
        def execute(self, input_data: Any) -> str:
            if isinstance(input_data, dict):
                query = input_data.get("query", "")
            else:
                query = str(input_data)
                
            return search_knowledge_base(query)

    return KnowledgeSearchTool()
