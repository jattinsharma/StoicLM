"""
StoicLM — Spatial Graph Memory ("The Mind Palace")
===================================================
A Knowledge Graph implementation that moves StoicLM beyond flat vector embeddings.
Instead of just matching similar text, it builds an interconnected map of concepts,
entities, people, code files, and timelines.

This enables deep, multi-hop reasoning (e.g., finding the connection between a
bug fixed 3 months ago and a library updated yesterday).

Architecture:
    - Uses `networkx` for the underlying directed graph.
    - Entities are Nodes (e.g., "React", "User", "Project X").
    - Relationships are Edges (e.g., "USES", "KNOWS", "DEPENDS_ON").
    - The LLM acts as an "Entity Extractor" to parse raw chat into graph updates.
    - Graph state is persisted to disk as JSON/GraphML.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx

from config import DATA_DIR
from pillar1_inference.llm_inference import InferenceEngine


class GraphMemory:
    """Manages the Spatial Graph Knowledge Base."""

    def __init__(self, engine: InferenceEngine, storage_path: Optional[str] = None):
        self.engine = engine
        self.storage_path = Path(storage_path) if storage_path else DATA_DIR / "mind_palace.json"
        self.graph = nx.DiGraph()
        self._load_graph()

    def _load_graph(self) -> None:
        """Load the graph from disk if it exists."""
        if self.storage_path.exists():
            try:
                data = json.loads(self.storage_path.read_text(encoding="utf-8"))
                self.graph = nx.node_link_graph(data)
                print(f"[MindPalace] Loaded graph with {self.graph.number_of_nodes()} nodes and {self.graph.number_of_edges()} edges.")
            except Exception as e:
                print(f"[MindPalace] Error loading graph: {e}. Starting fresh.")

    def _save_graph(self) -> None:
        """Persist the graph to disk."""
        data = nx.node_link_data(self.graph)
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        self.storage_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def add_node(self, node_id: str, node_type: str = "Concept", attributes: dict = None) -> None:
        """Add an entity to the memory palace."""
        node_id = node_id.strip().lower()
        if not self.graph.has_node(node_id):
            self.graph.add_node(node_id, type=node_type, **(attributes or {}))
        else:
            # Update existing attributes
            if attributes:
                for k, v in attributes.items():
                    self.graph.nodes[node_id][k] = v

    def add_edge(self, source: str, target: str, relation: str, weight: float = 1.0) -> None:
        """Connect two entities."""
        source = source.strip().lower()
        target = target.strip().lower()
        relation = relation.strip().upper()

        if not self.graph.has_node(source):
            self.add_node(source)
        if not self.graph.has_node(target):
            self.add_node(target)

        # If edge exists, maybe update weight
        if self.graph.has_edge(source, target):
            self.graph[source][target]['weight'] = self.graph[source][target].get('weight', 1.0) + 0.1
        else:
            self.graph.add_edge(source, target, relation=relation, weight=weight)
        
        self._save_graph()

    def extract_and_store(self, text: str) -> List[Tuple[str, str, str]]:
        """
        Use the LLM to extract (Entity1, Relation, Entity2) triplets from raw text
        and insert them into the Mind Palace.
        """
        prompt = f"""You are a Knowledge Graph Extractor.
Extract entities and relationships from the following text.
Format your output EXACTLY as a list of triplets separated by pipe | characters.
Ignore conversational filler. Focus on facts, technologies, events, and people.

Example Text: "I'm migrating the backend from Flask to FastAPI because it's faster."
Example Output:
backend | USES | FastAPI
backend | MIGRATED_FROM | Flask
FastAPI | IS | faster

Text to process:
"{text}"

Output ONLY the triplets, one per line. No markdown, no explanations."""

        try:
            # Generate the extraction
            raw_output = self.engine.generate(prompt, max_new_tokens=512, temperature=0.1)
            
            extracted = []
            for line in raw_output.strip().split('\n'):
                parts = [p.strip() for p in line.split('|')]
                if len(parts) == 3:
                    s, r, t = parts
                    self.add_edge(s, t, r)
                    extracted.append((s, r, t))
            
            return extracted
        except Exception as e:
            print(f"[MindPalace] Extraction failed: {e}")
            return []

    def traverse(self, start_node: str, depth: int = 2) -> Dict[str, Any]:
        """
        Explore the Mind Palace starting from a specific concept.
        Returns a subgraph context that can be injected into prompts.
        """
        start_node = start_node.strip().lower()
        if not self.graph.has_node(start_node):
            return {"error": f"Concept '{start_node}' not found in the Mind Palace."}

        # Get the neighborhood up to `depth`
        subgraph_nodes = set(nx.single_source_shortest_path_length(self.graph, start_node, cutoff=depth).keys())
        # Also get incoming paths
        rev_graph = self.graph.reverse()
        subgraph_nodes.update(nx.single_source_shortest_path_length(rev_graph, start_node, cutoff=depth).keys())

        subgraph = self.graph.subgraph(subgraph_nodes)
        
        # Format as readable context
        facts = []
        for u, v, data in subgraph.edges(data=True):
            facts.append(f"{u} [{data.get('relation', 'RELATES_TO')}] {v}")

        return {
            "focus": start_node,
            "nodes_explored": len(subgraph_nodes),
            "facts": facts
        }
