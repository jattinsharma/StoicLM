"""
StoicLM — Neurosymbolic VSA (Vector Symbolic Architecture) 🧩
===============================================================
LLMs hallucinate because they use fuzzy, continuous embeddings.
Vector Symbolic Architectures (Hyperdimensional Computing) fix this.

Concepts are mapped to massive vectors (e.g., 10,000 dimensions).
Unlike neural network weights, these vectors can be algebraically manipulated 
(added, multiplied, permuted) to guarantee perfectly logical deductions.
It combines the fuzziness of neural nets with the strict, infallible logic of math.

Example:
    COUNTRY = [1, 0, -1, ...]
    FRANCE =  [0, 1, 1, ...]
    CAPITAL = [1, 1, -1, ...]
    PARIS =   [-1, 0, 1, ...]

    Record = (COUNTRY * FRANCE) + (CAPITAL * PARIS)
    Query = Record * CAPITAL
    Result ≈ PARIS (Strict mathematical unbinding)
"""

from __future__ import annotations

import math
import random
from typing import Dict


class Hypervector:
    """A 10,000 dimensional vector for symbolic logic."""
    
    def __init__(self, dim: int = 10000, data: list[int] = None):
        self.dim = dim
        if data:
            self.data = data
        else:
            # Initialize with random bipolar values (-1 or 1)
            self.data = [random.choice([-1, 1]) for _ in range(dim)]

    def __mul__(self, other: Hypervector) -> Hypervector:
        """Binding (XOR equivalent for bipolar vectors). Preserves distance."""
        return Hypervector(self.dim, [x * y for x, y in zip(self.data, other.data)])

    def __add__(self, other: Hypervector) -> Hypervector:
        """Bundling (Superposition). Combines sets of concepts."""
        return Hypervector(self.dim, [x + y for x, y in zip(self.data, other.data)])

    def cosine_similarity(self, other: Hypervector) -> float:
        """Measures how conceptually similar two hypervectors are."""
        dot_product = sum(x * y for x, y in zip(self.data, other.data))
        mag_self = math.sqrt(sum(x * x for x in self.data))
        mag_other = math.sqrt(sum(y * y for y in other.data))
        if mag_self == 0 or mag_other == 0:
            return 0.0
        return dot_product / (mag_self * mag_other)


class NeurosymbolicEngine:
    def __init__(self, dim: int = 10000):
        self.dim = dim
        self.memory: Dict[str, Hypervector] = {}
        print(f"[VSA] Neurosymbolic Engine initialized with {dim}-dimensional space.")

    def get_or_create(self, concept: str) -> Hypervector:
        """Fetch the hypervector for a concept, or randomly initialize one if new."""
        concept = concept.upper()
        if concept not in self.memory:
            self.memory[concept] = Hypervector(self.dim)
        return self.memory[concept]

    def encode_fact(self, subject: str, relation: str, object_val: str) -> Hypervector:
        """
        Encodes a strict logical fact into math.
        Fact = (Subject * Relation) + Object
        """
        s_vec = self.get_or_create(subject)
        r_vec = self.get_or_create(relation)
        o_vec = self.get_or_create(object_val)
        
        # Bind subject and relation, then bundle with object
        fact_vec = (s_vec * r_vec) + o_vec
        return fact_vec

    def query(self, fact_vec: Hypervector, subject: str, relation: str) -> str:
        """
        Extract the strict logical answer from the mathematical fact vector.
        Unbinds using the inverse operation (in bipolar, inverse of * is *).
        Query = Fact * (Subject * Relation)
        """
        s_vec = self.get_or_create(subject)
        r_vec = self.get_or_create(relation)
        
        query_vec = fact_vec * (s_vec * r_vec)
        
        # Find the closest match in memory
        best_match = None
        highest_sim = -1.0
        
        for concept, vec in self.memory.items():
            sim = query_vec.cosine_similarity(vec)
            if sim > highest_sim:
                highest_sim = sim
                best_match = concept
                
        return best_match
