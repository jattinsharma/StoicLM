"""
StoicLM — Evolutionary Prompt Breeding 🧬
===========================================
Replaces human RLHF with a mathematical Genetic Algorithm.

Instead of guessing the best system prompt for an agent, StoicLM:
    1. Spawns a "Population" of 5 different system prompts.
    2. Tests them against a benchmark dataset (fitness evaluation).
    3. Selects the top 2 performing prompts.
    4. "Breeds" them (Crossover) by asking the LLM to combine their best traits.
    5. Introduces random "Mutations" (e.g., adding a new rule, changing tone).
    6. Repeats for thousands of generations.

Over time, the prompt organically evolves into an alien, hyper-optimized 
instruction set that humans could never have written manually.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import List

from pillar1_inference.llm_inference import InferenceEngine


@dataclass
class PromptChromosome:
    prompt_text: str
    fitness_score: float = 0.0
    generation: int = 0


class EvolutionEngine:
    def __init__(self, engine: InferenceEngine):
        self.engine = engine
        self.population_size = 5
        self.mutation_rate = 0.2  # 20% chance to mutate

        # The benchmark task used to evaluate the prompts
        self.benchmark_task = "Write a Python function to solve the Traveling Salesperson Problem using Dynamic Programming."
        # What a perfect output should look like (used by the Reward Model)
        self.benchmark_criteria = "Must be O(n^2 * 2^n) time complexity, include type hints, handle edge cases (empty graph), and use bitmasking."

    def seed_population(self, base_prompt: str) -> List[PromptChromosome]:
        """Create the first generation by asking the LLM for variations."""
        print("[Evolution] Seeding Generation 0...")
        population = [PromptChromosome(prompt_text=base_prompt)]
        
        for _ in range(self.population_size - 1):
            variation_prompt = f"Rewrite this system prompt to have a slightly different tone or structure, but keep the core meaning:\n\n{base_prompt}"
            variant = self.engine.generate(variation_prompt, max_new_tokens=512, temperature=0.8)
            population.append(PromptChromosome(prompt_text=variant.strip()))
            
        return population

    def evaluate_fitness(self, chromosome: PromptChromosome) -> None:
        """Test the prompt against the benchmark and assign a score."""
        # 1. Generate output using this prompt
        messages = [
            {"role": "system", "content": chromosome.prompt_text},
            {"role": "user", "content": self.benchmark_task}
        ]
        output = self.engine.chat(messages, max_new_tokens=1024, temperature=0.3)

        # 2. Score output using LLM-as-a-judge
        eval_prompt = f"""Evaluate this code out of 100 based on these criteria:
CRITERIA: {self.benchmark_criteria}

OUTPUT TO SCORE:
{output}

Output ONLY the integer score (0-100)."""

        try:
            raw_score = self.engine.generate(eval_prompt, max_new_tokens=10, temperature=0.1)
            # Find first number in string
            import re
            match = re.search(r'\d+', raw_score)
            chromosome.fitness_score = float(match.group()) if match else 0.0
        except Exception:
            chromosome.fitness_score = 0.0

    def crossover(self, parent1: PromptChromosome, parent2: PromptChromosome, gen: int) -> PromptChromosome:
        """Breed two prompts together."""
        breed_prompt = f"""Combine the best traits of these two system prompts into a single, superior prompt.

PROMPT A:
{parent1.prompt_text}

PROMPT B:
{parent2.prompt_text}

Output ONLY the new combined prompt."""
        
        child_text = self.engine.generate(breed_prompt, max_new_tokens=512, temperature=0.5).strip()
        return PromptChromosome(prompt_text=child_text, generation=gen)

    def mutate(self, chromosome: PromptChromosome) -> None:
        """Introduce random changes."""
        if random.random() > self.mutation_rate:
            return
            
        mutate_prompt = f"""Apply a random, unpredictable mutation to this system prompt. 
Change a constraint, add a new bizarre rule, or completely alter its structure to see if it performs better.

PROMPT:
{chromosome.prompt_text}

Output ONLY the mutated prompt."""
        
        mutated_text = self.engine.generate(mutate_prompt, max_new_tokens=512, temperature=0.9).strip()
        chromosome.prompt_text = mutated_text

    def run_generation(self, current_population: List[PromptChromosome], generation_number: int) -> List[PromptChromosome]:
        """Run one full cycle of GA."""
        print(f"\n[Evolution] --- Generation {generation_number} ---")
        
        # 1. Evaluate
        for i, chromo in enumerate(current_population):
            print(f"  Evaluating individual {i+1}/{len(current_population)}...")
            self.evaluate_fitness(chromo)
            
        # 2. Sort by fitness
        current_population.sort(key=lambda x: x.fitness_score, reverse=True)
        print(f"  Best score this generation: {current_population[0].fitness_score}/100")
        
        # 3. Select Top 2 (Elitism)
        parent1, parent2 = current_population[0], current_population[1]
        
        # 4. Create new population
        new_population = [
            PromptChromosome(prompt_text=parent1.prompt_text, generation=generation_number),  # Keep the best as is
            PromptChromosome(prompt_text=parent2.prompt_text, generation=generation_number)
        ]
        
        # 5. Breed and Mutate
        while len(new_population) < self.population_size:
            child = self.crossover(parent1, parent2, generation_number)
            self.mutate(child)
            new_population.append(child)
            
        return new_population
