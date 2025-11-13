"""
KAG (Knowledge-Augmented Generation) Module
Triển khai Phase 4 của tác giả: Generation với KAG algorithm
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
import networkx as nx
from sentence_transformers import SentenceTransformer
import openai
import os

from src.config import Config


class GeneratorKAG:
    """
    KAG (Knowledge-Augmented Generation) implementation
    Triển khai Algorithm 2 trong paper của tác giả
    """
    
    def __init__(
        self,
        embedding_model: SentenceTransformer = None,
        llm_provider: str = None,
        api_key: str = None
    ):
        """
        Initialize KAG generator
        
        Args:
            embedding_model: Sentence transformer for embeddings
            llm_provider: "openai" or "huggingface"
            api_key: API key for LLM provider
        """
        self.config = Config()
        
        # Load embedding model
        if embedding_model is None:
            print(f"Loading embedding model: {self.config.EMBEDDING_MODEL}")
            self.embedding_model = SentenceTransformer(self.config.EMBEDDING_MODEL)
        else:
            self.embedding_model = embedding_model
        
        # Setup LLM
        self.llm_provider = llm_provider or self.config.LLM_PROVIDER
        
        if self.llm_provider == "openai":
            self.api_key = api_key or self.config.OPENAI_API_KEY or os.getenv("OPENAI_API_KEY")
            if self.api_key:
                openai.api_key = self.api_key
            else:
                print("WARNING: OpenAI API key not found. Generation will fail.")
        
        # Cache for embeddings
        self.embedding_cache = {}
    
    def compute_semantic_similarity(
        self,
        text1: str,
        text2: str
    ) -> float:
        """
        Compute semantic similarity between two texts
        Theo công thức: similarity(a, b) = cosine_similarity(E(a), E(b))
        
        Args:
            text1: First text
            text2: Second text
            
        Returns:
            Similarity score [0, 1]
        """
        # Get embeddings (with caching)
        if text1 not in self.embedding_cache:
            self.embedding_cache[text1] = self.embedding_model.encode(
                text1, convert_to_numpy=True
            )
        
        if text2 not in self.embedding_cache:
            self.embedding_cache[text2] = self.embedding_model.encode(
                text2, convert_to_numpy=True
            )
        
        emb1 = self.embedding_cache[text1]
        emb2 = self.embedding_cache[text2]
        
        # Cosine similarity
        similarity = np.dot(emb1, emb2) / (
            np.linalg.norm(emb1) * np.linalg.norm(emb2)
        )
        
        return float(similarity)
    
    def filter_candidates_by_similarity(
        self,
        candidates: List[str],
        correct_answer: str,
        min_sim: float = None,
        max_sim: float = None
    ) -> List[Tuple[str, float]]:
        """
        Filter candidate concepts by semantic similarity
        Theo Algorithm 2 Step 3: filter concepts by semantic similarity
        
        Args:
            candidates: List of candidate concepts
            correct_answer: Correct answer text
            min_sim: Minimum similarity threshold
            max_sim: Maximum similarity threshold
            
        Returns:
            List of (candidate, similarity) tuples in valid range
        """
        if min_sim is None:
            min_sim = self.config.PLAUSIBILITY_MIN
        if max_sim is None:
            max_sim = self.config.PLAUSIBILITY_MAX
        
        filtered = []
        
        for candidate in candidates:
            similarity = self.compute_semantic_similarity(candidate, correct_answer)
            
            # Check if in sweet spot (0.3 < sim < 0.7)
            if min_sim < similarity < max_sim:
                filtered.append((candidate, similarity))
        
        # Sort by similarity (descending)
        filtered.sort(key=lambda x: x[1], reverse=True)
        
        return filtered
    
    def construct_generation_prompt(
        self,
        question: str,
        correct_answer: str,
        context: str,
        retrieved_context: str,
        knowledge_concepts: List[str],
        existing_distractors: List[str]
    ) -> str:
        """
        Construct prompt for LLM generation
        Theo prompt template trong paper
        
        Args:
            question: Question text
            correct_answer: Correct answer
            context: Original context
            retrieved_context: Retrieved context from RAP
            knowledge_concepts: Concepts from knowledge graph
            existing_distractors: Already generated distractors
            
        Returns:
            Formatted prompt string
        """
        # Format knowledge concepts
        concepts_str = ", ".join(knowledge_concepts[:10]) if knowledge_concepts else "N/A"
        
        # Format existing distractors
        distractors_str = ", ".join(f'"{d}"' for d in existing_distractors) if existing_distractors else "None"
        
        # Use template from config
        prompt = self.config.DISTRACTOR_GENERATION_TEMPLATE.format(
            context=context,
            retrieved_context=retrieved_context,
            knowledge_concepts=concepts_str,
            question=question,
            correct_answer=correct_answer,
            existing_distractors=distractors_str
        )
        
        return prompt
    
    def generate_with_openai(
        self,
        prompt: str,
        temperature: float = None,
        max_tokens: int = None
    ) -> str:
        """
        Generate distractor using OpenAI API
        
        Args:
            prompt: Generation prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            
        Returns:
            Generated distractor text
        """
        if temperature is None:
            temperature = self.config.LLM_TEMPERATURE
        if max_tokens is None:
            max_tokens = self.config.LLM_MAX_TOKENS
        
        try:
            response = openai.ChatCompletion.create(
                model=self.config.LLM_MODEL_NAME,
                messages=[
                    {"role": "system", "content": self.config.SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=self.config.LLM_TOP_P,
                frequency_penalty=self.config.LLM_FREQUENCY_PENALTY
            )
            
            distractor = response.choices[0].message.content.strip()
            return distractor
            
        except Exception as e:
            print(f"Error generating with OpenAI: {e}")
            return ""
    
    def generate_with_huggingface(
        self,
        prompt: str,
        temperature: float = None,
        max_tokens: int = None
    ) -> str:
        """
        Generate distractor using Hugging Face model
        (Placeholder - requires transformers library)
        
        Args:
            prompt: Generation prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            
        Returns:
            Generated distractor text
        """
        # This would require loading a HuggingFace model
        # For now, return a placeholder
        print("HuggingFace generation not implemented. Please use OpenAI provider.")
        return ""
    
    def generate_single_distractor(
        self,
        question: str,
        correct_answer: str,
        context: str,
        retrieved_context: str,
        knowledge_concepts: List[str],
        existing_distractors: List[str],
        max_retries: int = 3
    ) -> Optional[str]:
        """
        Generate a single distractor with retries
        Theo Algorithm 2 Step 4: Generate distractors
        
        Args:
            question: Question text
            correct_answer: Correct answer
            context: Original context
            retrieved_context: Retrieved context
            knowledge_concepts: Knowledge graph concepts
            existing_distractors: Already generated distractors
            max_retries: Maximum generation attempts
            
        Returns:
            Generated distractor or None if failed
        """
        for attempt in range(max_retries):
            # Construct prompt
            prompt = self.construct_generation_prompt(
                question=question,
                correct_answer=correct_answer,
                context=context,
                retrieved_context=retrieved_context,
                knowledge_concepts=knowledge_concepts,
                existing_distractors=existing_distractors
            )
            
            # Generate with LLM
            if self.llm_provider == "openai":
                distractor = self.generate_with_openai(prompt)
            else:
                distractor = self.generate_with_huggingface(prompt)
            
            if distractor:
                # Clean up distractor
                distractor = distractor.strip()
                
                # Remove quotes if present
                if distractor.startswith('"') and distractor.endswith('"'):
                    distractor = distractor[1:-1]
                if distractor.startswith("'") and distractor.endswith("'"):
                    distractor = distractor[1:-1]
                
                return distractor
        
        return None
    
    def generate_distractors(
        self,
        question: str,
        correct_answer: str,
        context: str = "",
        retrieved_context: str = "",
        knowledge_graph: nx.Graph = None,
        num_distractors: int = None
    ) -> List[str]:
        """
        Main generation function - Algorithm 2 implementation
        
        Input: Question Q, Correct Answer A, Context C, Knowledge Graph KG
        Output: Distractor Set D = {d1, d2, d3}
        
        Args:
            question: Question text
            correct_answer: Correct answer
            context: Original context
            retrieved_context: Retrieved context from RAP
            knowledge_graph: Knowledge graph
            num_distractors: Number of distractors to generate
            
        Returns:
            List of generated distractors
        """
        if num_distractors is None:
            num_distractors = self.config.NUM_DISTRACTORS
        
        # Step 1: Extract key concepts from Q and A
        combined_text = f"{question} {correct_answer}"
        
        # Step 2: Query knowledge graph for related concepts
        knowledge_concepts = []
        if knowledge_graph is not None:
            # Get all nodes from graph
            all_nodes = list(knowledge_graph.nodes())
            
            # Filter by similarity to correct answer
            filtered = self.filter_candidates_by_similarity(
                all_nodes,
                correct_answer,
                min_sim=self.config.PLAUSIBILITY_MIN,
                max_sim=self.config.PLAUSIBILITY_MAX
            )
            
            knowledge_concepts = [concept for concept, sim in filtered[:20]]
        
        # Step 4: Generate distractors
        distractors = []
        max_attempts = num_distractors * 3  # Allow multiple attempts
        attempts = 0
        
        while len(distractors) < num_distractors and attempts < max_attempts:
            attempts += 1
            
            # Generate single distractor
            distractor = self.generate_single_distractor(
                question=question,
                correct_answer=correct_answer,
                context=context,
                retrieved_context=retrieved_context,
                knowledge_concepts=knowledge_concepts,
                existing_distractors=distractors
            )
            
            if distractor:
                # Basic validation before adding
                if (distractor != correct_answer and 
                    distractor not in distractors and
                    len(distractor.split()) >= self.config.MIN_DISTRACTOR_WORDS):
                    
                    # Check similarity is in valid range
                    similarity = self.compute_semantic_similarity(
                        distractor, correct_answer
                    )
                    
                    if self.config.MIN_SIMILARITY < similarity < self.config.MAX_SIMILARITY:
                        distractors.append(distractor)
                        print(f"Generated distractor {len(distractors)}/{num_distractors}: {distractor} (sim: {similarity:.3f})")
        
        return distractors
    
    def compute_plausibility_score(
        self,
        distractor: str,
        correct_answer: str,
        context: str,
        existing_distractors: List[str]
    ) -> float:
        """
        Compute plausibility score for distractor
        Theo công thức: plausibility = α×sim + β×relevance + γ×diversity
        
        Args:
            distractor: Distractor text
            correct_answer: Correct answer
            context: Context text
            existing_distractors: Other distractors
            
        Returns:
            Plausibility score
        """
        # Semantic similarity to answer
        sim_to_answer = self.compute_semantic_similarity(distractor, correct_answer)
        
        # Relevance to context
        relevance = self.compute_semantic_similarity(distractor, context) if context else 0.5
        
        # Diversity from existing distractors
        if existing_distractors:
            similarities = [
                self.compute_semantic_similarity(distractor, other)
                for other in existing_distractors
            ]
            diversity = 1.0 - np.mean(similarities)
        else:
            diversity = 1.0
        
        # Weighted combination
        plausibility = (
            self.config.ALPHA * sim_to_answer +
            self.config.BETA * relevance +
            self.config.GAMMA * diversity
        )
        
        return plausibility


def test_generator_kag():
    """Test function for KAG Generator"""
    
    print("Testing KAG Generator...")
    print("=" * 60)
    
    # Check if API key is available
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("\nWARNING: OPENAI_API_KEY not found in environment.")
        print("Please set it to test generation:")
        print("  export OPENAI_API_KEY='your-api-key'")
        print("\nSkipping generation test...")
        return
    
    # Initialize generator
    generator = GeneratorKAG()
    
    # Test data
    question = "What is the main function of chloroplasts in plant cells?"
    correct_answer = "To conduct photosynthesis and convert light energy into chemical energy"
    context = "Plant cells contain various organelles that perform specific functions. Chloroplasts are one of the most important organelles."
    retrieved_context = "Photosynthesis is the process by which plants convert light energy into chemical energy. Chloroplasts contain chlorophyll, the green pigment that absorbs light."
    
    print(f"\nQuestion: {question}")
    print(f"Correct Answer: {correct_answer}")
    
    # Test similarity computation
    print("\n1. Testing semantic similarity...")
    test_texts = [
        "To produce oxygen through photosynthesis",
        "To store genetic information",
        "To break down glucose for energy"
    ]
    
    for text in test_texts:
        sim = generator.compute_semantic_similarity(text, correct_answer)
        print(f"  Similarity to '{text[:50]}...': {sim:.3f}")
    
    # Test distractor generation
    print("\n2. Generating distractors...")
    distractors = generator.generate_distractors(
        question=question,
        correct_answer=correct_answer,
        context=context,
        retrieved_context=retrieved_context,
        num_distractors=3
    )
    
    print(f"\nGenerated {len(distractors)} distractors:")
    for i, distractor in enumerate(distractors, 1):
        sim = generator.compute_semantic_similarity(distractor, correct_answer)
        plausibility = generator.compute_plausibility_score(
            distractor, correct_answer, context, distractors[:i-1]
        )
        print(f"\n[{i}] {distractor}")
        print(f"    Similarity: {sim:.3f}, Plausibility: {plausibility:.3f}")
    
    print("\n" + "=" * 60)
    print("KAG Generator test completed!")


if __name__ == "__main__":
    test_generator_kag()
