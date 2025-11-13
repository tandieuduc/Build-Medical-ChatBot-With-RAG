"""
Evaluator Module - Triển khai Phase 6 của tác giả
Evaluation metrics cho distractor quality
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from sentence_transformers import SentenceTransformer
from collections import Counter

from src.config import Config


class DistractorEvaluator:
    """
    Evaluator for distractor quality metrics
    Triển khai các evaluation methods trong paper
    """
    
    def __init__(self, embedding_model: SentenceTransformer = None):
        """
        Initialize evaluator
        
        Args:
            embedding_model: Sentence transformer for embeddings
        """
        self.config = Config()
        
        if embedding_model is None:
            print(f"Loading embedding model: {self.config.EMBEDDING_MODEL}")
            self.embedding_model = SentenceTransformer(self.config.EMBEDDING_MODEL)
        else:
            self.embedding_model = embedding_model
        
        self.embedding_cache = {}
    
    def compute_similarity(self, text1: str, text2: str) -> float:
        """Compute semantic similarity"""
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
        
        similarity = np.dot(emb1, emb2) / (
            np.linalg.norm(emb1) * np.linalg.norm(emb2)
        )
        
        return float(similarity)
    
    def semantic_similarity_distribution(
        self,
        distractors: List[str],
        correct_answer: str
    ) -> Dict[str, float]:
        """
        Compute semantic similarity distribution
        Theo Evaluation Method 1a: Semantic Similarity Distribution
        
        Args:
            distractors: List of distractors
            correct_answer: Correct answer
            
        Returns:
            Dictionary with similarity statistics
        """
        if not distractors:
            return {
                'mean': 0.0,
                'std': 0.0,
                'min': 0.0,
                'max': 0.0,
                'in_ideal_range': 0.0
            }
        
        similarities = [
            self.compute_similarity(d, correct_answer)
            for d in distractors
        ]
        
        # Count how many are in ideal range (0.3-0.7)
        in_range = sum(
            1 for sim in similarities
            if self.config.PLAUSIBILITY_MIN <= sim <= self.config.PLAUSIBILITY_MAX
        )
        
        return {
            'mean': float(np.mean(similarities)),
            'std': float(np.std(similarities)),
            'min': float(np.min(similarities)),
            'max': float(np.max(similarities)),
            'in_ideal_range': in_range / len(distractors),
            'similarities': similarities
        }
    
    def diversity_score(self, distractors: List[str]) -> float:
        """
        Compute diversity score among distractors
        Theo Evaluation Method 1b: Diversity Score
        Formula: diversity = (1/n²) × Σ Σ (1 - similarity(di, dj)) for i≠j
        
        Args:
            distractors: List of distractors
            
        Returns:
            Diversity score (higher is better)
        """
        if len(distractors) < 2:
            return 1.0
        
        n = len(distractors)
        total_diversity = 0.0
        
        for i in range(n):
            for j in range(i + 1, n):
                similarity = self.compute_similarity(distractors[i], distractors[j])
                total_diversity += (1 - similarity)
        
        # Normalize by number of pairs
        num_pairs = n * (n - 1) / 2
        diversity = total_diversity / num_pairs if num_pairs > 0 else 0.0
        
        return float(diversity)
    
    def plausibility_score(
        self,
        distractor: str,
        correct_answer: str,
        context: str = ""
    ) -> float:
        """
        Compute plausibility score for a distractor
        Theo công thức: plausibility = α×sim + β×relevance + γ×diversity
        
        Args:
            distractor: Distractor text
            correct_answer: Correct answer
            context: Context text
            
        Returns:
            Plausibility score
        """
        # Semantic similarity to answer
        sim_to_answer = self.compute_similarity(distractor, correct_answer)
        
        # Relevance to context
        if context:
            relevance = self.compute_similarity(distractor, context)
        else:
            relevance = 0.5  # Neutral if no context
        
        # For single distractor, diversity is 1.0
        diversity = 1.0
        
        # Weighted combination
        plausibility = (
            self.config.ALPHA * sim_to_answer +
            self.config.BETA * relevance +
            self.config.GAMMA * diversity
        )
        
        return float(plausibility)
    
    def compute_bleu_score(
        self,
        candidate: str,
        reference: str,
        n: int = 4
    ) -> float:
        """
        Compute BLEU score (simplified version)
        
        Args:
            candidate: Candidate text
            reference: Reference text
            n: Maximum n-gram size
            
        Returns:
            BLEU score
        """
        candidate_tokens = candidate.lower().split()
        reference_tokens = reference.lower().split()
        
        if not candidate_tokens or not reference_tokens:
            return 0.0
        
        # Compute n-gram precisions
        precisions = []
        
        for i in range(1, n + 1):
            # Generate n-grams
            candidate_ngrams = [
                tuple(candidate_tokens[j:j+i])
                for j in range(len(candidate_tokens) - i + 1)
            ]
            reference_ngrams = [
                tuple(reference_tokens[j:j+i])
                for j in range(len(reference_tokens) - i + 1)
            ]
            
            if not candidate_ngrams:
                precisions.append(0.0)
                continue
            
            # Count matches
            candidate_counts = Counter(candidate_ngrams)
            reference_counts = Counter(reference_ngrams)
            
            matches = sum(
                min(candidate_counts[ngram], reference_counts[ngram])
                for ngram in candidate_counts
            )
            
            precision = matches / len(candidate_ngrams)
            precisions.append(precision)
        
        # Geometric mean of precisions
        if all(p > 0 for p in precisions):
            bleu = np.exp(np.mean([np.log(p) for p in precisions]))
        else:
            bleu = 0.0
        
        # Brevity penalty
        bp = 1.0
        if len(candidate_tokens) < len(reference_tokens):
            bp = np.exp(1 - len(reference_tokens) / len(candidate_tokens))
        
        return float(bp * bleu)
    
    def difficulty_estimation(
        self,
        distractor: str,
        correct_answer: str
    ) -> float:
        """
        Estimate difficulty of distractor
        Theo công thức: difficulty ≈ similarity(d, correct_answer)
        
        Args:
            distractor: Distractor text
            correct_answer: Correct answer
            
        Returns:
            Difficulty score (higher = more difficult)
        """
        similarity = self.compute_similarity(distractor, correct_answer)
        
        # Higher similarity = more difficult (harder to distinguish)
        difficulty = similarity
        
        return float(difficulty)
    
    def evaluate_distractor_set(
        self,
        distractors: List[str],
        correct_answer: str,
        context: str = "",
        reference_distractors: List[str] = None
    ) -> Dict[str, any]:
        """
        Comprehensive evaluation of distractor set
        
        Args:
            distractors: Generated distractors
            correct_answer: Correct answer
            context: Context text
            reference_distractors: Human-written reference distractors (optional)
            
        Returns:
            Dictionary with all evaluation metrics
        """
        results = {}
        
        # 1. Semantic Similarity Distribution
        sim_dist = self.semantic_similarity_distribution(distractors, correct_answer)
        results['similarity_distribution'] = sim_dist
        
        # 2. Diversity Score
        diversity = self.diversity_score(distractors)
        results['diversity_score'] = diversity
        
        # 3. Individual Plausibility Scores
        plausibility_scores = [
            self.plausibility_score(d, correct_answer, context)
            for d in distractors
        ]
        results['plausibility_scores'] = plausibility_scores
        results['avg_plausibility'] = float(np.mean(plausibility_scores)) if plausibility_scores else 0.0
        
        # 4. Difficulty Estimation
        difficulties = [
            self.difficulty_estimation(d, correct_answer)
            for d in distractors
        ]
        results['difficulties'] = difficulties
        results['avg_difficulty'] = float(np.mean(difficulties)) if difficulties else 0.0
        
        # 5. BLEU scores (if reference distractors provided)
        if reference_distractors:
            bleu_scores = []
            for distractor in distractors:
                # Compare with all references, take max
                scores = [
                    self.compute_bleu_score(distractor, ref)
                    for ref in reference_distractors
                ]
                bleu_scores.append(max(scores) if scores else 0.0)
            
            results['bleu_scores'] = bleu_scores
            results['avg_bleu'] = float(np.mean(bleu_scores)) if bleu_scores else 0.0
        
        # 6. Quality Assessment
        results['quality_assessment'] = self._assess_quality(results)
        
        return results
    
    def _assess_quality(self, metrics: Dict) -> Dict[str, str]:
        """
        Assess overall quality based on metrics
        
        Args:
            metrics: Evaluation metrics
            
        Returns:
            Quality assessment dictionary
        """
        assessment = {}
        
        # Assess similarity distribution
        sim_mean = metrics['similarity_distribution']['mean']
        in_range = metrics['similarity_distribution']['in_ideal_range']
        
        if in_range >= 0.8:
            assessment['similarity'] = "Excellent - Most distractors in ideal range"
        elif in_range >= 0.5:
            assessment['similarity'] = "Good - Many distractors in ideal range"
        else:
            assessment['similarity'] = "Poor - Few distractors in ideal range"
        
        # Assess diversity
        diversity = metrics['diversity_score']
        
        if diversity >= 0.7:
            assessment['diversity'] = "Excellent - High diversity"
        elif diversity >= 0.5:
            assessment['diversity'] = "Good - Moderate diversity"
        else:
            assessment['diversity'] = "Poor - Low diversity"
        
        # Assess plausibility
        avg_plausibility = metrics['avg_plausibility']
        
        if avg_plausibility >= 0.6:
            assessment['plausibility'] = "Excellent - Highly plausible"
        elif avg_plausibility >= 0.4:
            assessment['plausibility'] = "Good - Moderately plausible"
        else:
            assessment['plausibility'] = "Poor - Low plausibility"
        
        # Overall assessment
        scores = [
            in_range,
            diversity,
            avg_plausibility
        ]
        overall_score = np.mean(scores)
        
        if overall_score >= 0.7:
            assessment['overall'] = "Excellent"
        elif overall_score >= 0.5:
            assessment['overall'] = "Good"
        elif overall_score >= 0.3:
            assessment['overall'] = "Fair"
        else:
            assessment['overall'] = "Poor"
        
        return assessment
    
    def print_evaluation_report(
        self,
        distractors: List[str],
        correct_answer: str,
        context: str = "",
        reference_distractors: List[str] = None
    ):
        """
        Print comprehensive evaluation report
        
        Args:
            distractors: Generated distractors
            correct_answer: Correct answer
            context: Context text
            reference_distractors: Reference distractors (optional)
        """
        print("\n" + "=" * 70)
        print("DISTRACTOR EVALUATION REPORT")
        print("=" * 70)
        
        print(f"\nCorrect Answer: {correct_answer}")
        print(f"\nNumber of Distractors: {len(distractors)}")
        
        # Evaluate
        results = self.evaluate_distractor_set(
            distractors, correct_answer, context, reference_distractors
        )
        
        # Print individual distractors
        print("\n" + "-" * 70)
        print("INDIVIDUAL DISTRACTOR ANALYSIS")
        print("-" * 70)
        
        for i, distractor in enumerate(distractors):
            sim = results['similarity_distribution']['similarities'][i]
            plaus = results['plausibility_scores'][i]
            diff = results['difficulties'][i]
            
            print(f"\n[{i+1}] {distractor}")
            print(f"    Similarity: {sim:.3f} | Plausibility: {plaus:.3f} | Difficulty: {diff:.3f}")
        
        # Print aggregate metrics
        print("\n" + "-" * 70)
        print("AGGREGATE METRICS")
        print("-" * 70)
        
        sim_dist = results['similarity_distribution']
        print(f"\nSemantic Similarity Distribution:")
        print(f"  Mean: {sim_dist['mean']:.3f}")
        print(f"  Std:  {sim_dist['std']:.3f}")
        print(f"  Range: [{sim_dist['min']:.3f}, {sim_dist['max']:.3f}]")
        print(f"  In Ideal Range (0.3-0.7): {sim_dist['in_ideal_range']*100:.1f}%")
        
        print(f"\nDiversity Score: {results['diversity_score']:.3f}")
        print(f"Average Plausibility: {results['avg_plausibility']:.3f}")
        print(f"Average Difficulty: {results['avg_difficulty']:.3f}")
        
        if 'avg_bleu' in results:
            print(f"Average BLEU Score: {results['avg_bleu']:.3f}")
        
        # Print quality assessment
        print("\n" + "-" * 70)
        print("QUALITY ASSESSMENT")
        print("-" * 70)
        
        assessment = results['quality_assessment']
        for metric, rating in assessment.items():
            print(f"\n{metric.upper()}: {rating}")
        
        print("\n" + "=" * 70)


def test_evaluator():
    """Test function for Evaluator"""
    
    print("Testing Distractor Evaluator...")
    print("=" * 60)
    
    evaluator = DistractorEvaluator()
    
    # Test data
    correct_answer = "Photosynthesis converts light energy into chemical energy"
    context = "Plants use chloroplasts to perform photosynthesis, which is essential for their survival."
    
    distractors = [
        "Photosynthesis produces oxygen as a byproduct of the light reactions",
        "Cellular respiration breaks down glucose to release energy in mitochondria",
        "Chlorophyll absorbs light energy in the chloroplasts of plant cells"
    ]
    
    reference_distractors = [
        "Photosynthesis creates oxygen during the light-dependent reactions",
        "Respiration converts glucose into ATP energy",
        "Chlorophyll captures sunlight in plant chloroplasts"
    ]
    
    # Print evaluation report
    evaluator.print_evaluation_report(
        distractors=distractors,
        correct_answer=correct_answer,
        context=context,
        reference_distractors=reference_distractors
    )
    
    print("\nEvaluator test completed!")


if __name__ == "__main__":
    test_evaluator()
