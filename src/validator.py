"""
Validator Module - Triển khai Phase 5 của tác giả
Validation và quality checking cho distractors
"""

import re
import numpy as np
from typing import List, Dict, Tuple
from sentence_transformers import SentenceTransformer

from src.config import Config


class DistractorValidator:
    """
    Validator for distractor quality
    Triển khai Algorithm 3 trong paper của tác giả
    """
    
    def __init__(self, embedding_model: SentenceTransformer = None):
        """
        Initialize validator
        
        Args:
            embedding_model: Sentence transformer for similarity computation
        """
        self.config = Config()
        
        if embedding_model is None:
            print(f"Loading embedding model: {self.config.EMBEDDING_MODEL}")
            self.embedding_model = SentenceTransformer(self.config.EMBEDDING_MODEL)
        else:
            self.embedding_model = embedding_model
        
        self.embedding_cache = {}
    
    def compute_similarity(self, text1: str, text2: str) -> float:
        """
        Compute semantic similarity between texts
        
        Args:
            text1: First text
            text2: Second text
            
        Returns:
            Similarity score
        """
        # Cache embeddings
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
    
    def check_uniqueness(
        self,
        distractor: str,
        correct_answer: str,
        existing_distractors: List[str]
    ) -> Tuple[bool, str]:
        """
        Check if distractor is unique
        Theo Algorithm 3 Step 1: Check uniqueness
        
        Args:
            distractor: Distractor to check
            correct_answer: Correct answer
            existing_distractors: Already validated distractors
            
        Returns:
            (is_valid, reason) tuple
        """
        # Check if same as correct answer
        if distractor.lower().strip() == correct_answer.lower().strip():
            return False, "Distractor is identical to correct answer"
        
        # Check if already in existing distractors
        for existing in existing_distractors:
            if distractor.lower().strip() == existing.lower().strip():
                return False, "Distractor is duplicate of existing distractor"
        
        return True, "Unique"
    
    def check_semantic_plausibility(
        self,
        distractor: str,
        correct_answer: str,
        min_similarity: float = None,
        max_similarity: float = None
    ) -> Tuple[bool, str]:
        """
        Check semantic plausibility
        Theo Algorithm 3 Step 2: Check semantic plausibility
        
        Args:
            distractor: Distractor to check
            correct_answer: Correct answer
            min_similarity: Minimum similarity threshold
            max_similarity: Maximum similarity threshold
            
        Returns:
            (is_valid, reason) tuple
        """
        if min_similarity is None:
            min_similarity = self.config.MIN_SIMILARITY
        if max_similarity is None:
            max_similarity = self.config.MAX_SIMILARITY
        
        similarity = self.compute_similarity(distractor, correct_answer)
        
        if similarity < min_similarity:
            return False, f"Too dissimilar (sim={similarity:.3f} < {min_similarity})"
        
        if similarity > max_similarity:
            return False, f"Too similar (sim={similarity:.3f} > {max_similarity})"
        
        return True, f"Plausible (sim={similarity:.3f})"
    
    def check_grammatical_correctness(self, distractor: str) -> Tuple[bool, str]:
        """
        Check grammatical correctness (basic checks)
        Theo Algorithm 3 Step 3: Check grammatical correctness
        
        Args:
            distractor: Distractor to check
            
        Returns:
            (is_valid, reason) tuple
        """
        # Check if empty or too short
        if not distractor or len(distractor.strip()) < 2:
            return False, "Distractor is empty or too short"
        
        # Check word count
        words = distractor.split()
        if len(words) < self.config.MIN_DISTRACTOR_WORDS:
            return False, f"Too few words ({len(words)} < {self.config.MIN_DISTRACTOR_WORDS})"
        
        if len(words) > self.config.MAX_DISTRACTOR_WORDS:
            return False, f"Too many words ({len(words)} > {self.config.MAX_DISTRACTOR_WORDS})"
        
        # Check for basic punctuation issues
        if distractor.count('(') != distractor.count(')'):
            return False, "Unbalanced parentheses"
        
        if distractor.count('[') != distractor.count(']'):
            return False, "Unbalanced brackets"
        
        if distractor.count('{') != distractor.count('}'):
            return False, "Unbalanced braces"
        
        # Check for incomplete sentences (basic)
        if distractor.endswith(('and', 'or', 'but', 'because', 'if', 'when')):
            return False, "Incomplete sentence"
        
        # Check for repeated words (more than 3 times)
        word_counts = {}
        for word in words:
            word_lower = word.lower().strip('.,!?;:')
            if len(word_lower) > 3:  # Only check words longer than 3 chars
                word_counts[word_lower] = word_counts.get(word_lower, 0) + 1
        
        for word, count in word_counts.items():
            if count > 3:
                return False, f"Word '{word}' repeated too many times"
        
        return True, "Grammatically acceptable"
    
    def check_length_compatibility(
        self,
        distractor: str,
        correct_answer: str,
        max_ratio: float = None
    ) -> Tuple[bool, str]:
        """
        Check length compatibility
        Theo Algorithm 3 Step 4: Check length compatibility
        
        Args:
            distractor: Distractor to check
            correct_answer: Correct answer
            max_ratio: Maximum length difference ratio
            
        Returns:
            (is_valid, reason) tuple
        """
        if max_ratio is None:
            max_ratio = self.config.MAX_LENGTH_DIFF_RATIO
        
        len_distractor = len(distractor)
        len_answer = len(correct_answer)
        
        if len_answer == 0:
            return True, "Cannot compare with empty answer"
        
        # Calculate length ratio
        ratio = abs(len_distractor - len_answer) / len_answer
        
        if ratio > max_ratio:
            return False, f"Length too different (ratio={ratio:.2f} > {max_ratio})"
        
        return True, f"Length compatible (ratio={ratio:.2f})"
    
    def validate_distractor(
        self,
        distractor: str,
        correct_answer: str,
        existing_distractors: List[str] = None
    ) -> Tuple[bool, Dict[str, Tuple[bool, str]]]:
        """
        Complete validation of distractor
        Triển khai đầy đủ Algorithm 3
        
        Input: Distractor d, Correct Answer a, Existing Distractors D_existing
        Output: Boolean (valid/invalid)
        
        Args:
            distractor: Distractor to validate
            correct_answer: Correct answer
            existing_distractors: Already validated distractors
            
        Returns:
            (is_valid, validation_results) tuple
        """
        if existing_distractors is None:
            existing_distractors = []
        
        validation_results = {}
        
        # Step 1: Check uniqueness
        is_unique, reason = self.check_uniqueness(
            distractor, correct_answer, existing_distractors
        )
        validation_results['uniqueness'] = (is_unique, reason)
        
        if not is_unique:
            return False, validation_results
        
        # Step 2: Check semantic plausibility
        is_plausible, reason = self.check_semantic_plausibility(
            distractor, correct_answer
        )
        validation_results['plausibility'] = (is_plausible, reason)
        
        if not is_plausible:
            return False, validation_results
        
        # Step 3: Check grammatical correctness
        is_grammatical, reason = self.check_grammatical_correctness(distractor)
        validation_results['grammar'] = (is_grammatical, reason)
        
        if not is_grammatical:
            return False, validation_results
        
        # Step 4: Check length compatibility
        is_compatible, reason = self.check_length_compatibility(
            distractor, correct_answer
        )
        validation_results['length'] = (is_compatible, reason)
        
        if not is_compatible:
            return False, validation_results
        
        # All checks passed
        return True, validation_results
    
    def validate_distractor_set(
        self,
        distractors: List[str],
        correct_answer: str
    ) -> Tuple[List[str], List[Dict]]:
        """
        Validate a set of distractors
        
        Args:
            distractors: List of distractors to validate
            correct_answer: Correct answer
            
        Returns:
            (valid_distractors, validation_reports) tuple
        """
        valid_distractors = []
        validation_reports = []
        
        for i, distractor in enumerate(distractors):
            is_valid, results = self.validate_distractor(
                distractor, correct_answer, valid_distractors
            )
            
            report = {
                'distractor': distractor,
                'is_valid': is_valid,
                'checks': results
            }
            validation_reports.append(report)
            
            if is_valid:
                valid_distractors.append(distractor)
        
        return valid_distractors, validation_reports


def test_validator():
    """Test function for Validator"""
    
    print("Testing Distractor Validator...")
    print("=" * 60)
    
    validator = DistractorValidator()
    
    # Test data
    correct_answer = "Photosynthesis converts light energy into chemical energy"
    
    test_distractors = [
        "Photosynthesis produces oxygen as a byproduct",  # Good
        "Cellular respiration breaks down glucose",  # Good
        "Photosynthesis converts light energy into chemical energy",  # Duplicate of answer
        "DNA",  # Too short
        "The mitochondria is the powerhouse of the cell and produces ATP",  # Good
        "Photosynthesis produces oxygen as a byproduct",  # Duplicate
    ]
    
    print(f"\nCorrect Answer: {correct_answer}")
    print(f"\nValidating {len(test_distractors)} distractors...")
    
    valid_distractors, reports = validator.validate_distractor_set(
        test_distractors, correct_answer
    )
    
    print(f"\n{'='*60}")
    print("VALIDATION RESULTS")
    print(f"{'='*60}\n")
    
    for i, report in enumerate(reports, 1):
        print(f"[{i}] {report['distractor']}")
        print(f"    Status: {'✓ VALID' if report['is_valid'] else '✗ INVALID'}")
        
        for check_name, (passed, reason) in report['checks'].items():
            status = "✓" if passed else "✗"
            print(f"    {status} {check_name}: {reason}")
        print()
    
    print(f"{'='*60}")
    print(f"Valid distractors: {len(valid_distractors)}/{len(test_distractors)}")
    print(f"{'='*60}\n")
    
    print("Valid distractors:")
    for i, distractor in enumerate(valid_distractors, 1):
        print(f"  {i}. {distractor}")
    
    print("\n" + "=" * 60)
    print("Validator test completed!")


if __name__ == "__main__":
    test_validator()
