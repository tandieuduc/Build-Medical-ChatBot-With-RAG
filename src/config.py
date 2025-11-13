"""
Configuration file for RAP-KAG Distractor Generation System
Chứa các hyperparameters và cấu hình theo phương pháp của tác giả
"""

import os
from typing import Dict, Any

class Config:
    """Cấu hình chính cho hệ thống RAP-KAG"""
    
    # ==================== EMBEDDING MODEL ====================
    # Sử dụng Sentence Transformer như tác giả đề xuất
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # 384 dimensions, fast and efficient
    # Alternative: "all-mpnet-base-v2" (768 dimensions, more accurate)
    EMBEDDING_DIM = 384
    
    # ==================== RETRIEVAL (RAP) PARAMETERS ====================
    # Số lượng documents retrieve theo phương pháp RAP
    TOP_K_RETRIEVAL = 5  # Tác giả đề xuất k=3-5
    
    # BM25 parameters (theo công thức trong paper)
    BM25_K1 = 1.5  # Term frequency saturation parameter
    BM25_B = 0.75  # Length normalization parameter
    
    # Similarity threshold cho retrieval
    MIN_RETRIEVAL_SIMILARITY = 0.3
    
    # ==================== GENERATION (KAG) PARAMETERS ====================
    # LLM Generation settings
    LLM_TEMPERATURE = 0.8  # 0.7-0.9 cho creativity theo tác giả
    LLM_MAX_TOKENS = 100  # 50-100 tokens cho mỗi distractor
    LLM_TOP_P = 0.9
    LLM_FREQUENCY_PENALTY = 0.3  # Tránh repetition
    
    # Số lượng distractors cần generate
    NUM_DISTRACTORS = 3  # Thường là 3-4 distractors
    
    # ==================== SEMANTIC SIMILARITY CONSTRAINTS ====================
    # Plausibility range theo phương pháp của tác giả
    MIN_SIMILARITY = 0.3  # Distractor phải đủ liên quan
    MAX_SIMILARITY = 0.7  # Nhưng không quá giống correct answer
    
    # Sweet spot for plausibility (theo algorithm 2 trong paper)
    PLAUSIBILITY_MIN = 0.3
    PLAUSIBILITY_MAX = 0.7
    
    # ==================== KNOWLEDGE GRAPH PARAMETERS ====================
    # Maximum distance trong knowledge graph
    KG_MAX_DISTANCE = 2  # Tìm concepts trong bán kính 2 hops
    
    # Minimum edge weight trong knowledge graph
    KG_MIN_EDGE_WEIGHT = 0.5
    
    # ==================== VALIDATION PARAMETERS ====================
    # Length compatibility threshold
    MAX_LENGTH_DIFF_RATIO = 0.5  # Distractor không quá khác biệt về độ dài
    
    # Minimum word count cho distractor
    MIN_DISTRACTOR_WORDS = 2
    MAX_DISTRACTOR_WORDS = 50
    
    # ==================== PLAUSIBILITY SCORE WEIGHTS ====================
    # Theo công thức: plausibility = α×sim + β×relevance + γ×diversity
    ALPHA = 0.4  # Weight cho semantic similarity
    BETA = 0.4   # Weight cho relevance to context
    GAMMA = 0.2  # Weight cho diversity
    
    # ==================== EVALUATION METRICS ====================
    # Ideal difficulty range (P-value)
    IDEAL_DIFFICULTY_MIN = 0.3
    IDEAL_DIFFICULTY_MAX = 0.7
    
    # Good discrimination index range
    GOOD_DI_MIN = 0.2
    GOOD_DI_MAX = 0.4
    
    # ==================== API KEYS ====================
    # OpenAI API key (nếu sử dụng GPT models)
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    
    # Model choice: "openai" hoặc "huggingface"
    LLM_PROVIDER = "openai"  # or "huggingface"
    LLM_MODEL_NAME = "gpt-3.5-turbo"  # or "gpt-4" for better quality
    
    # Hugging Face model alternative
    HF_MODEL_NAME = "google/flan-t5-large"
    
    # ==================== SYSTEM SETTINGS ====================
    # Batch processing
    BATCH_SIZE = 10
    
    # Cache embeddings
    USE_EMBEDDING_CACHE = True
    CACHE_DIR = "./cache"
    
    # Logging
    LOG_LEVEL = "INFO"
    
    # Random seed for reproducibility
    RANDOM_SEED = 42
    
    # ==================== PROMPT TEMPLATES ====================
    SYSTEM_PROMPT = """You are an expert educational content creator specializing in multiple choice question (MCQ) generation. Your task is to generate plausible but incorrect distractors for MCQs."""
    
    DISTRACTOR_GENERATION_TEMPLATE = """Context: {context}

Retrieved Knowledge: {retrieved_context}

Related Concepts: {knowledge_concepts}

Question: {question}
Correct Answer: {correct_answer}

Task: Generate ONE plausible but incorrect distractor for this multiple choice question.

Requirements:
1. Must be related to the topic and context
2. Should be grammatically similar to the correct answer
3. Must be clearly incorrect but not obviously wrong
4. Should test understanding, not just recall
5. Must be different from: {existing_distractors}

Generate only the distractor text, nothing else:"""

    @classmethod
    def get_config_dict(cls) -> Dict[str, Any]:
        """Trả về tất cả config dưới dạng dictionary"""
        return {
            key: value for key, value in cls.__dict__.items()
            if not key.startswith('_') and not callable(value)
        }
    
    @classmethod
    def update_config(cls, **kwargs):
        """Cập nhật config từ keyword arguments"""
        for key, value in kwargs.items():
            if hasattr(cls, key):
                setattr(cls, key, value)
    
    @classmethod
    def validate_config(cls) -> bool:
        """Kiểm tra tính hợp lệ của config"""
        # Check similarity constraints
        assert cls.MIN_SIMILARITY < cls.MAX_SIMILARITY, "MIN_SIMILARITY must be < MAX_SIMILARITY"
        assert 0 <= cls.MIN_SIMILARITY <= 1, "MIN_SIMILARITY must be in [0, 1]"
        assert 0 <= cls.MAX_SIMILARITY <= 1, "MAX_SIMILARITY must be in [0, 1]"
        
        # Check weights sum
        weight_sum = cls.ALPHA + cls.BETA + cls.GAMMA
        assert abs(weight_sum - 1.0) < 0.01, f"Weights must sum to 1.0, got {weight_sum}"
        
        # Check LLM provider
        assert cls.LLM_PROVIDER in ["openai", "huggingface"], "Invalid LLM provider"
        
        if cls.LLM_PROVIDER == "openai" and not cls.OPENAI_API_KEY:
            print("WARNING: OPENAI_API_KEY not set. Please set it in environment variables.")
        
        return True


# Validate config on import
Config.validate_config()

# Export config instance
config = Config()
