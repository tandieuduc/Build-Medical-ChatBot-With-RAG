"""
RAP (Retrieval-Augmented Prompting) Module
Triển khai Phase 3 của tác giả: Retrieval với RAP algorithm
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from sentence_transformers import SentenceTransformer
import faiss
from collections import Counter
import math

from src.config import Config


class BM25:
    """
    BM25 ranking algorithm
    Theo công thức trong paper của tác giả
    """
    
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        """
        Initialize BM25
        
        Args:
            k1: Term frequency saturation parameter
            b: Length normalization parameter
        """
        self.k1 = k1
        self.b = b
        self.corpus = []
        self.doc_freqs = []
        self.idf = {}
        self.doc_len = []
        self.avgdl = 0
        self.N = 0
    
    def fit(self, corpus: List[str]):
        """
        Fit BM25 on corpus
        
        Args:
            corpus: List of documents
        """
        self.corpus = corpus
        self.N = len(corpus)
        
        # Tokenize and compute document frequencies
        tokenized_corpus = [doc.lower().split() for doc in corpus]
        self.doc_len = [len(doc) for doc in tokenized_corpus]
        self.avgdl = sum(self.doc_len) / self.N if self.N > 0 else 0
        
        # Compute IDF
        df = {}
        for doc in tokenized_corpus:
            for word in set(doc):
                df[word] = df.get(word, 0) + 1
        
        # IDF formula: log((N - df + 0.5) / (df + 0.5) + 1)
        self.idf = {
            word: math.log((self.N - freq + 0.5) / (freq + 0.5) + 1)
            for word, freq in df.items()
        }
        
        self.doc_freqs = []
        for doc in tokenized_corpus:
            freq_dict = Counter(doc)
            self.doc_freqs.append(freq_dict)
    
    def get_scores(self, query: str) -> np.ndarray:
        """
        Compute BM25 scores for query
        
        Args:
            query: Query string
            
        Returns:
            Array of scores for each document
        """
        query_tokens = query.lower().split()
        scores = np.zeros(self.N)
        
        for i in range(self.N):
            score = 0
            doc_len = self.doc_len[i]
            freq_dict = self.doc_freqs[i]
            
            for token in query_tokens:
                if token not in freq_dict:
                    continue
                
                # Term frequency in document
                freq = freq_dict[token]
                
                # IDF score
                idf_score = self.idf.get(token, 0)
                
                # BM25 formula
                numerator = freq * (self.k1 + 1)
                denominator = freq + self.k1 * (1 - self.b + self.b * doc_len / self.avgdl)
                
                score += idf_score * (numerator / denominator)
            
            scores[i] = score
        
        return scores


class RetrievalRAP:
    """
    RAP (Retrieval-Augmented Prompting) implementation
    Triển khai Algorithm 1 trong paper của tác giả
    """
    
    def __init__(
        self,
        embedding_model: SentenceTransformer = None,
        knowledge_base: List[str] = None
    ):
        """
        Initialize RAP retrieval system
        
        Args:
            embedding_model: Sentence transformer model
            knowledge_base: List of documents for retrieval
        """
        self.config = Config()
        
        # Load embedding model
        if embedding_model is None:
            print(f"Loading embedding model: {self.config.EMBEDDING_MODEL}")
            self.embedding_model = SentenceTransformer(self.config.EMBEDDING_MODEL)
        else:
            self.embedding_model = embedding_model
        
        # Initialize knowledge base
        self.knowledge_base = knowledge_base or []
        self.doc_embeddings = None
        self.faiss_index = None
        self.bm25 = None
        
        if self.knowledge_base:
            self._build_index()
    
    def _build_index(self):
        """Build FAISS index and BM25 for knowledge base"""
        if not self.knowledge_base:
            return
        
        print(f"Building index for {len(self.knowledge_base)} documents...")
        
        # Compute embeddings for all documents
        self.doc_embeddings = self.embedding_model.encode(
            self.knowledge_base,
            convert_to_numpy=True,
            show_progress_bar=True
        )
        
        # Build FAISS index for fast similarity search
        dimension = self.doc_embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dimension)  # Inner product (cosine similarity)
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(self.doc_embeddings)
        self.faiss_index.add(self.doc_embeddings)
        
        # Build BM25 index
        self.bm25 = BM25(k1=self.config.BM25_K1, b=self.config.BM25_B)
        self.bm25.fit(self.knowledge_base)
        
        print("Index built successfully!")
    
    def add_documents(self, documents: List[str]):
        """
        Add documents to knowledge base
        
        Args:
            documents: List of documents to add
        """
        self.knowledge_base.extend(documents)
        self._build_index()
    
    def encode_query(self, question: str, answer: str) -> np.ndarray:
        """
        Encode query from question and answer
        Theo Algorithm 1: Encode Q and A using embedding model
        
        Args:
            question: Question text
            answer: Correct answer text
            
        Returns:
            Query embedding vector
        """
        # Combine question and answer for query
        query_text = f"{question} {answer}"
        
        # Encode using embedding model
        query_embedding = self.embedding_model.encode(
            query_text,
            convert_to_numpy=True
        )
        
        return query_embedding
    
    def compute_similarity(
        self,
        query_embedding: np.ndarray,
        doc_embedding: np.ndarray
    ) -> float:
        """
        Compute cosine similarity between query and document
        Theo công thức trong paper: cosine_similarity(E(a), E(b))
        
        Args:
            query_embedding: Query embedding
            doc_embedding: Document embedding
            
        Returns:
            Cosine similarity score
        """
        # Normalize vectors
        query_norm = query_embedding / np.linalg.norm(query_embedding)
        doc_norm = doc_embedding / np.linalg.norm(doc_embedding)
        
        # Cosine similarity
        similarity = np.dot(query_norm, doc_norm)
        
        return float(similarity)
    
    def retrieve_semantic(
        self,
        query_embedding: np.ndarray,
        top_k: int = None
    ) -> List[Tuple[int, float]]:
        """
        Retrieve documents using semantic similarity (FAISS)
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of documents to retrieve
            
        Returns:
            List of (doc_index, similarity_score) tuples
        """
        if top_k is None:
            top_k = self.config.TOP_K_RETRIEVAL
        
        if self.faiss_index is None:
            return []
        
        # Normalize query for cosine similarity
        query_norm = query_embedding.reshape(1, -1)
        faiss.normalize_L2(query_norm)
        
        # Search in FAISS index
        similarities, indices = self.faiss_index.search(query_norm, top_k)
        
        results = [
            (int(idx), float(sim))
            for idx, sim in zip(indices[0], similarities[0])
        ]
        
        return results
    
    def retrieve_bm25(
        self,
        query: str,
        top_k: int = None
    ) -> List[Tuple[int, float]]:
        """
        Retrieve documents using BM25
        
        Args:
            query: Query string
            top_k: Number of documents to retrieve
            
        Returns:
            List of (doc_index, bm25_score) tuples
        """
        if top_k is None:
            top_k = self.config.TOP_K_RETRIEVAL
        
        if self.bm25 is None:
            return []
        
        # Get BM25 scores
        scores = self.bm25.get_scores(query)
        
        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = [
            (int(idx), float(scores[idx]))
            for idx in top_indices
        ]
        
        return results
    
    def retrieve_hybrid(
        self,
        question: str,
        answer: str,
        top_k: int = None,
        semantic_weight: float = 0.5,
        bm25_weight: float = 0.5
    ) -> List[Tuple[int, float]]:
        """
        Hybrid retrieval combining semantic and BM25
        Theo Algorithm 1: rank_score = BM25 × semantic_sim
        
        Args:
            question: Question text
            answer: Answer text
            top_k: Number of documents to retrieve
            semantic_weight: Weight for semantic similarity
            bm25_weight: Weight for BM25 score
            
        Returns:
            List of (doc_index, combined_score) tuples
        """
        if top_k is None:
            top_k = self.config.TOP_K_RETRIEVAL
        
        # Encode query
        query_embedding = self.encode_query(question, answer)
        query_text = f"{question} {answer}"
        
        # Get semantic results
        semantic_results = self.retrieve_semantic(query_embedding, top_k=top_k*2)
        semantic_scores = {idx: score for idx, score in semantic_results}
        
        # Get BM25 results
        bm25_results = self.retrieve_bm25(query_text, top_k=top_k*2)
        bm25_scores = {idx: score for idx, score in bm25_results}
        
        # Normalize scores
        if semantic_scores:
            max_sem = max(semantic_scores.values())
            semantic_scores = {k: v/max_sem for k, v in semantic_scores.items()}
        
        if bm25_scores:
            max_bm25 = max(bm25_scores.values())
            if max_bm25 > 0:
                bm25_scores = {k: v/max_bm25 for k, v in bm25_scores.items()}
        
        # Combine scores
        all_indices = set(semantic_scores.keys()) | set(bm25_scores.keys())
        combined_scores = {}
        
        for idx in all_indices:
            sem_score = semantic_scores.get(idx, 0)
            bm25_score = bm25_scores.get(idx, 0)
            
            # Hybrid score
            combined_scores[idx] = (
                semantic_weight * sem_score +
                bm25_weight * bm25_score
            )
        
        # Sort by combined score
        sorted_results = sorted(
            combined_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        return sorted_results[:top_k]
    
    def retrieve(
        self,
        question: str,
        answer: str,
        context: str = "",
        top_k: int = None,
        method: str = "hybrid"
    ) -> List[str]:
        """
        Main retrieval function - Algorithm 1 implementation
        
        Input: Question Q, Correct Answer A, Knowledge Base KB
        Output: Augmented Context C_aug
        
        Args:
            question: Question text
            answer: Correct answer text
            context: Original context (optional)
            top_k: Number of documents to retrieve
            method: "semantic", "bm25", or "hybrid"
            
        Returns:
            List of retrieved documents
        """
        if top_k is None:
            top_k = self.config.TOP_K_RETRIEVAL
        
        if not self.knowledge_base:
            return []
        
        # Step 1-2: Encode and retrieve
        if method == "semantic":
            query_embedding = self.encode_query(question, answer)
            results = self.retrieve_semantic(query_embedding, top_k)
        elif method == "bm25":
            query_text = f"{question} {answer}"
            results = self.retrieve_bm25(query_text, top_k)
        else:  # hybrid
            results = self.retrieve_hybrid(question, answer, top_k)
        
        # Step 3: Get top-k documents
        retrieved_docs = []
        for idx, score in results:
            if score >= self.config.MIN_RETRIEVAL_SIMILARITY:
                retrieved_docs.append(self.knowledge_base[idx])
        
        return retrieved_docs
    
    def construct_augmented_context(
        self,
        original_context: str,
        retrieved_docs: List[str]
    ) -> str:
        """
        Construct augmented context from original and retrieved documents
        Theo Algorithm 1 Step 4: C_aug = concatenate(original_context, retrieved_docs)
        
        Args:
            original_context: Original context
            retrieved_docs: Retrieved documents
            
        Returns:
            Augmented context string
        """
        # Combine original context with retrieved documents
        parts = []
        
        if original_context:
            parts.append(f"Original Context:\n{original_context}")
        
        if retrieved_docs:
            parts.append("\nRetrieved Knowledge:")
            for i, doc in enumerate(retrieved_docs, 1):
                parts.append(f"\n[{i}] {doc}")
        
        augmented_context = "\n".join(parts)
        
        return augmented_context


def test_retrieval_rap():
    """Test function for RAP Retrieval"""
    
    # Sample knowledge base
    knowledge_base = [
        "Photosynthesis is the process by which plants convert light energy into chemical energy.",
        "Chloroplasts are organelles found in plant cells that conduct photosynthesis.",
        "Chlorophyll is the green pigment in plants that absorbs light energy.",
        "Plants produce oxygen as a byproduct of photosynthesis.",
        "Carbon dioxide and water are the raw materials for photosynthesis.",
        "Cellular respiration is the process of breaking down glucose to release energy.",
        "Mitochondria are the powerhouses of the cell where respiration occurs.",
        "DNA contains the genetic instructions for all living organisms.",
        "Proteins are made up of amino acids and perform many functions in cells.",
        "The cell membrane controls what enters and exits the cell.",
    ]
    
    print("Testing RAP Retrieval System...")
    print("=" * 60)
    
    # Initialize RAP
    rap = RetrievalRAP(knowledge_base=knowledge_base)
    
    # Test query
    question = "What is the main function of chloroplasts?"
    answer = "To conduct photosynthesis"
    
    print(f"\nQuestion: {question}")
    print(f"Answer: {answer}")
    
    # Test retrieval
    print("\n1. Retrieving relevant documents...")
    retrieved_docs = rap.retrieve(question, answer, top_k=3, method="hybrid")
    
    print(f"\nRetrieved {len(retrieved_docs)} documents:")
    for i, doc in enumerate(retrieved_docs, 1):
        print(f"\n[{i}] {doc}")
    
    # Test augmented context
    print("\n2. Constructing augmented context...")
    original_context = "Plants are living organisms that can make their own food."
    augmented_context = rap.construct_augmented_context(original_context, retrieved_docs)
    
    print("\nAugmented Context:")
    print("-" * 60)
    print(augmented_context)
    
    print("\n" + "=" * 60)
    print("RAP Retrieval test completed!")


if __name__ == "__main__":
    test_retrieval_rap()
