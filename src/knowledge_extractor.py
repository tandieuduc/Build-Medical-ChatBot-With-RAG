"""
Knowledge Extractor Module - Triển khai Phase 2 của tác giả
Trích xuất entities, relationships và xây dựng Knowledge Graph
"""

import re
import nltk
from typing import List, Dict, Tuple, Set
import networkx as nx
from collections import defaultdict
from sentence_transformers import SentenceTransformer
import numpy as np

from src.config import Config


class KnowledgeExtractor:
    """
    Trích xuất knowledge từ text và xây dựng Knowledge Graph
    Theo phương pháp của tác giả trong Phase 2: Knowledge Extraction
    """
    
    def __init__(self, embedding_model: SentenceTransformer = None):
        """
        Initialize Knowledge Extractor
        
        Args:
            embedding_model: Pre-loaded embedding model (optional)
        """
        self.config = Config()
        self.embedding_model = embedding_model
        
        # Download required NLTK data if not available
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', quiet=True)
        
        try:
            nltk.data.find('taggers/averaged_perceptron_tagger')
        except LookupError:
            nltk.download('averaged_perceptron_tagger', quiet=True)
        
        try:
            nltk.data.find('chunkers/maxent_ne_chunker')
        except LookupError:
            nltk.download('maxent_ne_chunker', quiet=True)
        
        try:
            nltk.data.find('corpora/words')
        except LookupError:
            nltk.download('words', quiet=True)
    
    def extract_entities(self, text: str) -> List[str]:
        """
        Trích xuất entities từ text sử dụng NLTK
        
        Args:
            text: Input text
            
        Returns:
            List of extracted entities
        """
        # Tokenize và POS tagging
        sentences = nltk.sent_tokenize(text)
        entities = []
        
        for sentence in sentences:
            # Tokenize words
            words = nltk.word_tokenize(sentence)
            
            # POS tagging
            pos_tags = nltk.pos_tag(words)
            
            # Named Entity Recognition
            try:
                ne_tree = nltk.ne_chunk(pos_tags, binary=False)
                
                # Extract named entities
                for subtree in ne_tree:
                    if hasattr(subtree, 'label'):
                        entity = " ".join([word for word, tag in subtree.leaves()])
                        entities.append(entity)
            except:
                pass
            
            # Extract noun phrases (important concepts)
            # Pattern: (Adjective)* (Noun)+
            noun_phrases = []
            i = 0
            while i < len(pos_tags):
                phrase = []
                # Collect adjectives
                while i < len(pos_tags) and pos_tags[i][1].startswith('JJ'):
                    phrase.append(pos_tags[i][0])
                    i += 1
                # Collect nouns
                while i < len(pos_tags) and pos_tags[i][1].startswith('NN'):
                    phrase.append(pos_tags[i][0])
                    i += 1
                
                if phrase and any(tag.startswith('NN') for word, tag in pos_tags[i-len(phrase):i]):
                    noun_phrases.append(" ".join(phrase))
                
                if not phrase:
                    i += 1
            
            entities.extend(noun_phrases)
        
        # Remove duplicates and clean
        entities = list(set([e.strip() for e in entities if len(e.strip()) > 2]))
        
        return entities
    
    def extract_key_concepts(self, text: str, top_k: int = 10) -> List[str]:
        """
        Trích xuất key concepts từ text
        
        Args:
            text: Input text
            top_k: Number of top concepts to return
            
        Returns:
            List of key concepts
        """
        entities = self.extract_entities(text)
        
        # Score entities by frequency and position
        entity_scores = defaultdict(float)
        
        sentences = nltk.sent_tokenize(text)
        for idx, sentence in enumerate(sentences):
            sentence_lower = sentence.lower()
            # Earlier sentences get higher weight
            position_weight = 1.0 / (idx + 1)
            
            for entity in entities:
                if entity.lower() in sentence_lower:
                    # Frequency + position weight
                    entity_scores[entity] += (1.0 + position_weight)
        
        # Sort by score
        sorted_entities = sorted(entity_scores.items(), key=lambda x: x[1], reverse=True)
        
        return [entity for entity, score in sorted_entities[:top_k]]
    
    def extract_relationships(self, text: str, entities: List[str]) -> List[Tuple[str, str, str]]:
        """
        Trích xuất relationships giữa các entities
        
        Args:
            text: Input text
            entities: List of entities
            
        Returns:
            List of (entity1, relation, entity2) tuples
        """
        relationships = []
        sentences = nltk.sent_tokenize(text)
        
        # Common relation patterns
        relation_patterns = [
            (r'(\w+)\s+is\s+a\s+(\w+)', 'is_a'),
            (r'(\w+)\s+has\s+(\w+)', 'has'),
            (r'(\w+)\s+contains\s+(\w+)', 'contains'),
            (r'(\w+)\s+requires\s+(\w+)', 'requires'),
            (r'(\w+)\s+causes\s+(\w+)', 'causes'),
            (r'(\w+)\s+produces\s+(\w+)', 'produces'),
            (r'(\w+)\s+uses\s+(\w+)', 'uses'),
            (r'(\w+)\s+part\s+of\s+(\w+)', 'part_of'),
        ]
        
        for sentence in sentences:
            sentence_lower = sentence.lower()
            
            # Find entity pairs in same sentence
            entities_in_sentence = [e for e in entities if e.lower() in sentence_lower]
            
            if len(entities_in_sentence) >= 2:
                # Check for explicit relation patterns
                for pattern, relation_type in relation_patterns:
                    matches = re.finditer(pattern, sentence_lower)
                    for match in matches:
                        relationships.append((match.group(1), relation_type, match.group(2)))
                
                # Co-occurrence relation (entities in same sentence are related)
                for i in range(len(entities_in_sentence)):
                    for j in range(i + 1, len(entities_in_sentence)):
                        relationships.append((
                            entities_in_sentence[i],
                            'related_to',
                            entities_in_sentence[j]
                        ))
        
        return relationships
    
    def build_knowledge_graph(self, text: str) -> nx.Graph:
        """
        Xây dựng Knowledge Graph từ text
        Theo cấu trúc trong paper của tác giả
        
        Args:
            text: Input text
            
        Returns:
            NetworkX graph representing knowledge
        """
        # Extract entities and relationships
        entities = self.extract_entities(text)
        key_concepts = self.extract_key_concepts(text, top_k=20)
        relationships = self.extract_relationships(text, entities)
        
        # Create graph
        G = nx.Graph()
        
        # Add nodes (entities)
        for entity in entities:
            # Determine if it's a key concept
            is_key = entity in key_concepts
            G.add_node(entity, type='concept', is_key=is_key)
        
        # Add edges (relationships)
        for entity1, relation, entity2 in relationships:
            # Find matching entities (case-insensitive)
            e1_matches = [e for e in entities if entity1.lower() in e.lower() or e.lower() in entity1.lower()]
            e2_matches = [e for e in entities if entity2.lower() in e.lower() or e.lower() in entity2.lower()]
            
            if e1_matches and e2_matches:
                e1 = e1_matches[0]
                e2 = e2_matches[0]
                
                if G.has_node(e1) and G.has_node(e2):
                    # Calculate edge weight based on relation type
                    weight = 0.8 if relation != 'related_to' else 0.5
                    
                    if G.has_edge(e1, e2):
                        # Increase weight if relation already exists
                        G[e1][e2]['weight'] += 0.1
                    else:
                        G.add_edge(e1, e2, relation=relation, weight=weight)
        
        return G
    
    def get_related_concepts(
        self,
        graph: nx.Graph,
        concept: str,
        max_distance: int = None
    ) -> List[Tuple[str, float]]:
        """
        Lấy các concepts liên quan từ knowledge graph
        Theo Algorithm 2 trong paper: query knowledge graph for related concepts
        
        Args:
            graph: Knowledge graph
            concept: Source concept
            max_distance: Maximum distance in graph (default from config)
            
        Returns:
            List of (concept, distance) tuples
        """
        if max_distance is None:
            max_distance = self.config.KG_MAX_DISTANCE
        
        # Find concept in graph (case-insensitive matching)
        matching_nodes = [
            node for node in graph.nodes()
            if concept.lower() in node.lower() or node.lower() in concept.lower()
        ]
        
        if not matching_nodes:
            return []
        
        source_node = matching_nodes[0]
        related_concepts = []
        
        # BFS to find concepts within max_distance
        try:
            # Get shortest path lengths to all reachable nodes
            path_lengths = nx.single_source_shortest_path_length(
                graph, source_node, cutoff=max_distance
            )
            
            for node, distance in path_lengths.items():
                if node != source_node and distance > 0:
                    # Calculate similarity score based on distance and edge weights
                    try:
                        path = nx.shortest_path(graph, source_node, node)
                        # Average edge weight along path
                        path_weight = 0
                        for i in range(len(path) - 1):
                            if graph.has_edge(path[i], path[i+1]):
                                path_weight += graph[path[i]][path[i+1]].get('weight', 0.5)
                        
                        avg_weight = path_weight / (len(path) - 1) if len(path) > 1 else 0.5
                        
                        # Score: higher weight, shorter distance = higher score
                        score = avg_weight / distance
                        
                        related_concepts.append((node, score))
                    except:
                        related_concepts.append((node, 1.0 / distance))
            
            # Sort by score
            related_concepts.sort(key=lambda x: x[1], reverse=True)
            
        except nx.NetworkXError:
            pass
        
        return related_concepts
    
    def compute_concept_embeddings(
        self,
        concepts: List[str]
    ) -> Dict[str, np.ndarray]:
        """
        Tính embeddings cho các concepts
        
        Args:
            concepts: List of concepts
            
        Returns:
            Dictionary mapping concept to embedding vector
        """
        if self.embedding_model is None:
            return {}
        
        embeddings = self.embedding_model.encode(concepts, convert_to_numpy=True)
        
        return {concept: emb for concept, emb in zip(concepts, embeddings)}
    
    def get_semantic_neighbors(
        self,
        concept: str,
        all_concepts: List[str],
        concept_embeddings: Dict[str, np.ndarray],
        top_k: int = 10,
        min_similarity: float = None,
        max_similarity: float = None
    ) -> List[Tuple[str, float]]:
        """
        Lấy semantic neighbors của concept dựa trên embeddings
        Theo Algorithm 2: filter concepts by semantic similarity
        
        Args:
            concept: Source concept
            all_concepts: All available concepts
            concept_embeddings: Pre-computed embeddings
            top_k: Number of neighbors to return
            min_similarity: Minimum similarity threshold
            max_similarity: Maximum similarity threshold
            
        Returns:
            List of (concept, similarity) tuples
        """
        if min_similarity is None:
            min_similarity = self.config.PLAUSIBILITY_MIN
        if max_similarity is None:
            max_similarity = self.config.PLAUSIBILITY_MAX
        
        if concept not in concept_embeddings:
            return []
        
        concept_emb = concept_embeddings[concept]
        neighbors = []
        
        for other_concept in all_concepts:
            if other_concept == concept:
                continue
            
            if other_concept in concept_embeddings:
                other_emb = concept_embeddings[other_concept]
                
                # Cosine similarity
                similarity = np.dot(concept_emb, other_emb) / (
                    np.linalg.norm(concept_emb) * np.linalg.norm(other_emb)
                )
                
                # Filter by similarity range (sweet spot for plausibility)
                if min_similarity <= similarity <= max_similarity:
                    neighbors.append((other_concept, float(similarity)))
        
        # Sort by similarity
        neighbors.sort(key=lambda x: x[1], reverse=True)
        
        return neighbors[:top_k]


def test_knowledge_extractor():
    """Test function for Knowledge Extractor"""
    
    # Sample educational text
    text = """
    Photosynthesis is a process used by plants and other organisms to convert 
    light energy into chemical energy. This chemical energy is stored in 
    carbohydrate molecules, such as sugars. Photosynthesis occurs in chloroplasts, 
    which contain chlorophyll. The process requires carbon dioxide and water, 
    and produces glucose and oxygen. Plants use the glucose for energy and growth.
    """
    
    print("Testing Knowledge Extractor...")
    print("=" * 60)
    
    extractor = KnowledgeExtractor()
    
    # Test entity extraction
    print("\n1. Extracting entities...")
    entities = extractor.extract_entities(text)
    print(f"Found {len(entities)} entities:")
    for entity in entities[:10]:
        print(f"  - {entity}")
    
    # Test key concepts
    print("\n2. Extracting key concepts...")
    key_concepts = extractor.extract_key_concepts(text, top_k=5)
    print(f"Top 5 key concepts:")
    for concept in key_concepts:
        print(f"  - {concept}")
    
    # Test knowledge graph
    print("\n3. Building knowledge graph...")
    graph = extractor.build_knowledge_graph(text)
    print(f"Graph has {graph.number_of_nodes()} nodes and {graph.number_of_edges()} edges")
    
    # Test related concepts
    if key_concepts:
        print(f"\n4. Finding concepts related to '{key_concepts[0]}'...")
        related = extractor.get_related_concepts(graph, key_concepts[0], max_distance=2)
        print(f"Found {len(related)} related concepts:")
        for concept, score in related[:5]:
            print(f"  - {concept} (score: {score:.3f})")
    
    print("\n" + "=" * 60)
    print("Knowledge Extractor test completed!")


if __name__ == "__main__":
    test_knowledge_extractor()
