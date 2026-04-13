import threading
from numpy import dot
from numpy.linalg import norm


class SimilarityService:
    """Singleton service for semantic similarity using Sentence Transformers."""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self.model = None
        self._initialized = True

    def load_model(self):
        """Load model lazily on first use."""
        if self.model is None:
            with self._lock:
                if self.model is None:
                    from sentence_transformers import SentenceTransformer
                    self.model = SentenceTransformer('all-MiniLM-L6-v2')
        return self.model

    def word_similarity(self, word1: str, word2: str) -> float:
        """
        Return cosine similarity between two words (0-1).
        Higher = more semantically similar.
        """
        model = self.load_model()
        embeddings = model.encode([word1.lower().strip(), word2.lower().strip()])
        # Cosine similarity
        similarity = dot(embeddings[0], embeddings[1]) / (norm(embeddings[0]) * norm(embeddings[1]))
        return float(similarity)


_similarity_service = None


def get_similarity_service():
    global _similarity_service
    if _similarity_service is None:
        _similarity_service = SimilarityService()
    return _similarity_service
