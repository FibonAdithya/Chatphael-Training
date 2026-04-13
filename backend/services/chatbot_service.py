import random
import re
import numpy as np
from numpy import dot
from numpy.linalg import norm


class ChatbotService:
    """
    Hybrid retrieval + generation chatbot based on friend quotes.

    Workflow:
    1. Embed all quotes on initialization
    2. When user sends message, find most similar quotes
    3. Generate response by combining/transforming retrieved quotes
    """

    # Response templates for different moods
    RESPONSE_PREFIXES = [
        "",  # No prefix (most common)
        "Look, ",
        "Honestly, ",
        "Listen, ",
        "Okay but ",
        "Here's the thing, ",
    ]

    def __init__(self, quote_service, similarity_service):
        self.quote_service = quote_service
        self.similarity_service = similarity_service
        self.quotes = []
        self.embeddings = None
        self._initialize_embeddings()

    def _initialize_embeddings(self):
        """Pre-compute embeddings for all quotes."""
        all_quotes = self.quote_service.get_all_quotes()
        self.quotes = [q['quote'] for q in all_quotes]

        if self.quotes and self.similarity_service:
            model = self.similarity_service.load_model()
            self.embeddings = model.encode(self.quotes)

    def _find_similar_quotes(self, user_message, top_k=5):
        """Find the most semantically similar quotes to the user's message."""
        if self.embeddings is None or len(self.quotes) == 0:
            return []

        model = self.similarity_service.load_model()
        user_embedding = model.encode([user_message])[0]

        # Calculate cosine similarities
        similarities = []
        for i, quote_emb in enumerate(self.embeddings):
            sim = dot(user_embedding, quote_emb) / (norm(user_embedding) * norm(quote_emb))
            similarities.append((i, float(sim), self.quotes[i]))

        # Sort by similarity (descending)
        similarities.sort(key=lambda x: x[1], reverse=True)

        return similarities[:top_k]

    def generate_response(self, user_message):
        """
        Generate a chatbot response based on user message.

        Returns dict with:
        - response: the generated response
        - similar_quotes: list of quotes that inspired the response
        - method: which generation method was used
        """
        # Find similar quotes
        similar = self._find_similar_quotes(user_message, top_k=5)

        if not similar:
            return {
                'response': "I got nothing for you.",
                'similar_quotes': [],
                'method': 'fallback'
            }

        top_quote = similar[0][2]
        top_similarity = similar[0][1]

        # If very high similarity (>0.7), return the quote directly with slight modification
        if top_similarity > 0.7:
            response = self._modify_quote(top_quote)
            return {
                'response': response,
                'similar_quotes': [q[2] for q in similar[:3]],
                'method': 'direct_match'
            }

        # For medium similarity, try to combine quotes
        if top_similarity > 0.4 and len(similar) >= 2:
            response = self._combine_quotes(similar[:3])
            if response:
                return {
                    'response': response,
                    'similar_quotes': [q[2] for q in similar[:3]],
                    'method': 'mashup'
                }

        # For lower similarity, use quote transformation
        response = self._transform_quote(top_quote, user_message)
        return {
            'response': response,
            'similar_quotes': [q[2] for q in similar[:3]],
            'method': 'transform'
        }

    def _modify_quote(self, quote):
        """Slightly modify a quote for variety."""
        # 50% chance to add a prefix
        if random.random() < 0.5:
            prefix = random.choice(self.RESPONSE_PREFIXES)
            if prefix:
                # Lowercase first letter if adding prefix
                if quote and quote[0].isupper():
                    quote = quote[0].lower() + quote[1:]
                return prefix + quote

        return quote

    def _combine_quotes(self, similar_quotes):
        """Combine parts from multiple similar quotes."""
        if len(similar_quotes) < 2:
            return None

        quote1 = similar_quotes[0][2]
        quote2 = similar_quotes[1][2]

        # Try to split at natural boundaries
        boundary_pattern = r'[,;.!?]|\s+(?:and|but|or|because|so)\s+'

        parts1 = re.split(boundary_pattern, quote1)
        parts2 = re.split(boundary_pattern, quote2)

        # Clean up parts
        parts1 = [p.strip() for p in parts1 if p and len(p.strip()) > 3]
        parts2 = [p.strip() for p in parts2 if p and len(p.strip()) > 3]

        if len(parts1) >= 1 and len(parts2) >= 1:
            # Take first part from quote1, combine with part from quote2
            first = parts1[0]
            second = random.choice(parts2)

            # Ensure proper case
            if second and second[0].isupper():
                second = second[0].lower() + second[1:] if len(second) > 1 else second.lower()

            # Choose a connector
            connectors = ['. ', ', ', ' and ', ' but ', '... ']
            connector = random.choice(connectors)

            combined = first + connector + second

            # Maybe add a prefix
            if random.random() < 0.3:
                prefix = random.choice(self.RESPONSE_PREFIXES)
                if prefix:
                    combined = prefix + combined[0].lower() + combined[1:]

            # Ensure ends with punctuation
            if combined and combined[-1] not in '.!?':
                combined += random.choice(['.', '!', '...'])

            return combined

        return None

    def _transform_quote(self, quote, user_message):
        """Transform a quote to make it more responsive to user input."""
        # Extract potential keywords from user message
        user_words = set(re.findall(r'\b[a-zA-Z]{4,}\b', user_message.lower()))

        # Simple transformations
        transformations = [
            # Add response prefix
            lambda q: random.choice(["Well, ", "I mean, ", "Okay so "]) + q[0].lower() + q[1:] if q else q,
            # Make it a question
            lambda q: q.rstrip('.!') + '?' if q and not q.endswith('?') else q,
            # Add emphasis
            lambda q: q.rstrip('.') + '!' if q and q.endswith('.') else q,
            # Add trailing thought
            lambda q: q.rstrip('.!?') + "... you know?" if q else q,
            # Direct address
            lambda q: "You know what? " + q if q else q,
        ]

        transform = random.choice(transformations)
        return transform(quote)

    def get_random_quote(self):
        """Get a random quote for unprompted responses."""
        if not self.quotes:
            return "I got nothing."
        return random.choice(self.quotes)


_chatbot_service = None


def get_chatbot_service(quote_service, similarity_service):
    """Get or create the ChatbotService singleton."""
    global _chatbot_service
    if _chatbot_service is None:
        _chatbot_service = ChatbotService(quote_service, similarity_service)
    return _chatbot_service
