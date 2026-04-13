import random
from pathlib import Path


class QuoteService:
    """Service for managing real quotes from quotes.txt."""

    def __init__(self, quotes_file=None):
        if quotes_file is None:
            quotes_file = Path(__file__).parent.parent.parent / 'quotes.txt'
        self.quotes_file = Path(quotes_file)
        self._quotes = None

    @property
    def quotes(self):
        """Lazy load quotes from file."""
        if self._quotes is None:
            with open(self.quotes_file, 'r', encoding='utf-8') as f:
                self._quotes = [line.strip() for line in f if line.strip()]
        return self._quotes

    def get_random_quote(self):
        """Get a random real quote with its index."""
        idx = random.randint(0, len(self.quotes) - 1)
        return {'quote': self.quotes[idx], 'index': idx}

    def get_random_quotes(self, n):
        """Get n random unique quotes."""
        indices = random.sample(range(len(self.quotes)), min(n, len(self.quotes)))
        return [{'quote': self.quotes[i], 'index': i} for i in indices]

    def get_quote_by_index(self, index):
        """Get quote by line number (0-indexed)."""
        if 0 <= index < len(self.quotes):
            return self.quotes[index]
        return None

    def split_quote_for_completion(self, quote):
        """
        Split a quote roughly in half for the completion game.
        Returns (first_half, second_half).
        """
        words = quote.split()
        if len(words) < 4:
            mid = len(quote) // 2
            return quote[:mid], quote[mid:]

        # Split somewhere between 40-60% of the way through
        min_split = max(2, len(words) * 2 // 5)
        max_split = min(len(words) - 2, len(words) * 3 // 5)

        if min_split >= max_split:
            mid_word = len(words) // 2
        else:
            mid_word = random.randint(min_split, max_split)

        first_half = ' '.join(words[:mid_word])
        second_half = ' '.join(words[mid_word:])
        return first_half, second_half

    def get_quote_suitable_for_madlibs(self, min_words=5):
        """Get a quote that has enough words for Mad Libs."""
        suitable_quotes = [
            (i, q) for i, q in enumerate(self.quotes)
            if len(q.split()) >= min_words
        ]
        if not suitable_quotes:
            return self.get_random_quote()

        idx, quote = random.choice(suitable_quotes)
        return {'quote': quote, 'index': idx}

    def get_all_quotes(self):
        """Get all quotes with their indices."""
        return [{'quote': q, 'index': i} for i, q in enumerate(self.quotes)]
