import random
import re

from .model_service import get_model_service


# Common words to skip when doing synonym replacement
SKIP_WORDS = {
    'i', 'me', 'my', 'you', 'your', 'we', 'us', 'our', 'they', 'them', 'their',
    'it', 'its', 'this', 'that', 'the', 'a', 'an', 'is', 'am', 'are', 'was',
    'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did',
    'will', 'would', 'could', 'should', 'may', 'might', 'must', 'can', 'and',
    'or', 'but', 'if', 'so', 'as', 'at', 'by', 'for', 'from', 'in', 'into',
    'of', 'on', 'to', 'with', 'not', 'no', 'yes', 'just', 'very', 'really',
    'then', 'than', 'when', 'what', 'who', 'how', 'why', 'where', 'which',
    'there', 'here', 'all', 'some', 'any', 'each', 'every', 'both', 'few',
    'more', 'most', 'other', 'such', 'only', 'own', 'same', 'too', 'also',
    "i'm", "i'll", "i've", "don't", "can't", "won't", "it's", "that's",
    'like', 'know', 'think', 'want', 'need', 'make', 'take', 'come', 'going',
    'fuck', 'fucking', 'shit', 'damn', 'hell', 'gonna', 'wanna', 'gotta'
}


class FakeQuoteService:
    """Service for generating fake quotes using multiple strategies."""

    # Pattern to split quotes at natural boundaries
    BOUNDARY_PATTERN = r'[,;]|\s+(?:and|but|or|because|since|while|though)\s+'

    # Quantifier words that can be swapped
    QUANTIFIER_SWAPS = {
        'all': 'some', 'every': 'most', 'always': 'sometimes',
        'everyone': 'someone', 'everything': 'something',
        'never': 'rarely', 'nothing': 'little', 'nobody': 'few people',
        'some': 'all', 'most': 'every', 'sometimes': 'always',
        'someone': 'everyone', 'something': 'everything',
        'rarely': 'never', 'little': 'nothing'
    }

    # Verbs where we can insert 'not'
    AUXILIARY_VERBS = {'is', 'are', 'was', 'were', 'do', 'does', 'did', 'can', 'will', 'would', 'could', 'should', 'have', 'has', 'had'}

    def __init__(self, quote_service, similarity_service=None):
        self.quote_service = quote_service
        self.similarity_service = similarity_service
        self.model_service = get_model_service()
        self.vocabulary = []
        self._build_vocabulary()

    def _build_vocabulary(self):
        """Build vocabulary of content words from all quotes."""
        all_quotes = self.quote_service.get_all_quotes()
        words = set()
        for q in all_quotes:
            for word in re.findall(r'\b[a-zA-Z]{4,}\b', q['quote']):
                clean = word.lower()
                if clean not in SKIP_WORDS:
                    words.add(clean)
        self.vocabulary = list(words)

    def generate_fake_quote(self):
        """
        Generate a fake quote using a random strategy.
        Returns (fake_quote, original_quote) tuple.
        """
        r = random.random()
        if r < 0.30:
            return self._generate_model_quote()
        elif r < 0.58:
            return self._generate_mashup()
        elif r < 0.80:
            return self._generate_synonym_swap()
        else:
            return self._generate_rule_transform()

    def _generate_model_quote(self):
        """Strategy 4: Use fine-tuned GPT-2 to generate a fake quote."""
        return self.model_service.generate_fake_quote(self.quote_service)

    def _generate_mashup(self):
        """
        Strategy 1: Combine parts from two different quotes.
        Returns (fake_quote, original_quote) tuple.
        """
        q1 = self.quote_service.get_random_quote()
        q2 = self.quote_service.get_random_quote()

        # Ensure different quotes
        attempts = 0
        while q2['quote'] == q1['quote'] and attempts < 10:
            q2 = self.quote_service.get_random_quote()
            attempts += 1

        quote1 = q1['quote']
        quote2 = q2['quote']

        # Try to split at natural boundaries
        parts1 = re.split(self.BOUNDARY_PATTERN, quote1)
        parts2 = re.split(self.BOUNDARY_PATTERN, quote2)

        # Clean up empty parts
        parts1 = [p.strip() for p in parts1 if p and p.strip()]
        parts2 = [p.strip() for p in parts2 if p and p.strip()]

        if len(parts1) >= 2 and len(parts2) >= 2:
            # Take first part of quote1, last part of quote2
            first = parts1[0]
            second = parts2[-1]

            # Ensure proper case transition
            if second and not second[0].isupper():
                second = second[0].lower() + second[1:] if len(second) > 1 else second.lower()

            # Add connector if needed
            connectors = [', ', ' and ', ' but ', ' so ']
            connector = random.choice(connectors)

            fake = first + connector + second
            return fake, quote1

        # Fallback: word-level mashup
        words1 = quote1.split()
        words2 = quote2.split()

        if len(words1) >= 4 and len(words2) >= 4:
            # Take first half of words from quote1, second half from quote2
            mid1 = len(words1) // 2
            mid2 = len(words2) // 2
            fake = ' '.join(words1[:mid1]) + ' ' + ' '.join(words2[mid2:])
            return fake, quote1

        # Ultimate fallback to synonym swap
        return self._generate_synonym_swap()

    def _generate_synonym_swap(self):
        """
        Strategy 2: Replace content words with similar alternatives.
        Returns (fake_quote, original_quote) tuple.
        """
        quote_data = self.quote_service.get_random_quote()
        original = quote_data['quote']
        words = original.split()

        changed = False
        changed_count = 0
        target_changes = max(1, len(words) // 4)  # Change ~25% of words

        for i, word in enumerate(words):
            if changed_count >= target_changes:
                break

            clean = re.sub(r'[^\w]', '', word).lower()

            if len(clean) >= 4 and clean not in SKIP_WORDS and random.random() < 0.5:
                replacement = self._find_similar_word(clean)
                if replacement and replacement != clean:
                    words[i] = self._transfer_format(word, replacement)
                    changed = True
                    changed_count += 1

        if not changed:
            # Force at least one change with a random word from vocabulary
            content_indices = [
                i for i, w in enumerate(words)
                if len(re.sub(r'[^\w]', '', w)) >= 4
                and re.sub(r'[^\w]', '', w).lower() not in SKIP_WORDS
            ]
            if content_indices and self.vocabulary:
                idx = random.choice(content_indices)
                replacement = random.choice(self.vocabulary)
                words[idx] = self._transfer_format(words[idx], replacement)
                changed = True

        if not changed:
            # If still no change, fall back to rule transform
            return self._generate_rule_transform()

        return ' '.join(words), original

    def _find_similar_word(self, word):
        """Find a similar word from vocabulary using embeddings."""
        if not self.similarity_service or not self.vocabulary:
            # Fallback: return a random word from vocabulary
            if self.vocabulary:
                candidates = [w for w in self.vocabulary if w != word]
                if candidates:
                    return random.choice(candidates)
            return None

        # Sample candidates from vocabulary
        candidates = random.sample(self.vocabulary, min(50, len(self.vocabulary)))
        best_word, best_sim = None, 0.3  # Minimum similarity threshold

        for candidate in candidates:
            if candidate != word:
                try:
                    sim = self.similarity_service.word_similarity(word, candidate)
                    # Want similar but not too similar (would be obvious)
                    if 0.35 < sim < 0.80 and sim > best_sim:
                        best_word, best_sim = candidate, sim
                except Exception:
                    continue

        return best_word

    def _transfer_format(self, original, replacement):
        """Transfer punctuation and capitalization from original to replacement."""
        # Extract leading/trailing punctuation
        leading = ''
        trailing = ''

        for char in original:
            if char.isalpha():
                break
            leading += char

        for char in reversed(original):
            if char.isalpha():
                break
            trailing = char + trailing

        # Match capitalization
        alpha_original = re.sub(r'[^\w]', '', original)
        if alpha_original.isupper():
            replacement = replacement.upper()
        elif alpha_original and alpha_original[0].isupper():
            replacement = replacement.capitalize()

        return leading + replacement + trailing

    def _generate_rule_transform(self):
        """
        Strategy 3: Apply linguistic transformations.
        Returns (fake_quote, original_quote) tuple.
        """
        quote_data = self.quote_service.get_random_quote()
        original = quote_data['quote']

        # Try quantifier swap first (most natural sounding)
        for old, new in self.QUANTIFIER_SWAPS.items():
            pattern = r'\b' + re.escape(old) + r'\b'
            if re.search(pattern, original, re.IGNORECASE):
                # Preserve case
                def replace_preserve_case(match):
                    matched = match.group(0)
                    if matched.isupper():
                        return new.upper()
                    elif matched[0].isupper():
                        return new.capitalize()
                    return new

                fake = re.sub(pattern, replace_preserve_case, original, count=1, flags=re.IGNORECASE)
                if fake != original:
                    return fake, original

        # Try negation insertion
        words = original.split()
        for i, word in enumerate(words):
            clean = word.lower().rstrip('.,!?;:')
            if clean in self.AUXILIARY_VERBS:
                # Check if 'not' isn't already there
                if i + 1 < len(words) and words[i + 1].lower() not in ('not', "n't"):
                    words.insert(i + 1, 'not')
                    return ' '.join(words), original

        # Try removing existing negation
        for i, word in enumerate(words):
            if word.lower() == 'not':
                words.pop(i)
                return ' '.join(words), original
            elif word.lower().endswith("n't"):
                # Convert "don't" -> "do", "can't" -> "can", etc.
                base = word[:-3]
                if base.lower() in ('do', 'does', 'did', 'ca', 'wo', 'should', 'would', 'could', 'has', 'have', 'had'):
                    if base.lower() == 'ca':
                        base = 'can'
                    elif base.lower() == 'wo':
                        base = 'will'
                    words[i] = base
                    return ' '.join(words), original

        # Fallback: prepend modifier
        modifiers = ["Honestly,", "Actually,", "Surprisingly,", "Apparently,", "Supposedly,"]
        modifier = random.choice(modifiers)

        # Adjust case if needed
        if original and original[0].isupper():
            fake = modifier + " " + original[0].lower() + original[1:]
        else:
            fake = modifier + " " + original

        return fake, original


_fake_quote_service = None


def get_fake_quote_service(quote_service, similarity_service=None):
    """Get or create the FakeQuoteService singleton."""
    global _fake_quote_service
    if _fake_quote_service is None:
        _fake_quote_service = FakeQuoteService(quote_service, similarity_service)
    return _fake_quote_service
