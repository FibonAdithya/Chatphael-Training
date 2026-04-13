import re
import random
from typing import List, Dict, Tuple


class NLPService:
    """Service for NLP operations, primarily Mad Libs word extraction."""

    # Common words to skip (too simple/common to be interesting blanks)
    SKIP_WORDS = {
        'i', 'me', 'my', 'you', 'your', 'we', 'us', 'our', 'they', 'them', 'their',
        'it', 'its', 'this', 'that', 'the', 'a', 'an', 'is', 'am', 'are', 'was',
        'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did',
        'will', 'would', 'could', 'should', 'may', 'might', 'must', 'can', 'and',
        'or', 'but', 'if', 'so', 'as', 'at', 'by', 'for', 'from', 'in', 'into',
        'of', 'on', 'to', 'with', 'not', 'no', 'yes', 'just', 'very', 'really',
        'then', 'than', 'when', 'what', 'who', 'how', 'why', 'where', 'which',
        'there', 'here', 'all', 'some', 'any', 'each', 'every', 'both', 'few',
        'more', 'most', 'other', 'such', 'only', 'own', 'same', 'too', 'also'
    }

    def extract_blankable_words(self, text: str) -> List[Dict]:
        """
        Extract words suitable for blanking using heuristic rules.
        Returns list of dicts with word info.
        """
        blankable = []
        words = list(re.finditer(r'\b([A-Za-z]+)\b', text))

        for match in words:
            word = match.group(1)
            word_lower = word.lower()

            # Skip short words and common words
            if len(word) < 3 or word_lower in self.SKIP_WORDS:
                continue

            word_type = self._classify_word(word_lower)

            if word_type:
                blankable.append({
                    'word': word,
                    'type': word_type,
                    'start': match.start(),
                    'end': match.end()
                })

        return blankable

    def _classify_word(self, word: str) -> str:
        """Classify a word by its likely part of speech using heuristics."""
        # Adverbs (ending in -ly)
        if word.endswith('ly') and len(word) > 4:
            return 'adverb'

        # Present participles / gerunds (-ing)
        if word.endswith('ing') and len(word) > 5:
            return 'verb'

        # Past tense / past participles (-ed)
        if word.endswith('ed') and len(word) > 4:
            return 'verb'

        # Common adjective endings
        adj_suffixes = ('ful', 'less', 'ous', 'ive', 'able', 'ible', 'al', 'ish', 'ic')
        if any(word.endswith(suf) for suf in adj_suffixes) and len(word) > 4:
            return 'adjective'

        # Common noun endings
        noun_suffixes = ('ness', 'tion', 'sion', 'ment', 'ity', 'ance', 'ence', 'er', 'or')
        if any(word.endswith(suf) for suf in noun_suffixes) and len(word) > 4:
            return 'noun'

        # Common verb patterns
        if word.endswith('ize') or word.endswith('ify') or word.endswith('ate'):
            return 'verb'

        # Default: longer words are likely nouns or verbs
        if len(word) >= 5:
            return random.choice(['noun', 'verb'])

        return None

    def create_mad_libs_template(self, quote: str, num_blanks: int = 2) -> Tuple[str, List[Dict]]:
        """
        Create a Mad Libs template from a quote.

        Returns:
            (template_string, list of blank info dicts)
        """
        blankable = self.extract_blankable_words(quote)

        if not blankable:
            # Fallback: find any word with 4+ characters
            words = quote.split()
            candidates = [(i, w) for i, w in enumerate(words) if len(w) >= 4]
            if candidates:
                idx, word = random.choice(candidates)
                # Find position in original string
                pos = 0
                for i, w in enumerate(words):
                    if i == idx:
                        break
                    pos += len(w) + 1
                return quote, [{
                    'original_word': word.strip('.,!?'),
                    'type': 'word',
                    'placeholder': '[WORD]',
                    'position': idx
                }]
            return quote, []

        # Select random words to blank (prioritize diversity of types)
        num_blanks = min(num_blanks, len(blankable))
        selected = random.sample(blankable, num_blanks)
        selected.sort(key=lambda x: x['start'], reverse=True)  # Process from end

        template = quote
        blanks_info = []

        for blank in selected:
            placeholder = f"[{blank['type'].upper()}]"
            template = template[:blank['start']] + placeholder + template[blank['end']:]
            blanks_info.append({
                'original_word': blank['word'],
                'type': blank['type'],
                'placeholder': placeholder
            })

        blanks_info.reverse()  # Return in order of appearance
        return template, blanks_info

    def fill_template(self, template: str, blanks_info: List[Dict], user_answers: Dict[int, str]) -> str:
        """
        Fill in the template with user's answers.

        Args:
            template: The template string with [TYPE] placeholders
            blanks_info: List of blank info from create_mad_libs_template
            user_answers: Dict mapping position (0-indexed) to user's word

        Returns:
            Filled template string
        """
        result = template
        for i, blank in enumerate(blanks_info):
            user_word = user_answers.get(i, f"[{blank['type']}]")
            result = result.replace(blank['placeholder'], user_word, 1)
        return result
