import threading
import random
from pathlib import Path


# Words to skip when selecting words to mutate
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
    "i'm", "i'll", "i've", "don't", "can't", "won't", "it's", "that's"
}


class ModelService:
    """Singleton service for GPT-2 model management."""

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
        self.tokenizer = None
        self.model_path = Path(__file__).parent.parent.parent / 'friend_quotes_model'
        self._initialized = True

    def load_model(self):
        """Load model lazily on first use."""
        if self.model is None:
            with self._lock:
                if self.model is None:
                    from transformers import GPT2LMHeadModel, GPT2Tokenizer

                    self.tokenizer = GPT2Tokenizer.from_pretrained(str(self.model_path))
                    self.model = GPT2LMHeadModel.from_pretrained(str(self.model_path))
                    self.model.eval()

                    if self.tokenizer.pad_token is None:
                        self.tokenizer.pad_token = self.tokenizer.eos_token

        return self.model, self.tokenizer

    def generate_quote(self, prompt="", max_length=50, temperature=0.8):
        """Generate a fake quote using the trained model."""
        model, tokenizer = self.load_model()

        # Use BOS token for empty prompts to avoid empty tensor issues
        if not prompt:
            prompt = tokenizer.bos_token or " "

        inputs = tokenizer.encode(prompt, return_tensors="pt")

        # Create attention mask
        attention_mask = (inputs != tokenizer.pad_token_id).long()

        outputs = model.generate(
            inputs,
            attention_mask=attention_mask,
            max_new_tokens=max_length,
            temperature=temperature,
            top_k=50,
            top_p=0.95,
            no_repeat_ngram_size=2,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
        generated = tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Clean up the generated text - take first sentence-like chunk
        generated = generated.strip()
        if '\n' in generated:
            generated = generated.split('\n')[0]

        return generated

    def _generate_next_word(self, context, temperature=0.9, avoid_word=None, max_retries=5):
        """Generate just the next word given a context, optionally avoiding a specific word."""
        model, tokenizer = self.load_model()

        if not context:
            context = " "

        current_temp = temperature
        new_word = "thing"
        avoid_clean = avoid_word.lower().strip('.,!?"\';:()[]') if avoid_word else None

        for attempt in range(max_retries):
            inputs = tokenizer.encode(context, return_tensors="pt")
            attention_mask = (inputs != tokenizer.pad_token_id).long()

            outputs = model.generate(
                inputs,
                attention_mask=attention_mask,
                max_new_tokens=3,
                temperature=current_temp,
                top_k=50,
                top_p=0.95,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )

            generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
            new_text = generated[len(context):].strip()
            words = new_text.split()
            new_word = words[0] if words else "thing"

            # Check if we should avoid this word
            if avoid_clean:
                new_clean = new_word.lower().strip('.,!?"\';:()[]')
                if new_clean == avoid_clean:
                    current_temp = min(1.5, current_temp + 0.2)  # Increase randomness more aggressively
                    continue

            return new_word

        # If we exhausted retries, use a fallback replacement
        if avoid_clean:
            fallback_words = ['crazy', 'weird', 'strange', 'funny', 'wild', 'random', 'chaotic', 'absolute', 'total', 'complete']
            return random.choice(fallback_words)

        return new_word

    def generate_mutated_quote(self, quote_service, mask_ratio=0.4, _retry_count=0):
        """
        Strategy 1: Take a real quote and mutate some words.
        Makes fake quotes that maintain natural structure.
        Returns (fake_quote, original_quote) tuple.
        """
        real_quote = quote_service.get_random_quote()['quote']
        words = real_quote.split()
        original_words = words.copy()

        # Find maskable word positions (skip short/common words)
        maskable = []
        for i, w in enumerate(words):
            # Strip punctuation for checking
            clean_word = w.lower().strip('.,!?"\';:()[]')
            if len(clean_word) > 3 and clean_word not in SKIP_WORDS:
                maskable.append(i)

        if not maskable:
            # Fallback: just return with one random word changed
            if len(words) > 2:
                pos = random.randint(1, len(words) - 1)
                context = ' '.join(words[:pos])
                original_word = words[pos]
                words[pos] = self._generate_next_word(context, avoid_word=original_word)
            return ' '.join(words), real_quote

        # Mask 30-50% of maskable words
        num_to_mask = max(1, int(len(maskable) * mask_ratio))
        num_to_mask = min(num_to_mask, len(maskable))
        positions_to_mask = random.sample(maskable, num_to_mask)

        # Track if we actually changed anything
        changes_made = 0

        # Sort positions so we process left-to-right
        for pos in sorted(positions_to_mask):
            context = ' '.join(words[:pos])
            original_word = words[pos]
            original_clean = original_word.lower().strip('.,!?"\';:()[]')

            new_word = self._generate_next_word(context, avoid_word=original_word)
            new_clean = new_word.lower().strip('.,!?"\';:()[]')

            # Preserve original punctuation if any
            trailing_punct = ''
            for char in reversed(original_word):
                if char in '.,!?"\';:()[]':
                    trailing_punct = char + trailing_punct
                else:
                    break

            words[pos] = new_word + trailing_punct

            if new_clean != original_clean:
                changes_made += 1

        mutated = ' '.join(words)

        # If no actual changes were made, retry with higher mask ratio or use fallback
        if changes_made == 0:
            if _retry_count < 3:
                return self.generate_mutated_quote(quote_service, min(0.6, mask_ratio + 0.1), _retry_count + 1)
            else:
                # Force at least one word change using fallback
                fallback_words = ['crazy', 'weird', 'strange', 'funny', 'wild', 'random', 'chaotic', 'ridiculous']
                if maskable:
                    pos = random.choice(maskable)
                    trailing_punct = ''
                    for char in reversed(original_words[pos]):
                        if char in '.,!?"\';:()[]':
                            trailing_punct = char + trailing_punct
                        else:
                            break
                    words[pos] = random.choice(fallback_words) + trailing_punct
                    mutated = ' '.join(words)

        return mutated, real_quote

    def generate_prompted_quote(self, quote_service, max_tokens=20, _retry_count=0):
        """
        Strategy 2: Use starting words from a real quote as prompt.
        Generates shorter, more coherent completions.
        Returns (fake_quote, original_quote) tuple.
        """
        real_quote = quote_service.get_random_quote()['quote']
        words = real_quote.split()

        # Take first 2-4 words as prompt
        num_prompt_words = random.randint(2, min(4, len(words)))
        prompt = ' '.join(words[:num_prompt_words])

        # Generate with shorter length and slightly higher temperature
        temp = 0.9 + (_retry_count * 0.1)  # Increase temperature on retries
        generated = self.generate_quote(prompt=prompt, max_length=max_tokens, temperature=temp)

        # Try to truncate at a sentence boundary
        for end_char in ['.', '!', '?']:
            if end_char in generated:
                idx = generated.rfind(end_char)
                if idx > len(prompt):
                    generated = generated[:idx + 1]
                    break

        # Check if generated is too similar to original (starts the same way beyond the prompt)
        real_remainder = ' '.join(words[num_prompt_words:]).lower()
        gen_remainder = generated[len(prompt):].strip().lower()

        # If the generated text is nearly identical to the original, retry or fall back to mutation
        if gen_remainder and real_remainder:
            # Check if first few words after prompt are the same
            gen_first_words = gen_remainder.split()[:3]
            real_first_words = real_remainder.split()[:3]
            if gen_first_words == real_first_words:
                if _retry_count < 2:
                    return self.generate_prompted_quote(quote_service, max_tokens, _retry_count + 1)
                else:
                    # Fall back to mutation strategy
                    return self.generate_mutated_quote(quote_service)

        return generated, real_quote

    def generate_fake_quote(self, quote_service):
        """
        Main method for generating fake quotes.
        Randomly chooses between mutation and prompted generation.
        Returns (fake_quote, original_quote) tuple.
        """
        if random.random() < 0.5:
            return self.generate_mutated_quote(quote_service)
        else:
            return self.generate_prompted_quote(quote_service)


_model_service = None


def get_model_service():
    global _model_service
    if _model_service is None:
        _model_service = ModelService()
    return _model_service
