from difflib import SequenceMatcher
import re


def normalize_text(text: str) -> str:
    """Normalize text for comparison."""
    text = text.lower()
    text = ' '.join(text.split())
    text = re.sub(r'[^\w\s]', '', text)
    return text


def calculate_similarity(user_answer: str, correct_answer: str) -> float:
    """
    Calculate similarity score between user answer and correct answer.
    Returns a float between 0.0 and 1.0.
    """
    norm_user = normalize_text(user_answer)
    norm_correct = normalize_text(correct_answer)

    if not norm_user or not norm_correct:
        return 0.0

    return SequenceMatcher(None, norm_user, norm_correct).ratio()


def calculate_word_overlap(user_answer: str, correct_answer: str) -> float:
    """Calculate word-level overlap score."""
    user_words = set(normalize_text(user_answer).split())
    correct_words = set(normalize_text(correct_answer).split())

    if not correct_words:
        return 0.0

    overlap = len(user_words & correct_words)
    return overlap / len(correct_words)


def score_quote_completion(user_answer: str, correct_answer: str) -> dict:
    """
    Score a quote completion answer.

    Returns dict with:
        - similarity: float 0-1 (SequenceMatcher ratio)
        - word_overlap: float 0-1 (percentage of correct words matched)
        - score: int 0-100 (weighted combination)
        - feedback: str (human-readable feedback)
    """
    similarity = calculate_similarity(user_answer, correct_answer)
    word_overlap = calculate_word_overlap(user_answer, correct_answer)

    # Weighted score: 70% similarity, 30% word overlap
    combined = (similarity * 0.7) + (word_overlap * 0.3)
    score = int(combined * 100)

    # Generate feedback
    if score >= 90:
        feedback = "Amazing! Nearly perfect match!"
    elif score >= 70:
        feedback = "Great job! Very close to the original."
    elif score >= 50:
        feedback = "Good effort! You captured some key elements."
    elif score >= 30:
        feedback = "Nice try! The original was quite different."
    else:
        feedback = "Interesting interpretation! The original was very different."

    return {
        'similarity': round(similarity, 3),
        'word_overlap': round(word_overlap, 3),
        'score': score,
        'feedback': feedback
    }
