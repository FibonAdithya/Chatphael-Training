import json
import random
from datetime import datetime

from ..models import db, GameSession, GameRound, UserStats
from .fake_quote_service import get_fake_quote_service
from .similarity_service import get_similarity_service
from .quote_service import QuoteService
from .nlp_service import NLPService
from ..utils.fuzzy_match import score_quote_completion


class GameService:
    """Service for managing game logic across all three games."""

    def __init__(self):
        self.quote_service = QuoteService()
        self.nlp_service = NLPService()
        self._fake_quote_service = None

    @property
    def fake_quote_service(self):
        if self._fake_quote_service is None:
            similarity_service = get_similarity_service()
            self._fake_quote_service = get_fake_quote_service(self.quote_service, similarity_service)
        return self._fake_quote_service

    # ==================== Real or Fake ====================

    def start_real_or_fake(self, user_id=None, num_rounds=5):
        """Start a new Real or Fake game session."""
        session = GameSession(
            user_id=user_id,
            game_type='real_or_fake',
            max_rounds=num_rounds
        )
        db.session.add(session)
        db.session.commit()

        round_data = self._generate_real_or_fake_round()
        session.current_round_data = json.dumps(round_data)
        db.session.commit()

        return {
            'session_id': session.id,
            'round': {
                'round_number': 1,
                'quote': round_data['quote'],
                'quote_id': round_data['quote_id']
            },
            'total_rounds': num_rounds
        }

    def _generate_real_or_fake_round(self):
        """Generate a round with either a real or fake quote."""
        is_real = random.choice([True, False])

        if is_real:
            quote_data = self.quote_service.get_random_quote()
            return {
                'quote': quote_data['quote'],
                'quote_id': f"real_{quote_data['index']}",
                'is_real': True,
                'quote_index': quote_data['index']
            }
        else:
            fake_quote, original_quote = self.fake_quote_service.generate_fake_quote()
            return {
                'quote': fake_quote,
                'quote_id': f"fake_{random.randint(1000, 9999)}",
                'is_real': False,
                'original_quote': original_quote  # Store the source quote for reveal
            }

    def answer_real_or_fake(self, session_id, answer):
        """Process an answer for Real or Fake game."""
        session = GameSession.query.get(session_id)
        if not session or session.game_type != 'real_or_fake':
            return {'error': 'Invalid session'}
        if session.ended_at:
            return {'error': 'Game session already ended'}

        round_data = json.loads(session.current_round_data)
        is_correct = (answer == 'real') == round_data['is_real']
        score = 10 if is_correct else 0

        # Record the round
        game_round = GameRound(
            session_id=session_id,
            round_number=session.rounds_played + 1,
            quote_used=round_data['quote'],
            user_answer=answer,
            correct_answer='real' if round_data['is_real'] else 'fake',
            is_correct=is_correct,
            score=score
        )
        db.session.add(game_round)

        session.rounds_played += 1
        session.total_score += score

        result = {
            'correct': is_correct,
            'was_real': round_data['is_real'],
            'score': score,
            'total_score': session.total_score,
            'round_number': session.rounds_played
        }

        # If it was a fake quote, include the original quote it was based on
        if not round_data['is_real'] and 'original_quote' in round_data:
            result['original_quote'] = round_data['original_quote']

        # Check if game is over
        if session.rounds_played >= session.max_rounds:
            session.ended_at = datetime.utcnow()
            result['game_over'] = True
            result['final_score'] = session.total_score
            result['leaderboard_check'] = self._check_leaderboard_qualification(
                session.game_type, session.total_score
            )
        else:
            # Generate next round
            next_round = self._generate_real_or_fake_round()
            session.current_round_data = json.dumps(next_round)
            result['next_round'] = {
                'round_number': session.rounds_played + 1,
                'quote': next_round['quote'],
                'quote_id': next_round['quote_id']
            }

        db.session.commit()
        return result

    # ==================== Quote Completion ====================

    def start_quote_completion(self, user_id=None, num_rounds=5):
        """Start a new Quote Completion game session."""
        session = GameSession(
            user_id=user_id,
            game_type='quote_completion',
            max_rounds=num_rounds
        )
        db.session.add(session)
        db.session.commit()

        round_data = self._generate_quote_completion_round()
        session.current_round_data = json.dumps(round_data)
        db.session.commit()

        return {
            'session_id': session.id,
            'round': {
                'round_number': 1,
                'quote_start': round_data['quote_start'],
                'quote_id': round_data['quote_id']
            },
            'total_rounds': num_rounds
        }

    def _generate_quote_completion_round(self):
        """Generate a round for quote completion."""
        quote_data = self.quote_service.get_random_quote()
        first_half, second_half = self.quote_service.split_quote_for_completion(quote_data['quote'])

        return {
            'quote_id': f"comp_{quote_data['index']}",
            'full_quote': quote_data['quote'],
            'quote_start': first_half,
            'quote_ending': second_half,
            'quote_index': quote_data['index']
        }

    def answer_quote_completion(self, session_id, completion):
        """Process an answer for Quote Completion game."""
        session = GameSession.query.get(session_id)
        if not session or session.game_type != 'quote_completion':
            return {'error': 'Invalid session'}
        if session.ended_at:
            return {'error': 'Game session already ended'}

        round_data = json.loads(session.current_round_data)
        scoring = score_quote_completion(completion, round_data['quote_ending'])

        # Record the round
        game_round = GameRound(
            session_id=session_id,
            round_number=session.rounds_played + 1,
            quote_used=round_data['full_quote'],
            user_answer=completion,
            correct_answer=round_data['quote_ending'],
            is_correct=scoring['score'] >= 70,
            score=scoring['score'],
            extra_data=json.dumps(scoring)
        )
        db.session.add(game_round)

        session.rounds_played += 1
        session.total_score += scoring['score']

        result = {
            'score': scoring['score'],
            'similarity_percent': int(scoring['similarity'] * 100),
            'word_overlap_percent': int(scoring['word_overlap'] * 100),
            'original_ending': round_data['quote_ending'],
            'full_quote': round_data['full_quote'],
            'feedback': scoring['feedback'],
            'total_score': session.total_score,
            'round_number': session.rounds_played
        }

        if session.rounds_played >= session.max_rounds:
            session.ended_at = datetime.utcnow()
            result['game_over'] = True
            result['final_score'] = session.total_score
            result['average_score'] = session.total_score / session.rounds_played
            result['leaderboard_check'] = self._check_leaderboard_qualification(
                session.game_type, session.total_score
            )
        else:
            next_round = self._generate_quote_completion_round()
            session.current_round_data = json.dumps(next_round)
            result['next_round'] = {
                'round_number': session.rounds_played + 1,
                'quote_start': next_round['quote_start'],
                'quote_id': next_round['quote_id']
            }

        db.session.commit()
        return result

    # ==================== Mad Libs ====================

    def start_mad_libs(self, user_id=None, num_rounds=5):
        """Start a new Mad Libs game session."""
        session = GameSession(
            user_id=user_id,
            game_type='mad_libs',
            max_rounds=num_rounds
        )
        db.session.add(session)
        db.session.commit()

        round_data = self._generate_mad_libs_round()
        session.current_round_data = json.dumps(round_data)
        db.session.commit()

        return {
            'session_id': session.id,
            'round': {
                'round_number': 1,
                'template': round_data['template'],
                'blanks': round_data['blanks'],
                'quote_id': round_data['quote_id']
            },
            'total_rounds': num_rounds
        }

    def _generate_mad_libs_round(self):
        """Generate a round for Mad Libs."""
        quote_data = self.quote_service.get_quote_suitable_for_madlibs(min_words=5)
        template, blanks_info = self.nlp_service.create_mad_libs_template(
            quote_data['quote'],
            num_blanks=random.randint(2, 3)
        )

        blanks_for_client = [
            {'position': i, 'type': b['type'], 'placeholder': b['placeholder']}
            for i, b in enumerate(blanks_info)
        ]

        return {
            'quote_id': f"madlibs_{quote_data['index']}",
            'original_quote': quote_data['quote'],
            'template': template,
            'blanks': blanks_for_client,
            'blanks_info': blanks_info,
            'quote_index': quote_data['index']
        }

    def answer_mad_libs(self, session_id, answers):
        """Process answers for Mad Libs game."""
        session = GameSession.query.get(session_id)
        if not session or session.game_type != 'mad_libs':
            return {'error': 'Invalid session'}
        if session.ended_at:
            return {'error': 'Game session already ended'}

        round_data = json.loads(session.current_round_data)

        # Fill template with user answers
        filled_quote = self.nlp_service.fill_template(
            round_data['template'],
            round_data['blanks_info'],
            answers
        )

        # Score based on semantic similarity to original words
        score, scoring_details = self._score_mad_libs(answers, round_data['blanks_info'])

        # Record the round
        game_round = GameRound(
            session_id=session_id,
            round_number=session.rounds_played + 1,
            quote_used=round_data['original_quote'],
            user_answer=json.dumps(answers),
            correct_answer=json.dumps([b['original_word'] for b in round_data['blanks_info']]),
            score=score,
            extra_data=json.dumps({'filled_quote': filled_quote, 'scoring_details': scoring_details})
        )
        db.session.add(game_round)

        session.rounds_played += 1
        session.total_score += score

        result = {
            'filled_quote': filled_quote,
            'original_quote': round_data['original_quote'],
            'original_words': [b['original_word'] for b in round_data['blanks_info']],
            'score': score,
            'scoring_details': scoring_details,
            'total_score': session.total_score,
            'round_number': session.rounds_played
        }

        if session.rounds_played >= session.max_rounds:
            session.ended_at = datetime.utcnow()
            result['game_over'] = True
            result['final_score'] = session.total_score
            result['leaderboard_check'] = self._check_leaderboard_qualification(
                session.game_type, session.total_score
            )
        else:
            next_round = self._generate_mad_libs_round()
            session.current_round_data = json.dumps(next_round)
            result['next_round'] = {
                'round_number': session.rounds_played + 1,
                'template': next_round['template'],
                'blanks': next_round['blanks'],
                'quote_id': next_round['quote_id']
            }

        db.session.commit()
        return result

    def _score_mad_libs(self, answers, blanks_info):
        """Score Mad Libs based on semantic similarity to original words."""
        from .similarity_service import get_similarity_service

        if not answers:
            return 0, []

        sim_service = get_similarity_service()
        total = 0
        details = []

        for i, blank in enumerate(blanks_info):
            answer = answers.get(i, answers.get(str(i), '')).strip()
            original = blank['original_word']
            word_type = blank['type']

            if not answer:
                details.append({
                    'word': '',
                    'original': original,
                    'score': 0,
                    'similarity': 0,
                    'breakdown': []
                })
                continue

            score = 5  # Base score for participation
            breakdown = ['base: +5']
            similarity = 0.0

            # Check for exact match
            if answer.lower() == original.lower():
                score += 15
                similarity = 1.0
                breakdown.append('exact match: +15')
            else:
                # Semantic similarity
                similarity = sim_service.word_similarity(answer, original)
                if similarity > 0.7:
                    score += 10
                    breakdown.append(f'very similar: +10')
                elif similarity > 0.4:
                    score += 5
                    breakdown.append(f'related: +5')

            # Word type bonus
            if self._matches_word_type(answer, word_type):
                score += 2
                breakdown.append('correct type: +2')

            total += score
            details.append({
                'word': answer,
                'original': original,
                'score': score,
                'similarity': round(similarity, 2),
                'breakdown': breakdown
            })

        return total, details

    def _matches_word_type(self, word, expected_type):
        """Simple heuristic check if word matches expected type."""
        word = word.lower()

        # Verb indicators
        if expected_type == 'verb':
            if word.endswith(('ing', 'ed', 'ize', 'ify', 'ate')):
                return True

        # Adverb indicators
        if expected_type == 'adverb':
            if word.endswith('ly'):
                return True

        # Adjective indicators
        if expected_type == 'adjective':
            if word.endswith(('ful', 'less', 'ous', 'ive', 'able', 'ible', 'al', 'ish', 'ic')):
                return True

        # Noun indicators
        if expected_type == 'noun':
            if word.endswith(('ness', 'tion', 'sion', 'ment', 'ity', 'ance', 'ence', 'er', 'or')):
                return True

        # Default: give benefit of doubt for short common words
        return len(word) >= 3

    # ==================== Leaderboard ====================

    LEADERBOARD_SIZE = 5

    def _check_leaderboard_qualification(self, game_type, score):
        """Check if a score qualifies for the top 5 leaderboard."""
        from sqlalchemy import desc
        from ..models import LeaderboardEntry

        # Get current top scores
        entries = (
            LeaderboardEntry.query
            .filter_by(game_type=game_type)
            .order_by(desc(LeaderboardEntry.score))
            .limit(self.LEADERBOARD_SIZE)
            .all()
        )

        # If leaderboard isn't full, any score qualifies
        if len(entries) < self.LEADERBOARD_SIZE:
            return {
                'qualifies': True,
                'min_score_to_beat': 0
            }

        min_score = entries[-1].score

        return {
            'qualifies': score > min_score,
            'min_score_to_beat': min_score
        }

    def get_session(self, session_id):
        """Get session details."""
        session = GameSession.query.get(session_id)
        if not session:
            return None
        return session.to_dict()

    def end_session(self, session_id):
        """End a game session early."""
        session = GameSession.query.get(session_id)
        if not session:
            return {'error': 'Session not found'}

        if not session.ended_at:
            session.ended_at = datetime.utcnow()
            self._update_user_stats(session)
            db.session.commit()

        return {
            'session_id': session.id,
            'final_score': session.total_score,
            'rounds_played': session.rounds_played,
            'game_type': session.game_type
        }
