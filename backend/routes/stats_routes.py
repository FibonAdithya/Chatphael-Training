from flask import Blueprint, jsonify, request
from sqlalchemy import desc
from ..models import db, LeaderboardEntry

stats_bp = Blueprint('stats', __name__)

LEADERBOARD_SIZE = 5
VALID_GAME_TYPES = ('real_or_fake', 'quote_completion', 'mad_libs')


def get_min_score_to_beat(game_type):
    """Get the minimum score needed to make the leaderboard."""
    entries = (
        LeaderboardEntry.query
        .filter_by(game_type=game_type)
        .order_by(desc(LeaderboardEntry.score))
        .limit(LEADERBOARD_SIZE)
        .all()
    )
    if len(entries) < LEADERBOARD_SIZE:
        return 0  # Leaderboard not full, any score qualifies
    return entries[-1].score


@stats_bp.route('/leaderboard/<game_type>', methods=['GET'])
def get_leaderboard(game_type):
    """Get the top 5 scores for a game type."""
    if game_type not in VALID_GAME_TYPES:
        return jsonify({'error': f'Invalid game type. Must be one of: {VALID_GAME_TYPES}'}), 400

    entries = (
        LeaderboardEntry.query
        .filter_by(game_type=game_type)
        .order_by(desc(LeaderboardEntry.score))
        .limit(LEADERBOARD_SIZE)
        .all()
    )

    leaderboard = []
    for rank, entry in enumerate(entries, 1):
        leaderboard.append({
            'rank': rank,
            'name': entry.name,
            'score': entry.score,
            'achieved_at': entry.achieved_at.isoformat()
        })

    min_score_to_beat = entries[-1].score if len(entries) == LEADERBOARD_SIZE else 0

    return jsonify({
        'game_type': game_type,
        'leaderboard': leaderboard,
        'min_score_to_beat': min_score_to_beat,
        'leaderboard_size': LEADERBOARD_SIZE
    })


@stats_bp.route('/leaderboard/<game_type>/check', methods=['POST'])
def check_leaderboard_qualification(game_type):
    """Check if a score qualifies for the leaderboard."""
    if game_type not in VALID_GAME_TYPES:
        return jsonify({'error': f'Invalid game type'}), 400

    data = request.get_json()
    score = data.get('score')

    if score is None:
        return jsonify({'error': 'score required'}), 400

    min_score = get_min_score_to_beat(game_type)
    qualifies = score > min_score

    return jsonify({
        'qualifies': qualifies,
        'min_score_to_beat': min_score,
        'score': score
    })


@stats_bp.route('/leaderboard/<game_type>/submit', methods=['POST'])
def submit_leaderboard_score(game_type):
    """Submit a score to the leaderboard with a name."""
    if game_type not in VALID_GAME_TYPES:
        return jsonify({'error': f'Invalid game type'}), 400

    data = request.get_json()
    name = data.get('name', '').strip()
    score = data.get('score')

    if not name:
        return jsonify({'error': 'name required'}), 400
    if len(name) > 50:
        return jsonify({'error': 'name too long (max 50 characters)'}), 400
    if score is None:
        return jsonify({'error': 'score required'}), 400

    min_score = get_min_score_to_beat(game_type)

    if score <= min_score:
        return jsonify({'error': 'Score does not qualify for leaderboard'}), 400

    # Add the new entry
    entry = LeaderboardEntry(
        game_type=game_type,
        name=name,
        score=score
    )
    db.session.add(entry)

    # Remove lowest score if we exceed the limit
    entries = (
        LeaderboardEntry.query
        .filter_by(game_type=game_type)
        .order_by(desc(LeaderboardEntry.score))
        .all()
    )

    if len(entries) >= LEADERBOARD_SIZE:
        # Keep only top 5 (including the new one we just added)
        entries_to_keep = sorted(entries, key=lambda x: x.score, reverse=True)[:LEADERBOARD_SIZE]
        entries_to_remove = [e for e in entries if e not in entries_to_keep]
        for e in entries_to_remove:
            db.session.delete(e)

    db.session.commit()

    # Get updated leaderboard to find position
    updated_entries = (
        LeaderboardEntry.query
        .filter_by(game_type=game_type)
        .order_by(desc(LeaderboardEntry.score))
        .limit(LEADERBOARD_SIZE)
        .all()
    )

    position = next((i + 1 for i, e in enumerate(updated_entries) if e.id == entry.id), None)

    return jsonify({
        'success': True,
        'position': position,
        'entry': entry.to_dict()
    })
