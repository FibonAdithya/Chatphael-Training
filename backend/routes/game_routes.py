from flask import Blueprint, request, jsonify, session
from ..services.game_service import GameService
from ..models import db, User

game_bp = Blueprint('games', __name__)
game_service = GameService()


def get_or_create_user(username=None):
    """Get current user from session or create anonymous one."""
    user_id = session.get('user_id')
    if user_id:
        user = User.query.get(user_id)
        if user:
            return user

    if username:
        user = User.query.filter_by(username=username).first()
        if user:
            session['user_id'] = user.id
            return user

        user = User(username=username)
        db.session.add(user)
        db.session.commit()
        session['user_id'] = user.id
        return user

    return None


# ==================== Auth ====================

@game_bp.route('/auth/register', methods=['POST'])
def register():
    data = request.get_json()
    username = data.get('username', '').strip()

    if not username or len(username) < 2:
        return jsonify({'error': 'Username must be at least 2 characters'}), 400

    if len(username) > 50:
        return jsonify({'error': 'Username must be 50 characters or less'}), 400

    existing = User.query.filter_by(username=username).first()
    if existing:
        return jsonify({'error': 'Username already taken'}), 400

    user = User(username=username)
    db.session.add(user)
    db.session.commit()

    session['user_id'] = user.id
    return jsonify(user.to_dict())


@game_bp.route('/auth/login', methods=['POST'])
def login():
    data = request.get_json()
    username = data.get('username', '').strip()

    if not username:
        return jsonify({'error': 'Username required'}), 400

    user = User.query.filter_by(username=username).first()
    if not user:
        # Auto-create user for simplicity
        user = User(username=username)
        db.session.add(user)
        db.session.commit()

    session['user_id'] = user.id
    return jsonify(user.to_dict())


@game_bp.route('/auth/me', methods=['GET'])
def get_current_user():
    user_id = session.get('user_id')
    if not user_id:
        return jsonify({'user': None})

    user = User.query.get(user_id)
    if not user:
        return jsonify({'user': None})

    return jsonify({'user': user.to_dict()})


@game_bp.route('/auth/logout', methods=['POST'])
def logout():
    session.pop('user_id', None)
    return jsonify({'success': True})


# ==================== Real or Fake ====================

@game_bp.route('/real-or-fake/start', methods=['POST'])
def start_real_or_fake():
    data = request.get_json() or {}
    num_rounds = min(data.get('rounds', 5), 20)
    user_id = session.get('user_id')

    result = game_service.start_real_or_fake(user_id=user_id, num_rounds=num_rounds)
    return jsonify(result)


@game_bp.route('/real-or-fake/answer', methods=['POST'])
def answer_real_or_fake():
    data = request.get_json()

    session_id = data.get('session_id')
    answer = data.get('answer')

    if not session_id:
        return jsonify({'error': 'session_id required'}), 400
    if answer not in ('real', 'fake'):
        return jsonify({'error': 'answer must be "real" or "fake"'}), 400

    result = game_service.answer_real_or_fake(session_id, answer)
    if 'error' in result:
        return jsonify(result), 400

    return jsonify(result)


# ==================== Quote Completion ====================

@game_bp.route('/quote-completion/start', methods=['POST'])
def start_quote_completion():
    data = request.get_json() or {}
    num_rounds = min(data.get('rounds', 5), 20)
    user_id = session.get('user_id')

    result = game_service.start_quote_completion(user_id=user_id, num_rounds=num_rounds)
    return jsonify(result)


@game_bp.route('/quote-completion/answer', methods=['POST'])
def answer_quote_completion():
    data = request.get_json()

    session_id = data.get('session_id')
    completion = data.get('completion', '')

    if not session_id:
        return jsonify({'error': 'session_id required'}), 400
    if not completion.strip():
        return jsonify({'error': 'completion required'}), 400

    result = game_service.answer_quote_completion(session_id, completion)
    if 'error' in result:
        return jsonify(result), 400

    return jsonify(result)


# ==================== Mad Libs ====================

@game_bp.route('/mad-libs/start', methods=['POST'])
def start_mad_libs():
    data = request.get_json() or {}
    num_rounds = min(data.get('rounds', 5), 20)
    user_id = session.get('user_id')

    result = game_service.start_mad_libs(user_id=user_id, num_rounds=num_rounds)
    return jsonify(result)


@game_bp.route('/mad-libs/answer', methods=['POST'])
def answer_mad_libs():
    data = request.get_json()

    session_id = data.get('session_id')
    answers = data.get('answers', {})

    if not session_id:
        return jsonify({'error': 'session_id required'}), 400

    # Convert string keys to int
    answers = {int(k): v for k, v in answers.items()}

    result = game_service.answer_mad_libs(session_id, answers)
    if 'error' in result:
        return jsonify(result), 400

    return jsonify(result)


# ==================== Session Management ====================

@game_bp.route('/session/<int:session_id>', methods=['GET'])
def get_session(session_id):
    result = game_service.get_session(session_id)
    if not result:
        return jsonify({'error': 'Session not found'}), 404
    return jsonify(result)


@game_bp.route('/session/<int:session_id>/end', methods=['POST'])
def end_session(session_id):
    result = game_service.end_session(session_id)
    if 'error' in result:
        return jsonify(result), 400
    return jsonify(result)
