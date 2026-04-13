from datetime import datetime
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


class User(db.Model):
    __tablename__ = 'users'

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    sessions = db.relationship('GameSession', backref='user', lazy='dynamic')
    stats = db.relationship('UserStats', backref='user', lazy='dynamic')

    def to_dict(self):
        return {
            'id': self.id,
            'username': self.username,
            'created_at': self.created_at.isoformat()
        }


class GameSession(db.Model):
    __tablename__ = 'game_sessions'

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    game_type = db.Column(db.String(20), nullable=False)
    started_at = db.Column(db.DateTime, default=datetime.utcnow)
    ended_at = db.Column(db.DateTime)
    total_score = db.Column(db.Integer, default=0)
    rounds_played = db.Column(db.Integer, default=0)
    max_rounds = db.Column(db.Integer, default=5)
    current_round_data = db.Column(db.Text)  # JSON string for current round state

    rounds = db.relationship('GameRound', backref='session', lazy='dynamic')

    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'game_type': self.game_type,
            'started_at': self.started_at.isoformat(),
            'ended_at': self.ended_at.isoformat() if self.ended_at else None,
            'total_score': self.total_score,
            'rounds_played': self.rounds_played,
            'max_rounds': self.max_rounds
        }


class GameRound(db.Model):
    __tablename__ = 'game_rounds'

    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(db.Integer, db.ForeignKey('game_sessions.id'), nullable=False)
    round_number = db.Column(db.Integer, nullable=False)
    quote_used = db.Column(db.Text, nullable=False)
    user_answer = db.Column(db.Text)
    correct_answer = db.Column(db.Text)
    is_correct = db.Column(db.Boolean)
    score = db.Column(db.Integer, default=0)
    extra_data = db.Column(db.Text)  # JSON for game-specific data
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self):
        return {
            'id': self.id,
            'session_id': self.session_id,
            'round_number': self.round_number,
            'quote_used': self.quote_used,
            'user_answer': self.user_answer,
            'correct_answer': self.correct_answer,
            'is_correct': self.is_correct,
            'score': self.score
        }


class UserStats(db.Model):
    __tablename__ = 'user_stats'

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    game_type = db.Column(db.String(20), nullable=False)
    total_games = db.Column(db.Integer, default=0)
    total_rounds = db.Column(db.Integer, default=0)
    total_score = db.Column(db.Integer, default=0)
    best_score = db.Column(db.Integer, default=0)
    average_score = db.Column(db.Float, default=0.0)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    __table_args__ = (db.UniqueConstraint('user_id', 'game_type'),)

    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'game_type': self.game_type,
            'total_games': self.total_games,
            'total_rounds': self.total_rounds,
            'total_score': self.total_score,
            'best_score': self.best_score,
            'average_score': round(self.average_score, 2)
        }


class LeaderboardEntry(db.Model):
    """Simple leaderboard - just stores top 5 scores per game. No user tracking."""
    __tablename__ = 'leaderboard'

    id = db.Column(db.Integer, primary_key=True)
    game_type = db.Column(db.String(20), nullable=False)
    name = db.Column(db.String(50), nullable=False)
    score = db.Column(db.Integer, nullable=False)
    achieved_at = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self):
        return {
            'id': self.id,
            'game_type': self.game_type,
            'name': self.name,
            'score': self.score,
            'achieved_at': self.achieved_at.isoformat()
        }
