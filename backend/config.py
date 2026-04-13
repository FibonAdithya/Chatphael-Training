import os
from pathlib import Path


class Config:
    BASE_DIR = Path(__file__).parent.parent

    # Flask
    SECRET_KEY = os.environ.get('SECRET_KEY', 'dev-secret-key-change-in-production')

    # Database
    SQLALCHEMY_DATABASE_URI = os.environ.get(
        'DATABASE_URL',
        f'sqlite:///{BASE_DIR / "backend" / "database.db"}'
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # Model paths
    MODEL_PATH = BASE_DIR / 'friend_quotes_model'
    QUOTES_FILE = BASE_DIR / 'quotes.txt'

    # Game settings
    DEFAULT_ROUNDS = 5
    MAX_ROUNDS = 20

    # CORS
    CORS_ORIGINS = ['http://localhost:5173', 'http://localhost:3000']


class DevelopmentConfig(Config):
    DEBUG = True


class ProductionConfig(Config):
    DEBUG = False


config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'default': DevelopmentConfig
}
