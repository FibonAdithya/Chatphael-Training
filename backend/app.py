import os
from flask import Flask
from flask_cors import CORS

from .config import config
from .models import db


def create_app(config_name=None):
    if config_name is None:
        config_name = os.environ.get('FLASK_ENV', 'development')

    app = Flask(__name__)
    app.config.from_object(config[config_name])

    # Initialize extensions
    db.init_app(app)
    CORS(app, origins=app.config['CORS_ORIGINS'], supports_credentials=True)

    # Register blueprints
    from .routes import game_bp, stats_bp, chatbot_bp
    app.register_blueprint(game_bp, url_prefix='/api/v1/games')
    app.register_blueprint(stats_bp, url_prefix='/api/v1/stats')
    app.register_blueprint(chatbot_bp, url_prefix='/api/v1/chatbot')

    # Create database tables
    with app.app_context():
        db.create_all()

    @app.route('/api/v1/health')
    def health_check():
        return {'status': 'healthy'}

    return app


if __name__ == '__main__':
    app = create_app()
    app.run(debug=True, port=5000)
