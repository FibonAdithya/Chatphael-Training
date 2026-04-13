from flask import Blueprint, request, jsonify
from ..services.quote_service import QuoteService
from ..services.similarity_service import get_similarity_service
from ..services.chatbot_service import get_chatbot_service

chatbot_bp = Blueprint('chatbot', __name__)

# Lazy initialization
_chatbot_service = None


def get_service():
    """Get or create the chatbot service."""
    global _chatbot_service
    if _chatbot_service is None:
        quote_service = QuoteService()
        similarity_service = get_similarity_service()
        _chatbot_service = get_chatbot_service(quote_service, similarity_service)
    return _chatbot_service


@chatbot_bp.route('/chat', methods=['POST'])
def chat():
    """Send a message to the chatbot and get a response."""
    data = request.get_json()

    if not data:
        return jsonify({'error': 'Request body required'}), 400

    message = data.get('message', '').strip()

    if not message:
        return jsonify({'error': 'message required'}), 400

    if len(message) > 500:
        return jsonify({'error': 'message too long (max 500 characters)'}), 400

    service = get_service()
    result = service.generate_response(message)

    return jsonify({
        'response': result['response'],
        'similar_quotes': result['similar_quotes'],
        'method': result['method']
    })


@chatbot_bp.route('/chat/random', methods=['GET'])
def random_quote():
    """Get a random quote (for unprompted chatbot responses)."""
    service = get_service()
    quote = service.get_random_quote()

    return jsonify({
        'response': quote
    })
