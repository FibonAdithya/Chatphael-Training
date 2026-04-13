import { useState, useRef, useEffect } from 'react';
import { Link } from 'react-router-dom';
import { api } from '../services/api';
import type { ChatMessage } from '../types/game';

export default function Chatbot() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [showSimilar, setShowSimilar] = useState<string | null>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  // Send initial greeting
  useEffect(() => {
    const sendGreeting = async () => {
      try {
        const response = await api.getRandomQuote();
        setMessages([
          {
            id: '0',
            role: 'bot',
            content: response.response,
            timestamp: new Date(),
          },
        ]);
      } catch (error) {
        console.error('Failed to get initial quote:', error);
      }
    };
    sendGreeting();
  }, []);

  const sendMessage = async () => {
    if (!input.trim() || loading) return;

    const userMessage: ChatMessage = {
      id: Date.now().toString(),
      role: 'user',
      content: input.trim(),
      timestamp: new Date(),
    };

    setMessages((prev) => [...prev, userMessage]);
    setInput('');
    setLoading(true);

    try {
      const response = await api.sendChatMessage(userMessage.content);

      const botMessage: ChatMessage = {
        id: (Date.now() + 1).toString(),
        role: 'bot',
        content: response.response,
        timestamp: new Date(),
        similarQuotes: response.similar_quotes,
        method: response.method,
      };

      setMessages((prev) => [...prev, botMessage]);
    } catch (error) {
      console.error('Failed to send message:', error);
      const errorMessage: ChatMessage = {
        id: (Date.now() + 1).toString(),
        role: 'bot',
        content: "I can't think of anything right now...",
        timestamp: new Date(),
      };
      setMessages((prev) => [...prev, errorMessage]);
    }

    setLoading(false);
  };

  const handleKeyPress = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  };

  return (
    <div className="min-h-screen bg-gray-900 text-white flex flex-col">
      {/* Header */}
      <div className="bg-gray-800 border-b border-gray-700 px-4 py-4">
        <div className="container mx-auto flex items-center justify-between">
          <Link to="/" className="text-gray-400 hover:text-white">
            &larr; Back
          </Link>
          <h1 className="text-xl font-bold text-orange-400">Chat with Raphael</h1>
          <div className="w-16"></div>
        </div>
      </div>

      {/* Chat Messages */}
      <div className="flex-1 overflow-y-auto p-4">
        <div className="container mx-auto max-w-2xl space-y-4">
          {messages.map((message) => (
            <div
              key={message.id}
              className={`flex ${message.role === 'user' ? 'justify-end' : 'justify-start'}`}
            >
              <div
                className={`max-w-[80%] rounded-2xl px-4 py-3 ${
                  message.role === 'user'
                    ? 'bg-orange-600 text-white'
                    : 'bg-gray-800 text-gray-100'
                }`}
              >
                <p className="whitespace-pre-wrap">{message.content}</p>

                {/* Show method badge for bot messages */}
                {message.role === 'bot' && message.method && (
                  <div className="mt-2 flex items-center gap-2">
                    <span className="text-xs px-2 py-0.5 rounded bg-gray-700 text-gray-400">
                      {message.method === 'direct_match' && 'exact match'}
                      {message.method === 'mashup' && 'mashup'}
                      {message.method === 'transform' && 'transformed'}
                      {message.method === 'fallback' && 'random'}
                    </span>

                    {message.similarQuotes && message.similarQuotes.length > 0 && (
                      <button
                        onClick={() =>
                          setShowSimilar(showSimilar === message.id ? null : message.id)
                        }
                        className="text-xs text-orange-400 hover:text-orange-300"
                      >
                        {showSimilar === message.id ? 'hide sources' : 'show sources'}
                      </button>
                    )}
                  </div>
                )}

                {/* Similar quotes dropdown */}
                {showSimilar === message.id && message.similarQuotes && (
                  <div className="mt-3 pt-3 border-t border-gray-700">
                    <p className="text-xs text-gray-500 mb-2">Inspired by:</p>
                    <ul className="space-y-1">
                      {message.similarQuotes.map((quote, idx) => (
                        <li key={idx} className="text-xs text-gray-400 italic">
                          "{quote.length > 80 ? quote.slice(0, 80) + '...' : quote}"
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            </div>
          ))}

          {loading && (
            <div className="flex justify-start">
              <div className="bg-gray-800 rounded-2xl px-4 py-3">
                <div className="flex space-x-2">
                  <div className="w-2 h-2 bg-gray-500 rounded-full animate-bounce"></div>
                  <div
                    className="w-2 h-2 bg-gray-500 rounded-full animate-bounce"
                    style={{ animationDelay: '0.1s' }}
                  ></div>
                  <div
                    className="w-2 h-2 bg-gray-500 rounded-full animate-bounce"
                    style={{ animationDelay: '0.2s' }}
                  ></div>
                </div>
              </div>
            </div>
          )}

          <div ref={messagesEndRef} />
        </div>
      </div>

      {/* Input Area */}
      <div className="bg-gray-800 border-t border-gray-700 p-4">
        <div className="container mx-auto max-w-2xl">
          <div className="flex gap-3">
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyPress={handleKeyPress}
              placeholder="Say something..."
              disabled={loading}
              className="flex-1 bg-gray-700 border border-gray-600 rounded-full px-5 py-3 focus:outline-none focus:border-orange-500 disabled:opacity-50"
            />
            <button
              onClick={sendMessage}
              disabled={loading || !input.trim()}
              className="bg-orange-600 hover:bg-orange-700 disabled:opacity-50 disabled:hover:bg-orange-600 px-6 py-3 rounded-full font-semibold transition-colors"
            >
              Send
            </button>
          </div>
          <p className="text-xs text-gray-500 mt-2 text-center">
            Responses are generated from real quotes using semantic matching
          </p>
        </div>
      </div>
    </div>
  );
}
