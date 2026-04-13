import { useState } from 'react';
import { Link } from 'react-router-dom';
import { api } from '../services/api';
import type { RealOrFakeRound, RealOrFakeAnswerResponse } from '../types/game';

type GameState = 'idle' | 'playing' | 'feedback' | 'finished';

export default function RealOrFake() {
  const [gameState, setGameState] = useState<GameState>('idle');
  const [sessionId, setSessionId] = useState<number | null>(null);
  const [currentRound, setCurrentRound] = useState<RealOrFakeRound | null>(null);
  const [totalRounds, setTotalRounds] = useState(5);
  const [totalScore, setTotalScore] = useState(0);
  const [lastResult, setLastResult] = useState<RealOrFakeAnswerResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [showNameInput, setShowNameInput] = useState(false);
  const [playerName, setPlayerName] = useState('');
  const [leaderboardPosition, setLeaderboardPosition] = useState<number | null>(null);
  const [submittingScore, setSubmittingScore] = useState(false);

  const startGame = async () => {
    setLoading(true);
    try {
      const response = await api.startRealOrFake(5);
      setSessionId(response.session_id);
      setCurrentRound(response.round);
      setTotalRounds(response.total_rounds);
      setTotalScore(0);
      setGameState('playing');
    } catch (error) {
      console.error('Failed to start game:', error);
    }
    setLoading(false);
  };

  const submitAnswer = async (answer: 'real' | 'fake') => {
    if (!sessionId) return;

    setLoading(true);
    try {
      const response = await api.answerRealOrFake(sessionId, answer);
      setLastResult(response);
      setTotalScore(response.total_score);
      setGameState('feedback');

      if (response.game_over) {
        setTimeout(() => setGameState('finished'), 2000);
      }
    } catch (error) {
      console.error('Failed to submit answer:', error);
    }
    setLoading(false);
  };

  const continueGame = () => {
    if (lastResult?.next_round) {
      setCurrentRound(lastResult.next_round);
      setGameState('playing');
    }
  };

  const resetGame = () => {
    setGameState('idle');
    setSessionId(null);
    setCurrentRound(null);
    setTotalScore(0);
    setLastResult(null);
    setShowNameInput(false);
    setPlayerName('');
    setLeaderboardPosition(null);
  };

  const submitToLeaderboard = async () => {
    if (!playerName.trim() || !lastResult?.final_score) return;

    setSubmittingScore(true);
    try {
      const response = await api.submitLeaderboardScore(
        'real_or_fake',
        playerName.trim(),
        lastResult.final_score
      );
      setLeaderboardPosition(response.position);
      setShowNameInput(false);
    } catch (error) {
      console.error('Failed to submit score:', error);
    }
    setSubmittingScore(false);
  };

  return (
    <div className="min-h-screen bg-gray-900 text-white">
      <div className="container mx-auto px-4 py-8">
        <Link to="/" className="text-gray-400 hover:text-white mb-8 inline-block">
          &larr; Back to Games
        </Link>

        <h1 className="text-4xl font-bold text-center mb-8 text-purple-400">
          Real or Fake?
        </h1>

        {gameState === 'idle' && (
          <div className="max-w-xl mx-auto text-center">
            <p className="text-xl text-gray-300 mb-8">
              Can you tell the difference between real friend quotes and AI-generated ones?
            </p>
            <button
              onClick={startGame}
              disabled={loading}
              className="bg-purple-600 hover:bg-purple-700 disabled:opacity-50 px-8 py-4 rounded-lg text-xl font-semibold transition-colors"
            >
              {loading ? 'Starting...' : 'Start Game'}
            </button>
          </div>
        )}

        {(gameState === 'playing' || gameState === 'feedback') && currentRound && (
          <div className="max-w-2xl mx-auto">
            <div className="flex justify-between items-center mb-8">
              <span className="text-gray-400">
                Round {currentRound.round_number} / {totalRounds}
              </span>
              <span className="text-xl font-bold text-purple-400">
                Score: {totalScore}
              </span>
            </div>

            <div className="bg-gray-800 rounded-xl p-8 mb-8">
              <p className="text-2xl italic text-center leading-relaxed">
                "{currentRound.quote}"
              </p>
            </div>

            {gameState === 'playing' && (
              <div className="flex gap-4 justify-center">
                <button
                  onClick={() => submitAnswer('real')}
                  disabled={loading}
                  className="bg-green-600 hover:bg-green-700 disabled:opacity-50 px-12 py-4 rounded-lg text-xl font-semibold transition-colors"
                >
                  Real
                </button>
                <button
                  onClick={() => submitAnswer('fake')}
                  disabled={loading}
                  className="bg-red-600 hover:bg-red-700 disabled:opacity-50 px-12 py-4 rounded-lg text-xl font-semibold transition-colors"
                >
                  Fake
                </button>
              </div>
            )}

            {gameState === 'feedback' && lastResult && (
              <div className="text-center">
                <div
                  className={`text-3xl font-bold mb-4 ${
                    lastResult.correct ? 'text-green-400' : 'text-red-400'
                  }`}
                >
                  {lastResult.correct ? 'Correct!' : 'Wrong!'}
                </div>
                <p className="text-xl text-gray-300 mb-6">
                  This quote was{' '}
                  <span className="font-bold">
                    {lastResult.was_real ? 'REAL' : 'AI-GENERATED'}
                  </span>
                </p>
                {!lastResult.was_real && lastResult.original_quote && (
                  <div className="bg-gray-800/50 rounded-lg p-4 mb-6 text-left max-w-xl mx-auto">
                    <p className="text-sm uppercase text-gray-500 mb-2">Based on the real quote:</p>
                    <p className="text-lg italic text-gray-300">"{lastResult.original_quote}"</p>
                  </div>
                )}
                {lastResult.next_round && (
                  <button
                    onClick={continueGame}
                    className="bg-purple-600 hover:bg-purple-700 px-8 py-3 rounded-lg font-semibold transition-colors"
                  >
                    Next Quote
                  </button>
                )}
              </div>
            )}
          </div>
        )}

        {gameState === 'finished' && (
          <div className="max-w-xl mx-auto text-center">
            <h2 className="text-3xl font-bold mb-4">Game Over!</h2>
            <p className="text-6xl font-bold text-purple-400 mb-4">
              {totalScore} points
            </p>

            {/* Leaderboard notification */}
            {leaderboardPosition && (
              <div className="bg-yellow-500/20 border border-yellow-500 rounded-xl p-4 mb-6">
                <div className="text-2xl mb-2">
                  {leaderboardPosition === 1 ? '🏆' :
                   leaderboardPosition === 2 ? '🥈' :
                   leaderboardPosition === 3 ? '🥉' : '🎉'}
                </div>
                <p className="text-yellow-400 font-bold text-xl">
                  #{leaderboardPosition} on the Leaderboard!
                </p>
              </div>
            )}

            {/* Name input for leaderboard */}
            {showNameInput && !leaderboardPosition && (
              <div className="bg-purple-500/20 border border-purple-500 rounded-xl p-6 mb-6">
                <p className="text-purple-400 font-bold text-xl mb-4">
                  You made the Top 5!
                </p>
                <p className="text-gray-300 mb-4">Enter your name for the leaderboard:</p>
                <input
                  type="text"
                  value={playerName}
                  onChange={(e) => setPlayerName(e.target.value)}
                  placeholder="Your name"
                  maxLength={50}
                  className="w-full bg-gray-800 border border-gray-600 rounded-lg px-4 py-3 mb-4 text-center text-xl focus:border-purple-500 focus:outline-none"
                  onKeyDown={(e) => e.key === 'Enter' && submitToLeaderboard()}
                />
                <div className="flex gap-3 justify-center">
                  <button
                    onClick={submitToLeaderboard}
                    disabled={!playerName.trim() || submittingScore}
                    className="bg-purple-600 hover:bg-purple-700 disabled:opacity-50 px-6 py-2 rounded-lg font-semibold transition-colors"
                  >
                    {submittingScore ? 'Submitting...' : 'Submit'}
                  </button>
                  <button
                    onClick={() => setShowNameInput(false)}
                    className="bg-gray-700 hover:bg-gray-600 px-6 py-2 rounded-lg font-semibold transition-colors"
                  >
                    Skip
                  </button>
                </div>
              </div>
            )}

            {/* Qualify prompt */}
            {lastResult?.leaderboard_check?.qualifies && !showNameInput && !leaderboardPosition && (
              <button
                onClick={() => setShowNameInput(true)}
                className="bg-yellow-600 hover:bg-yellow-700 px-6 py-3 rounded-lg font-semibold mb-6 transition-colors"
              >
                Add Your Name to Leaderboard!
              </button>
            )}

            {/* Score needed info */}
            {!lastResult?.leaderboard_check?.qualifies && lastResult?.leaderboard_check?.min_score_to_beat && (
              <p className="text-gray-400 text-sm mb-6">
                Score {lastResult.leaderboard_check.min_score_to_beat + 1}+ to make the leaderboard
              </p>
            )}

            <p className="text-xl text-gray-300 mb-8">
              You got {totalScore / 10} out of {totalRounds} correct!
            </p>
            <div className="flex gap-4 justify-center">
              <button
                onClick={resetGame}
                className="bg-purple-600 hover:bg-purple-700 px-8 py-4 rounded-lg text-xl font-semibold transition-colors"
              >
                Play Again
              </button>
              <Link
                to="/leaderboard"
                className="bg-gray-700 hover:bg-gray-600 px-8 py-4 rounded-lg text-xl font-semibold transition-colors"
              >
                Leaderboard
              </Link>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
