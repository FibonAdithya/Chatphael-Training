import { useState, type ReactNode } from 'react';
import { Link } from 'react-router-dom';
import { api } from '../services/api';
import type { MadLibsRound, MadLibsAnswerResponse, MadLibsBlank } from '../types/game';

type GameState = 'idle' | 'playing' | 'feedback' | 'finished';

export default function MadLibs() {
  const [gameState, setGameState] = useState<GameState>('idle');
  const [sessionId, setSessionId] = useState<number | null>(null);
  const [currentRound, setCurrentRound] = useState<MadLibsRound | null>(null);
  const [totalRounds, setTotalRounds] = useState(5);
  const [totalScore, setTotalScore] = useState(0);
  const [answers, setAnswers] = useState<Record<number, string>>({});
  const [lastResult, setLastResult] = useState<MadLibsAnswerResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [showNameInput, setShowNameInput] = useState(false);
  const [playerName, setPlayerName] = useState('');
  const [leaderboardPosition, setLeaderboardPosition] = useState<number | null>(null);
  const [submittingScore, setSubmittingScore] = useState(false);

  const startGame = async () => {
    setLoading(true);
    try {
      const response = await api.startMadLibs(5);
      setSessionId(response.session_id);
      setCurrentRound(response.round);
      setTotalRounds(response.total_rounds);
      setTotalScore(0);
      setAnswers({});
      setGameState('playing');
    } catch (error) {
      console.error('Failed to start game:', error);
    }
    setLoading(false);
  };

  const updateAnswer = (position: number, value: string) => {
    setAnswers((prev) => ({ ...prev, [position]: value }));
  };

  const submitAnswers = async () => {
    if (!sessionId) return;

    setLoading(true);
    try {
      const response = await api.answerMadLibs(sessionId, answers);
      setLastResult(response);
      setTotalScore(response.total_score);
      setGameState('feedback');
    } catch (error) {
      console.error('Failed to submit answers:', error);
    }
    setLoading(false);
  };

  const continueGame = () => {
    if (lastResult?.next_round) {
      setCurrentRound(lastResult.next_round);
      setAnswers({});
      setGameState('playing');
    } else if (lastResult?.game_over) {
      setGameState('finished');
    }
  };

  const resetGame = () => {
    setGameState('idle');
    setSessionId(null);
    setCurrentRound(null);
    setTotalScore(0);
    setAnswers({});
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
        'mad_libs',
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

  const renderTemplate = (template: string, blanks: MadLibsBlank[]) => {
    let result = template;
    const parts: ReactNode[] = [];

    blanks.forEach((blank, i) => {
      const placeholder = blank.placeholder;
      const index = result.indexOf(placeholder);
      if (index !== -1) {
        parts.push(result.substring(0, index));
        parts.push(
          <input
            key={i}
            type="text"
            value={answers[blank.position] || ''}
            onChange={(e) => updateAnswer(blank.position, e.target.value)}
            placeholder={blank.type}
            className="bg-gray-700 border-b-2 border-green-500 px-2 py-1 mx-1 w-32 text-center focus:outline-none focus:border-green-300"
          />
        );
        result = result.substring(index + placeholder.length);
      }
    });
    parts.push(result);

    return parts;
  };

  const allBlanksFileld = currentRound?.blanks.every(
    (blank) => answers[blank.position]?.trim()
  );

  return (
    <div className="min-h-screen bg-gray-900 text-white">
      <div className="container mx-auto px-4 py-8">
        <Link to="/" className="text-gray-400 hover:text-white mb-8 inline-block">
          &larr; Back to Games
        </Link>

        <h1 className="text-4xl font-bold text-center mb-8 text-green-400">
          Mad Libs
        </h1>

        {gameState === 'idle' && (
          <div className="max-w-xl mx-auto text-center">
            <p className="text-xl text-gray-300 mb-8">
              Fill in the blanks to create your own chaotic quote masterpieces!
            </p>
            <button
              onClick={startGame}
              disabled={loading}
              className="bg-green-600 hover:bg-green-700 disabled:opacity-50 px-8 py-4 rounded-lg text-xl font-semibold transition-colors"
            >
              {loading ? 'Starting...' : 'Start Game'}
            </button>
          </div>
        )}

        {gameState === 'playing' && currentRound && (
          <div className="max-w-2xl mx-auto">
            <div className="flex justify-between items-center mb-8">
              <span className="text-gray-400">
                Round {currentRound.round_number} / {totalRounds}
              </span>
              <span className="text-xl font-bold text-green-400">
                Score: {totalScore}
              </span>
            </div>

            <div className="bg-gray-800 rounded-xl p-8 mb-6">
              <p className="text-xl leading-loose">
                "{renderTemplate(currentRound.template, currentRound.blanks)}"
              </p>
            </div>

            <div className="bg-gray-800/50 rounded-lg p-4 mb-6">
              <h3 className="text-sm uppercase text-gray-500 mb-3">Fill in:</h3>
              <div className="flex flex-wrap gap-4">
                {currentRound.blanks.map((blank) => (
                  <div key={blank.position} className="flex flex-col">
                    <label className="text-xs uppercase text-gray-500 mb-1">
                      {blank.type}
                    </label>
                    <input
                      type="text"
                      value={answers[blank.position] || ''}
                      onChange={(e) => updateAnswer(blank.position, e.target.value)}
                      className="bg-gray-700 border border-gray-600 rounded px-3 py-2 w-40 focus:border-green-500 focus:outline-none"
                    />
                  </div>
                ))}
              </div>
            </div>

            <button
              onClick={submitAnswers}
              disabled={loading || !allBlanksFileld}
              className="w-full bg-green-600 hover:bg-green-700 disabled:opacity-50 py-4 rounded-lg text-xl font-semibold transition-colors"
            >
              {loading ? 'Submitting...' : 'Submit'}
            </button>
          </div>
        )}

        {gameState === 'feedback' && lastResult && (
          <div className="max-w-2xl mx-auto">
            <div className="text-center mb-8">
              <div className="text-3xl font-bold text-green-400 mb-2">
                +{lastResult.score} points!
              </div>
            </div>

            <div className="bg-green-900/30 border border-green-700 rounded-xl p-6 mb-6">
              <h3 className="text-sm uppercase text-green-500 mb-2">Your creation</h3>
              <p className="text-xl italic">"{lastResult.filled_quote}"</p>
            </div>

            <div className="bg-gray-800 rounded-xl p-6 mb-6">
              <h3 className="text-sm uppercase text-gray-500 mb-2">Original quote</h3>
              <p className="text-xl italic">"{lastResult.original_quote}"</p>
            </div>

            {lastResult.scoring_details && lastResult.scoring_details.length > 0 && (
              <div className="bg-gray-800/50 rounded-xl p-6 mb-8">
                <h3 className="text-sm uppercase text-gray-500 mb-4">Word Scoring</h3>
                <div className="space-y-3">
                  {lastResult.scoring_details.map((detail, idx) => (
                    <div key={idx} className="flex items-center justify-between bg-gray-800 rounded-lg p-3">
                      <div className="flex-1">
                        <div className="flex items-center gap-2">
                          <span className="text-green-400 font-medium">{detail.word || '(empty)'}</span>
                          <span className="text-gray-500">→</span>
                          <span className="text-gray-300">{detail.original}</span>
                        </div>
                        <div className="text-xs text-gray-500 mt-1">
                          {detail.breakdown.join(' • ')}
                        </div>
                      </div>
                      <div className="flex items-center gap-3">
                        {detail.similarity > 0 && (
                          <div className="text-right">
                            <div className={`text-sm font-medium ${
                              detail.similarity >= 0.7 ? 'text-green-400' :
                              detail.similarity >= 0.4 ? 'text-yellow-400' : 'text-gray-400'
                            }`}>
                              {Math.round(detail.similarity * 100)}% match
                            </div>
                          </div>
                        )}
                        <div className="bg-green-600 text-white px-3 py-1 rounded-full text-sm font-bold">
                          +{detail.score}
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            <div className="text-center">
              <button
                onClick={continueGame}
                className="bg-green-600 hover:bg-green-700 px-8 py-3 rounded-lg font-semibold transition-colors"
              >
                {lastResult.game_over ? 'See Results' : 'Next Quote'}
              </button>
            </div>
          </div>
        )}

        {gameState === 'finished' && (
          <div className="max-w-xl mx-auto text-center">
            <h2 className="text-3xl font-bold mb-4">Game Over!</h2>
            <p className="text-6xl font-bold text-green-400 mb-4">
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
              <div className="bg-green-500/20 border border-green-500 rounded-xl p-6 mb-6">
                <p className="text-green-400 font-bold text-xl mb-4">
                  You made the Top 5!
                </p>
                <p className="text-gray-300 mb-4">Enter your name for the leaderboard:</p>
                <input
                  type="text"
                  value={playerName}
                  onChange={(e) => setPlayerName(e.target.value)}
                  placeholder="Your name"
                  maxLength={50}
                  className="w-full bg-gray-800 border border-gray-600 rounded-lg px-4 py-3 mb-4 text-center text-xl focus:border-green-500 focus:outline-none"
                  onKeyDown={(e) => e.key === 'Enter' && submitToLeaderboard()}
                />
                <div className="flex gap-3 justify-center">
                  <button
                    onClick={submitToLeaderboard}
                    disabled={!playerName.trim() || submittingScore}
                    className="bg-green-600 hover:bg-green-700 disabled:opacity-50 px-6 py-2 rounded-lg font-semibold transition-colors"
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

            <div className="flex gap-4 justify-center">
              <button
                onClick={resetGame}
                className="bg-green-600 hover:bg-green-700 px-8 py-4 rounded-lg text-xl font-semibold transition-colors"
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
