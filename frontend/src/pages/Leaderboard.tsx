import { useState, useEffect } from 'react';
import { Link } from 'react-router-dom';
import { api } from '../services/api';
import type { LeaderboardEntry, GameType } from '../types/game';

const GAME_TYPES: { id: GameType; label: string; color: string }[] = [
  { id: 'real_or_fake', label: 'Real or Fake', color: 'purple' },
  { id: 'quote_completion', label: 'Quote Completion', color: 'blue' },
  { id: 'mad_libs', label: 'Mad Libs', color: 'green' },
];

export default function Leaderboard() {
  const [activeGame, setActiveGame] = useState<GameType>('real_or_fake');
  const [leaderboard, setLeaderboard] = useState<LeaderboardEntry[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const fetchLeaderboard = async () => {
      setLoading(true);
      try {
        const response = await api.getLeaderboard(activeGame);
        setLeaderboard(response.leaderboard);
      } catch (error) {
        console.error('Failed to fetch leaderboard:', error);
        setLeaderboard([]);
      }
      setLoading(false);
    };

    fetchLeaderboard();
  }, [activeGame]);

  const activeColor = GAME_TYPES.find((g) => g.id === activeGame)?.color || 'purple';

  return (
    <div className="min-h-screen bg-gray-900 text-white">
      <div className="container mx-auto px-4 py-8">
        <Link to="/" className="text-gray-400 hover:text-white mb-8 inline-block">
          &larr; Back to Games
        </Link>

        <h1 className="text-4xl font-bold text-center mb-8">Leaderboard</h1>

        {/* Game Tabs */}
        <div className="flex justify-center gap-2 mb-8">
          {GAME_TYPES.map((game) => (
            <button
              key={game.id}
              onClick={() => setActiveGame(game.id)}
              className={`px-6 py-2 rounded-lg font-semibold transition-colors ${
                activeGame === game.id
                  ? `bg-${game.color}-600 text-white`
                  : 'bg-gray-800 text-gray-400 hover:bg-gray-700'
              }`}
              style={
                activeGame === game.id
                  ? {
                      backgroundColor:
                        game.color === 'purple'
                          ? '#9333ea'
                          : game.color === 'blue'
                          ? '#2563eb'
                          : '#16a34a',
                    }
                  : undefined
              }
            >
              {game.label}
            </button>
          ))}
        </div>

        {/* Leaderboard Table */}
        <div className="max-w-2xl mx-auto">
          {loading ? (
            <div className="text-center text-gray-400 py-12">Loading...</div>
          ) : leaderboard.length === 0 ? (
            <div className="text-center text-gray-400 py-12">
              <p className="text-xl mb-4">No scores yet!</p>
              <p>Be the first to play and get on the leaderboard.</p>
            </div>
          ) : (
            <div className="bg-gray-800 rounded-xl overflow-hidden">
              <table className="w-full">
                <thead>
                  <tr className="border-b border-gray-700">
                    <th className="px-6 py-4 text-left text-gray-400 font-medium">
                      Rank
                    </th>
                    <th className="px-6 py-4 text-left text-gray-400 font-medium">
                      Player
                    </th>
                    <th className="px-6 py-4 text-right text-gray-400 font-medium">
                      Score
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {leaderboard.map((entry) => (
                    <tr
                      key={entry.rank}
                      className="border-b border-gray-700/50 hover:bg-gray-700/30"
                    >
                      <td className="px-6 py-4">
                        {entry.rank <= 3 ? (
                          <span
                            className={`text-2xl ${
                              entry.rank === 1
                                ? 'text-yellow-400'
                                : entry.rank === 2
                                ? 'text-gray-300'
                                : 'text-orange-400'
                            }`}
                          >
                            {entry.rank === 1 ? '🥇' : entry.rank === 2 ? '🥈' : '🥉'}
                          </span>
                        ) : (
                          <span className="text-gray-500">{entry.rank}</span>
                        )}
                      </td>
                      <td className="px-6 py-4 font-medium">{entry.name}</td>
                      <td
                        className="px-6 py-4 text-right font-bold"
                        style={{
                          color:
                            activeColor === 'purple'
                              ? '#a855f7'
                              : activeColor === 'blue'
                              ? '#3b82f6'
                              : '#22c55e',
                        }}
                      >
                        {entry.score}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
