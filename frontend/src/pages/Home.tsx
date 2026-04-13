import { Link } from 'react-router-dom';

const games = [
  {
    id: 'real-or-fake',
    title: 'Real or Fake?',
    description: 'Can you tell the difference between real friend quotes and AI-generated ones?',
    color: 'bg-purple-600 hover:bg-purple-700',
  },
  {
    id: 'quote-completion',
    title: 'Quote Completion',
    description: 'Complete the quote! See how close you can get to the original ending.',
    color: 'bg-blue-600 hover:bg-blue-700',
  },
  {
    id: 'mad-libs',
    title: 'Mad Libs',
    description: 'Fill in the blanks to create your own chaotic quote masterpieces.',
    color: 'bg-green-600 hover:bg-green-700',
  },
  {
    id: 'chatbot',
    title: 'Chat with Raphael',
    description: 'Have a conversation powered by semantic quote matching. Ask anything!',
    color: 'bg-orange-600 hover:bg-orange-700',
  },
];

export default function Home() {
  return (
    <div className="min-h-screen bg-gray-900 text-white">
      <div className="container mx-auto px-4 py-16">
        <div className="text-center mb-16">
          <h1 className="text-5xl font-bold mb-4">ChatPhael</h1>
          <p className="text-xl text-gray-400">
            Interactive games powered by your friend's most questionable quotes
          </p>
        </div>

        <div className="grid md:grid-cols-2 lg:grid-cols-4 gap-6 max-w-6xl mx-auto">
          {games.map((game) => (
            <Link
              key={game.id}
              to={`/${game.id}`}
              className={`${game.color} rounded-xl p-8 transition-all transform hover:scale-105 hover:shadow-xl`}
            >
              <h2 className="text-2xl font-bold mb-4">{game.title}</h2>
              <p className="text-gray-100 opacity-90">{game.description}</p>
            </Link>
          ))}
        </div>

        <div className="text-center mt-16">
          <Link
            to="/leaderboard"
            className="inline-block bg-gray-700 hover:bg-gray-600 px-8 py-3 rounded-lg font-semibold transition-colors"
          >
            View Leaderboard
          </Link>
        </div>
      </div>
    </div>
  );
}
