import { Routes, Route, Link } from 'react-router-dom';
import Home from './pages/Home';
import RealOrFake from './pages/RealOrFake';
import QuoteCompletion from './pages/QuoteCompletion';
import MadLibs from './pages/MadLibs';
import Leaderboard from './pages/Leaderboard';
import Chatbot from './pages/Chatbot';

function NotFound() {
  return (
    <div className="min-h-screen bg-gray-900 text-white flex flex-col items-center justify-center">
      <h1 className="text-6xl font-bold text-purple-400 mb-4">404</h1>
      <p className="text-xl text-gray-300 mb-8">Page not found</p>
      <Link to="/" className="bg-purple-600 hover:bg-purple-700 px-6 py-3 rounded-lg font-semibold transition-colors">
        Back to Games
      </Link>
    </div>
  );
}

function App() {
  return (
    <Routes>
      <Route path="/" element={<Home />} />
      <Route path="/real-or-fake" element={<RealOrFake />} />
      <Route path="/quote-completion" element={<QuoteCompletion />} />
      <Route path="/mad-libs" element={<MadLibs />} />
      <Route path="/leaderboard" element={<Leaderboard />} />
      <Route path="/chatbot" element={<Chatbot />} />
      <Route path="*" element={<NotFound />} />
    </Routes>
  );
}

export default App;
