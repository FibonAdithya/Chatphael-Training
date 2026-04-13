import { Routes, Route } from 'react-router-dom';
import Home from './pages/Home';
import RealOrFake from './pages/RealOrFake';
import QuoteCompletion from './pages/QuoteCompletion';
import MadLibs from './pages/MadLibs';
import Leaderboard from './pages/Leaderboard';
import Chatbot from './pages/Chatbot';

function App() {
  return (
    <Routes>
      <Route path="/" element={<Home />} />
      <Route path="/real-or-fake" element={<RealOrFake />} />
      <Route path="/quote-completion" element={<QuoteCompletion />} />
      <Route path="/mad-libs" element={<MadLibs />} />
      <Route path="/leaderboard" element={<Leaderboard />} />
      <Route path="/chatbot" element={<Chatbot />} />
    </Routes>
  );
}

export default App;
