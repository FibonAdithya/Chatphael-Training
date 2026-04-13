import type {
  User,
  RealOrFakeStartResponse,
  RealOrFakeAnswerResponse,
  QuoteCompletionStartResponse,
  QuoteCompletionAnswerResponse,
  MadLibsStartResponse,
  MadLibsAnswerResponse,
  LeaderboardResponse,
  LeaderboardSubmitResponse,
  ChatbotResponse,
} from '../types/game';

const API_BASE = '/api/v1';

async function request<T>(
  method: string,
  endpoint: string,
  body?: object
): Promise<T> {
  const response = await fetch(`${API_BASE}${endpoint}`, {
    method,
    headers: {
      'Content-Type': 'application/json',
    },
    body: body ? JSON.stringify(body) : undefined,
    credentials: 'include',
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ error: 'Request failed' }));
    throw new Error(error.error || `API Error: ${response.status}`);
  }

  return response.json();
}

export const api = {
  // Auth
  register: (username: string) =>
    request<User>('POST', '/games/auth/register', { username }),

  login: (username: string) =>
    request<User>('POST', '/games/auth/login', { username }),

  getCurrentUser: () =>
    request<{ user: User | null }>('GET', '/games/auth/me'),

  logout: () =>
    request<{ success: boolean }>('POST', '/games/auth/logout'),

  // Real or Fake
  startRealOrFake: (rounds?: number) =>
    request<RealOrFakeStartResponse>('POST', '/games/real-or-fake/start', { rounds }),

  answerRealOrFake: (sessionId: number, answer: 'real' | 'fake') =>
    request<RealOrFakeAnswerResponse>('POST', '/games/real-or-fake/answer', {
      session_id: sessionId,
      answer,
    }),

  // Quote Completion
  startQuoteCompletion: (rounds?: number) =>
    request<QuoteCompletionStartResponse>('POST', '/games/quote-completion/start', { rounds }),

  answerQuoteCompletion: (sessionId: number, completion: string) =>
    request<QuoteCompletionAnswerResponse>('POST', '/games/quote-completion/answer', {
      session_id: sessionId,
      completion,
    }),

  // Mad Libs
  startMadLibs: (rounds?: number) =>
    request<MadLibsStartResponse>('POST', '/games/mad-libs/start', { rounds }),

  answerMadLibs: (sessionId: number, answers: Record<number, string>) =>
    request<MadLibsAnswerResponse>('POST', '/games/mad-libs/answer', {
      session_id: sessionId,
      answers,
    }),

  // Stats
  getLeaderboard: (gameType: string) =>
    request<LeaderboardResponse>('GET', `/stats/leaderboard/${gameType}`),

  submitLeaderboardScore: (gameType: string, name: string, score: number) =>
    request<LeaderboardSubmitResponse>('POST', `/stats/leaderboard/${gameType}/submit`, {
      name,
      score,
    }),

  // Chatbot
  sendChatMessage: (message: string) =>
    request<ChatbotResponse>('POST', '/chatbot/chat', { message }),

  getRandomQuote: () =>
    request<{ response: string }>('GET', '/chatbot/chat/random'),
};
