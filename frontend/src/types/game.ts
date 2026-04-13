export type GameType = 'real_or_fake' | 'quote_completion' | 'mad_libs';

export interface User {
  id: number;
  username: string;
  created_at: string;
}

export interface GameSession {
  id: number;
  user_id: number | null;
  game_type: GameType;
  started_at: string;
  ended_at: string | null;
  total_score: number;
  rounds_played: number;
  max_rounds: number;
}

// Real or Fake types
export interface RealOrFakeRound {
  round_number: number;
  quote: string;
  quote_id: string;
}

export interface RealOrFakeStartResponse {
  session_id: number;
  round: RealOrFakeRound;
  total_rounds: number;
}

export interface RealOrFakeAnswerResponse {
  correct: boolean;
  was_real: boolean;
  score: number;
  total_score: number;
  round_number: number;
  game_over?: boolean;
  final_score?: number;
  next_round?: RealOrFakeRound;
  original_quote?: string;  // The real quote that a fake was based on
  leaderboard_check?: LeaderboardCheck;
}

// Quote Completion types
export interface QuoteCompletionRound {
  round_number: number;
  quote_start: string;
  quote_id: string;
}

export interface QuoteCompletionStartResponse {
  session_id: number;
  round: QuoteCompletionRound;
  total_rounds: number;
}

export interface QuoteCompletionAnswerResponse {
  score: number;
  similarity_percent: number;
  word_overlap_percent: number;
  original_ending: string;
  full_quote: string;
  feedback: string;
  total_score: number;
  round_number: number;
  game_over?: boolean;
  final_score?: number;
  average_score?: number;
  next_round?: QuoteCompletionRound;
  leaderboard_check?: LeaderboardCheck;
}

// Mad Libs types
export interface MadLibsBlank {
  position: number;
  type: string;
  placeholder: string;
}

export interface MadLibsRound {
  round_number: number;
  template: string;
  blanks: MadLibsBlank[];
  quote_id: string;
}

export interface MadLibsStartResponse {
  session_id: number;
  round: MadLibsRound;
  total_rounds: number;
}

export interface MadLibsScoringDetail {
  word: string;
  original: string;
  score: number;
  similarity: number;
  breakdown: string[];
}

export interface MadLibsAnswerResponse {
  filled_quote: string;
  original_quote: string;
  original_words: string[];
  score: number;
  scoring_details: MadLibsScoringDetail[];
  total_score: number;
  round_number: number;
  game_over?: boolean;
  final_score?: number;
  next_round?: MadLibsRound;
  leaderboard_check?: LeaderboardCheck;
}

// Leaderboard types
export interface LeaderboardEntry {
  rank: number;
  name: string;
  score: number;
  achieved_at: string;
}

export interface LeaderboardResponse {
  game_type: GameType;
  leaderboard: LeaderboardEntry[];
}

// Leaderboard check returned after game ends
export interface LeaderboardCheck {
  qualifies: boolean;
  min_score_to_beat: number;
}

// Leaderboard submit response
export interface LeaderboardSubmitResponse {
  success: boolean;
  position: number;
  entry: {
    id: number;
    game_type: string;
    name: string;
    score: number;
    achieved_at: string;
  };
}

// Chatbot types
export interface ChatbotResponse {
  response: string;
  similar_quotes: string[];
  method: 'direct_match' | 'mashup' | 'transform' | 'fallback';
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'bot';
  content: string;
  timestamp: Date;
  similarQuotes?: string[];
  method?: string;
}
