// Mirrors src/baseagent/events.py and the server's JSON. Keep the two in sync.

export interface Usage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  cached_tokens: number;
  reasoning_tokens: number;
}

export interface Attachment {
  kind: "image" | "table" | "file" | "text" | "card"; // card: JSON, see LessonCard
  mime: string;
  title: string | null;
  data: string;
  url: string | null;
}

/** One part of a step's result (result_blocks in src/baseagent/agents/analyst/cards.py). */
export type ResultBlock =
  | { type: "text"; text: string; more: number }
  | { type: "table"; columns: string[]; rows: string[][]; more: number }
  | { type: "image"; data: string }; // base64 PNG

/** The data of a "card" attachment: what the data analyst shows in a lesson. */
export type LessonCard =
  | { type: "question"; how: string; label: string; question: string; guidelines: string; database?: string; knowledge?: string }
  | { type: "step"; number: number; title: string; why: string; code: string; language: string; result: ResultBlock[] }
  | {
      type: "verdict"; status: "right" | "wrong" | "unchecked"; how: string;
      answer: string; // empty when the answer is a query: then code, language and result
      code?: string; language?: string; result?: ResultBlock[];
    };

/** The chess coach's board (ChessSession.view() in src/baseagent/agents/chess_coach/game.py). */
export interface BoardState {
  fen: string;
  mode: "lesson" | "game";
  turn: "white" | "black";
  interactive: boolean; // the user (White) may drag a piece now
  last_move: string | null; // UCI, e.g. "e2e4"
  in_check: boolean;
  game_over: boolean;
  draw_claimable: boolean; // threefold repetition or 50 moves: the user may claim a draw
  caption: string; // the coach's current instruction
  explanation?: string; // the coach's latest explanation for this position
  hint?: { uci: string; san: string; explanation: string; source: "stockfish" | "practice"; reply: string | null } | null;
  can_suggest?: boolean;
  narration: string; // the last moves in plain words ("You moved your knight...")
  legal_moves: string[]; // UCI moves the user may play now (empty when the board is locked)
  can_step_back: boolean;
  can_restart: boolean; // lessons: the position differs from the lesson's start
  arrows: { from: string; to: string; color: "green" | "blue" | "red" }[];
  highlights: { square: string; color: "yellow" | "green" | "red" | "blue" }[];
  dots: string[];
  history: string[]; // SAN moves from the position the coach set up
}

export interface ChessMoveResult {
  board: BoardState;
  needs_coach: boolean; // report the move to the coach as a chat message
  message: string; // e.g. "I played Nf3."
  game_over: boolean;
}

export interface ToolCallInfo {
  id: string;
  name: string;
  arguments: string;
}

type Base = { turn: number };

export type AgentEvent =
  | (Base & { type: "turn_start"; user_message: string; model: string; agent: string; via: string | null; auto?: boolean })
  | (Base & { type: "step_start"; step: number })
  | (Base & { type: "text_delta"; step: number; delta: string })
  | (Base & { type: "assistant_message"; step: number; content: string; tool_calls: ToolCallInfo[] })
  | (Base & { type: "tool_start"; step: number; call_id: string; name: string; arguments: string })
  | (Base & { type: "tool_progress"; step: number; call_id: string; message: string })
  | (Base & {
      type: "tool_end";
      step: number;
      call_id: string;
      name: string;
      content: string;
      is_error: boolean;
      quiet: boolean; // a note between the harness and the model
      duration_ms: number;
      attachments: Attachment[];
    })
  | (Base & { type: "usage"; step: number; usage: Usage })
  | (Base & { type: "compaction"; tokens_before: number; tokens_after: number; summary: string })
  | (Base & { type: "board"; board: BoardState })
  | (Base & {
      type: "handoff";
      from_agent: string;
      to_agent: string;
      title: string;
      ui_state: { board?: BoardState };
    })
  | (Base & { type: "warning"; message: string })
  | (Base & { type: "error"; message: string })
  | (Base & {
      type: "turn_end";
      final_text: string;
      steps: number;
      stop_reason: "final" | "step_limit" | "cancelled" | "error";
      usage: Usage;
    });

export interface AgentSettings {
  model: string;
  reasoning_effort: string | null;
  temperature: number | null;
  max_output_tokens: number;
  max_steps: number;
  compact_threshold_tokens: number | null;
  compaction_keep_recent_steps: number;
  compaction_max_tokens: number;
  tool_timeout: number;
  notebook_runtime?: "local" | "colab-t4";
}

export interface AgentInfo {
  name: string;
  title: string;
  description: string;
  examples: string[];
  /** False: only a handoff opens it, so the sidebar leaves it out. */
  listed: boolean;
  default_settings: AgentSettings;
}

export interface SessionSummary {
  id: string;
  agent: string;
  title: string;
  created: number;
  updated: number;
  busy: boolean;
}

export interface SessionDetail extends SessionSummary {
  settings: AgentSettings;
  events: AgentEvent[];
  usage: Usage;
  active_agent: { name: string; title: string }; // who answers now (after a handoff)
  board?: BoardState; // only while an agent with a chess board is answering
}

export interface ServerConfig {
  openai_key_configured: boolean;
  base_url_host: string;
  default_model: string;
  default_agent: string;
  fake_model: string;
  suggested_models: string[];
}

/** A file uploaded into the chat's workspace, waiting to be sent with a message. */
export interface UploadedFile {
  name: string;
  path: string; // workspace-relative, e.g. "data/titanic.csv"
  size: number;
}
