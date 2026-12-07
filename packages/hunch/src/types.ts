/** Wire types (Jev-compatible) and the type machinery behind typed tasks. */

export type JsonValue = string | number | boolean | null | JsonValue[] | { [k: string]: JsonValue };

// ---------------------------------------------------------------------------------------------
// Questions
// ---------------------------------------------------------------------------------------------

export interface NoulQuestion {
  type: "noul";
  instructions: string;
  criteria?: { true?: string; false?: string };
}

export interface ChoiceQuestion<O extends string = string> {
  type: "choice";
  instructions: string;
  criteria: Record<O, string>;
}

export interface ScoreQuestion<L extends readonly string[] = readonly string[]> {
  type: "score";
  instructions: string;
  criteria: L;
}

export interface SpansQuestion<L extends string = string> {
  type: "spans";
  instructions: string;
  criteria: Record<L, string>;
  /** Minimum probability for a span (default 0.5). */
  threshold?: number;
}

export type Question = NoulQuestion | ChoiceQuestion | ScoreQuestion | SpansQuestion;
export type Questions = Record<string, Question>;

// ---------------------------------------------------------------------------------------------
// Answers
// ---------------------------------------------------------------------------------------------

export interface NoulAnswer {
  type: "noul";
  /** Probability of `true`. */
  noul: number;
}

export interface ChoiceAnswer<O extends string = string> {
  type: "choice";
  choice: O;
  probabilities: Record<O, number>;
  /** Sum of squared probabilities: how concentrated the distribution is. */
  confidence: number;
}

export interface ScoreAnswer {
  type: "score";
  /** Probability-weighted position on the scale (0 = first criterion). */
  score: number;
  legend: Record<string, string>;
  probabilities: Record<string, number>;
  confidence: number;
}

export interface Span<L extends string = string> {
  label: L;
  text: string;
  /** JS string offsets (UTF-16) into the value at `path`, or into `state` if it is a string. */
  start: number;
  end: number;
  probability: number;
  path?: string;
}

export interface SpansAnswer<L extends string = string> {
  type: "spans";
  spans: Span<L>[];
}

export type Answer = NoulAnswer | ChoiceAnswer | ScoreAnswer | SpansAnswer;

export type AnswerOf<Q> = Q extends NoulQuestion
  ? NoulAnswer
  : Q extends ChoiceQuestion<infer O>
    ? ChoiceAnswer<O>
    : Q extends ScoreQuestion
      ? ScoreAnswer
      : Q extends SpansQuestion<infer L>
        ? SpansAnswer<L>
        : never;

export type Answers<Q extends Questions> = { [K in keyof Q]: AnswerOf<Q[K]> };

// ---------------------------------------------------------------------------------------------
// Training labels
// ---------------------------------------------------------------------------------------------

export type SpanLabel<L extends string = string> =
  | { label: L; start: number; end: number; path?: string }
  | { label: L; text: string; path?: string };

export type LabelOf<Q> = Q extends NoulQuestion
  ? boolean | number
  : Q extends ChoiceQuestion<infer O>
    ? O | { probabilities: Partial<Record<O, number>> }
    : Q extends ScoreQuestion
      ? number | string | { probabilities: Record<string, number> }
      : Q extends SpansQuestion<infer L>
        ? SpanLabel<L>[]
        : never;

export type Labels<Q extends Questions> = { [K in keyof Q]?: LabelOf<Q[K]> };

export interface Example<Q extends Questions = Questions> {
  state: JsonValue;
  answers: Labels<Q>;
}

// ---------------------------------------------------------------------------------------------
// Requests / responses
// ---------------------------------------------------------------------------------------------

export interface DecisionRequest {
  model?: string;
  state: JsonValue;
  questions: Questions;
  /** Fail instead of warning when a question is not part of a trained task. */
  strict?: boolean;
  /** Only use heads from this trained task. */
  task?: string;
}

export interface Warning {
  code: "ZERO_SHOT_FALLBACK" | "TRUNCATED" | (string & {});
  question?: string;
  message: string;
}

export interface Usage {
  input_tokens: number;
  output_tokens: number;
  cost: number;
}

export interface DecisionResponse {
  id: string;
  model: string;
  provider: string;
  answers: Record<string, Answer>;
  usage: Usage;
  warnings?: Warning[];
}

export interface Metrics {
  n: number;
  accuracy?: number;
  macro_f1?: number;
  ece?: number;
  mae?: number;
  precision?: number;
  recall?: number;
  f1?: number;
  classes?: string[];
  confusion?: number[][];
  [k: string]: unknown;
}

export interface Progress {
  step: number;
  total: number;
  epoch: number;
  epochs: number;
  loss: number;
}

export interface TrainReport {
  task: string;
  train_examples: number;
  validation_examples: number;
  /** Rows skipped because a question had no usable label. */
  skipped: number;
  metrics: Record<string, Metrics>;
  zero_shot: Record<string, Metrics>;
  epoch_loss: number[];
  history: Progress[];
  seconds: number;
}

export interface ModelInfo {
  name: string;
  architecture: "needle-3";
  /** Layers in the bundle. */
  layers: number;
  /** Layers used when answering. */
  depth: number;
  d_model: number;
  vocab: number;
  max_context: number;
  tasks: Record<string, { questions: Questions; report: { metrics: Record<string, Metrics>; zero_shot: Record<string, Metrics>; train_examples: number; epochs: number; depth: number } }>;
  adapter: { rank: number; alpha: number } | null;
  decode: { depth: number | null; think: boolean };
  bytes: number;
  device?: "webgpu" | "cpu";
  /** Why WebGPU was requested but not used. */
  gpu_error?: string;
}

/** A tool the model may call (OpenAI-style function definition). */
export interface Tool {
  name: string;
  description?: string;
  /** JSON Schema of the arguments object. */
  parameters?: Record<string, unknown>;
}

export interface ToolCall {
  name: string;
  arguments: Record<string, JsonValue>;
}

export interface ToolResponse {
  id: string;
  model: string;
  /** Empty when no tool fits the query. */
  calls: ToolCall[];
  reasoning?: string;
  /** Geometric-mean probability of the answer tokens. */
  confidence: number;
  /** Scored closed choices (tool names, enums, booleans) and their option probabilities. */
  choices: { path: string[]; options: JsonValue[]; probabilities: number[]; chosen: number }[];
  usage: Usage;
}

/** Errors thrown by Hunch carry a stable `code`. */
export class HunchError extends Error {
  constructor(
    public code: string,
    message: string,
  ) {
    super(message);
    this.name = "HunchError";
  }
}

export function toHunchError(e: unknown): HunchError {
  if (e instanceof HunchError) return e;
  const msg = e instanceof Error ? e.message : String(e);
  const m = /^\[([A-Z_]+)\]\s*(.*)$/s.exec(msg);
  return m ? new HunchError(m[1], m[2]) : new HunchError("INTERNAL", msg);
}
