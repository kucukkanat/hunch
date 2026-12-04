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
  question: string;
  epoch: number;
  epochs: number;
  loss: number;
}

export interface TrainReport {
  task: string;
  train_examples: number;
  validation_examples: number;
  metrics: Record<string, Metrics>;
  zero_shot: Record<string, Metrics>;
  history: Progress[];
}

export interface ModelInfo {
  name: string;
  tier: string;
  source: string;
  source_license: string;
  hidden: number;
  layers: number;
  max_tokens: number;
  quant: string;
  span_head: boolean;
  tasks: Record<string, { questions: Questions; metrics: Record<string, Metrics>; examples: number; method: string }>;
  base_id: string;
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
