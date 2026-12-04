import type { Model } from "./model.js";
import type { FeedbackLog } from "./feedback.js";
import {
  HunchError,
  type Answers,
  type ChoiceQuestion,
  type DecisionResponse,
  type JsonValue,
  type NoulQuestion,
  type Questions,
  type ScoreQuestion,
  type SpansQuestion,
  type Usage,
  type Warning,
} from "./types.js";

/** Question builders. Option and label names are inferred as literal types. */
export const q = {
  noul(instructions: string, criteria?: { true?: string; false?: string }): NoulQuestion {
    return criteria ? { type: "noul", instructions, criteria } : { type: "noul", instructions };
  },
  choice<const C extends Record<string, string>>(instructions: string, criteria: C): ChoiceQuestion<Extract<keyof C, string>> {
    return { type: "choice", instructions, criteria: criteria as Record<Extract<keyof C, string>, string> };
  },
  score<const L extends readonly string[]>(instructions: string, levels: L): ScoreQuestion<L> {
    return { type: "score", instructions, criteria: levels };
  },
  spans<const C extends Record<string, string>>(
    instructions: string,
    labels: C,
    opts: { threshold?: number } = {},
  ): SpansQuestion<Extract<keyof C, string>> {
    return { type: "spans", instructions, criteria: labels as Record<Extract<keyof C, string>, string>, ...opts };
  },
};

export interface AskOptions {
  /** Throw `ZERO_SHOT_FALLBACK` instead of warning when a question is not trained. */
  strict?: boolean;
  /** Record the call for later correction and retraining. */
  log?: FeedbackLog;
}

export interface Extra {
  id: string;
  model: string;
  warnings: Warning[];
  usage: Usage;
  response: DecisionResponse;
}

/** Typed answers plus call metadata under `extra`. */
export type Result<Q extends Questions> = Answers<Q> & { extra: Extra };

/** A named group of questions: the unit you ask, train, evaluate and ship. */
export class Task<Q extends Questions = Questions> {
  constructor(
    public readonly questions: Q,
    public readonly name: string = "task",
  ) {
    if ("extra" in questions) throw new HunchError("INVALID_REQUEST", "`extra` is reserved and cannot be a question name");
    if (Object.keys(questions).length === 0) throw new HunchError("INVALID_REQUEST", "a task needs at least one question");
  }

  /** Same task under another name (the name it is stored under when trained). */
  named(name: string): Task<Q> {
    return new Task(this.questions, name);
  }

  private wrap(res: DecisionResponse): Result<Q> {
    const extra: Extra = { id: res.id, model: res.model, warnings: res.warnings ?? [], usage: res.usage, response: res };
    return { ...(res.answers as Answers<Q>), extra };
  }

  async ask(model: Model, state: JsonValue, opts: AskOptions = {}): Promise<Result<Q>> {
    const res = await model.decide({ state, questions: this.questions, strict: opts.strict });
    if (opts.log) await opts.log.record(this, state, res);
    return this.wrap(res);
  }

  async askBatch(model: Model, states: JsonValue[], opts: AskOptions = {}): Promise<Result<Q>[]> {
    const res = await model.decideBatch(states, { questions: this.questions, strict: opts.strict });
    if (opts.log) for (let i = 0; i < res.length; i++) await opts.log.record(this, states[i], res[i]);
    return res.map((r) => this.wrap(r));
  }
}

/** Define a task. */
export function task<const Q extends Questions>(questions: Q, name?: string): Task<Q> {
  return new Task(questions, name);
}
