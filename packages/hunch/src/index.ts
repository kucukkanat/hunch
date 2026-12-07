/**
 * Hunch: post-train Cactus Compute's Needle 3 on your own tasks, in the browser (WebGPU) or
 * in Bun/Node, and get typed answers with probabilities, tool calls and embeddings.
 *
 * ```ts
 * import { hunch, q } from "hunch";
 * const Triage = hunch.task({ team: q.choice("Which team?", { payments: "...", shipping: "..." }) });
 * const model = await hunch.load("needle");
 * const a = await Triage.ask(model, { ticket });
 * a.team.choice; // "payments" | "shipping"
 * ```
 */
import { load, Model, webgpuSupported, type ModelSource, type TrainOptions } from "./model.js";
import { task, Task, q } from "./task.js";
import { teacher, distill, generate, type Teacher, type TeacherOptions } from "./teacher.js";
import { feedback, fileStore, memoryStore, sqliteStore } from "./feedback.js";
import { init_ as init, questionsToSchema, schemaToQuestions } from "./runtime.js";
import { HunchError, type Example, type JsonValue, type Labels, type Questions, type TrainReport } from "./types.js";

export interface TrainConfig<Q extends Questions> extends TrainOptions {
  /** Base model (copied, never modified), a path/name, or bytes. Loaded on WebGPU when available. */
  base: Model | ModelSource;
  task: Task<Q>;
  /** Stored task name (default: the task's name). */
  name?: string;
  /** Labeled examples. Corrections from a feedback log go here too. */
  data?: { state: JsonValue; answers: Labels<Q> | Record<string, unknown> }[];
  /** Label `unlabeled` states with an LLM before training. */
  teacher?: Teacher;
  unlabeled?: JsonValue[];
  teacherOptions?: TeacherOptions;
}

export type TrainedModel = Model & { report: TrainReport };

/** Train a task on a copy of `base`. Human labels in `data` win over teacher labels for the same state. */
async function train<Q extends Questions>(cfg: TrainConfig<Q>): Promise<TrainedModel> {
  const base = cfg.base instanceof Model ? await cfg.base.clone() : await load(cfg.base);
  let examples: Example[] = (cfg.data ?? []) as Example[];
  if (cfg.teacher) {
    if (!cfg.unlabeled?.length) throw new HunchError("INVALID_REQUEST", "`teacher` needs `unlabeled` states");
    const human = new Map(examples.map((e) => [JSON.stringify(e.state), e]));
    const labeled = await distill(cfg.teacher, cfg.task.questions, cfg.unlabeled, cfg.teacherOptions);
    const merged = labeled.map((t) => {
      const h = human.get(JSON.stringify(t.state));
      if (h) human.delete(JSON.stringify(t.state));
      return { state: t.state, answers: { ...t.answers, ...(h?.answers ?? {}) } } as Example;
    });
    examples = [...merged, ...human.values()];
  }
  if (!examples.length) throw new HunchError("INVALID_REQUEST", "nothing to train on: pass `data` or `teacher` + `unlabeled`");
  const report = await base.trainInPlace(cfg.name ?? cfg.task.name, cfg.task.questions, examples, cfg);
  return Object.assign(base, { report });
}

export const hunch = {
  load,
  webgpuSupported,
  task,
  train,
  init,
  teacher,
  distill,
  generate,
  feedback,
  stores: { memory: memoryStore, file: fileStore, sqlite: sqliteStore },
  schema: {
    fromQuestions: async (questions: Questions) => {
      await init();
      return JSON.parse(questionsToSchema(JSON.stringify(questions)));
    },
    toQuestions: async (schema: unknown): Promise<Questions> => {
      await init();
      return JSON.parse(schemaToQuestions(JSON.stringify(schema)));
    },
  },
};

export default hunch;
export { q, Task, Model, load, task, train, feedback, HunchError, webgpuSupported };
export type * from "./types.js";
export type { TrainOptions, ModelSource, DecodeOptions, CallOptions, LoadOptions } from "./model.js";
export type { Teacher, TeacherConfig, TeacherOptions, GenerateOptions } from "./teacher.js";
export type { FeedbackLog, FeedbackStore, FeedbackRecord } from "./feedback.js";
export type { AskOptions, Result, Extra } from "./task.js";
