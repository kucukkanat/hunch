/**
 * Feedback loop: log production calls, correct them, retrain on the corrections.
 * Everything stays local (memory, a JSONL file, or bun:sqlite).
 */
import type { Task } from "./task.js";
import { HunchError, type DecisionResponse, type Example, type JsonValue, type Questions } from "./types.js";

export interface FeedbackRecord {
  id: string;
  task: string;
  at: string;
  state: JsonValue;
  /** The model's answers (Jev format). */
  answers: DecisionResponse["answers"];
  /** Human corrections, keyed by question (training-label format). */
  corrections?: Record<string, unknown>;
}

/** Storage backend. Implement this for anything custom. */
export interface FeedbackStore {
  put(rec: FeedbackRecord): Promise<void> | void;
  get(id: string): Promise<FeedbackRecord | undefined> | FeedbackRecord | undefined;
  all(): Promise<FeedbackRecord[]> | FeedbackRecord[];
}

export function memoryStore(): FeedbackStore {
  const m = new Map<string, FeedbackRecord>();
  return { put: (r) => void m.set(r.id, r), get: (id) => m.get(id), all: () => [...m.values()] };
}

/** Append-only JSONL file; the latest line per id wins (Bun/Node). */
export function fileStore(path: string): FeedbackStore {
  const load = async () => {
    const { readFile } = await import("node:fs/promises");
    const m = new Map<string, FeedbackRecord>();
    try {
      for (const l of (await readFile(path, "utf8")).split("\n")) if (l.trim()) {
        const r = JSON.parse(l) as FeedbackRecord;
        m.set(r.id, r);
      }
    } catch {
      /* new file */
    }
    return m;
  };
  return {
    async put(r) {
      const { appendFile } = await import("node:fs/promises");
      await appendFile(path, JSON.stringify(r) + "\n");
    },
    async get(id) {
      return (await load()).get(id);
    },
    async all() {
      return [...(await load()).values()];
    },
  };
}

/** SQLite via `bun:sqlite` (Bun only). */
export async function sqliteStore(path: string): Promise<FeedbackStore> {
  let Database: any;
  try {
    // @ts-ignore - only resolvable under Bun
    ({ Database } = await import("bun:sqlite"));
  } catch {
    throw new HunchError("NOT_IMPLEMENTED", "sqliteStore needs Bun (bun:sqlite); use fileStore on Node");
  }
  const db = new Database(path);
  db.run("CREATE TABLE IF NOT EXISTS hunch_feedback (id TEXT PRIMARY KEY, json TEXT NOT NULL)");
  return {
    put: (r) => void db.query("INSERT OR REPLACE INTO hunch_feedback (id, json) VALUES (?, ?)").run(r.id, JSON.stringify(r)),
    get: (id) => {
      const row = db.query("SELECT json FROM hunch_feedback WHERE id = ?").get(id) as { json: string } | null;
      return row ? JSON.parse(row.json) : undefined;
    },
    all: () => (db.query("SELECT json FROM hunch_feedback").all() as { json: string }[]).map((r) => JSON.parse(r.json)),
  };
}

export class FeedbackLog {
  constructor(private store: FeedbackStore) {}

  /** @internal called by `Task.ask(..., { log })` */
  async record(task: Task<Questions>, state: JsonValue, res: DecisionResponse): Promise<void> {
    await this.store.put({ id: res.id, task: task.name, at: new Date().toISOString(), state, answers: res.answers });
  }

  /** Correct some answers of a logged call. Corrections override model answers and teacher labels. */
  async correct(id: string, corrections: Record<string, unknown>): Promise<void> {
    const r = await this.store.get(id);
    if (!r) throw new HunchError("NOT_FOUND", `no logged call with id ${id}`);
    await this.store.put({ ...r, corrections: { ...r.corrections, ...corrections } });
  }

  async records(): Promise<FeedbackRecord[]> {
    return this.store.all();
  }

  /**
   * Training examples. By default only corrected calls, with the corrections as labels.
   * `include: "all"` also adds uncorrected calls, using the model's own answers as labels.
   */
  async dataset(opts: { task?: string; include?: "corrected" | "all" } = {}): Promise<Example[]> {
    const out: Example[] = [];
    for (const r of await this.store.all()) {
      if (opts.task && r.task !== opts.task) continue;
      if (!r.corrections && opts.include !== "all") continue;
      const answers: Record<string, unknown> = opts.include === "all" ? { ...r.answers } : {};
      Object.assign(answers, r.corrections ?? {});
      out.push({ state: r.state, answers: answers as Example["answers"] });
    }
    return out;
  }
}

export function feedback(store: FeedbackStore = memoryStore()): FeedbackLog {
  return new FeedbackLog(store);
}
