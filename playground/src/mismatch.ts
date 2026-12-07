// ---------------------------------------------------------------------------------------------
// Mismatches between the labeled rows and the questions, grouped by cause (not by row), each
// with the number of labels training would silently ignore and one-click fixes for all rows.
// ---------------------------------------------------------------------------------------------
import type { Example, Questions } from "hunch";
import { isObj } from "./json";

type Q = Questions[string];
type Labels = Record<string, unknown>;

export interface Fix {
  label: string;
  /** Mutates the rows in place; returns new questions when the questions change too. */
  apply(questions: Questions, rows: Example[]): Questions | void;
  /** Past-tense summary for the undo toast. */
  done: string;
}

export interface Mismatch {
  id: string;
  severity: "error" | "warning";
  /** Short headline parts: plain text, with `code` segments marked by backticks. */
  title: string;
  detail: string;
  /** Labels training would ignore because of this. */
  lost: number;
  rows: number[];
  /** [row, question] cells to mark in the table. */
  cells: [number, string][];
  fixes: Fix[];
}

const answersOf = (r: Example) => (isObj(r.answers) ? (r.answers as Labels) : undefined);
const plural = (n: number, w: string) => `${n} ${w}${n === 1 ? "" : "s"}`;

/** Edit distance, for "did you mean" suggestions. */
function distance(a: string, b: string): number {
  const d = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i++) {
    let prev = d[0];
    d[0] = i;
    for (let j = 1; j <= b.length; j++) {
      const cur = d[j];
      d[j] = Math.min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1].toLowerCase() === b[j - 1].toLowerCase() ? 0 : 1));
      prev = cur;
    }
  }
  return d[b.length];
}

/** The closest known name, if it is close enough to be a likely typo. */
export function closest(name: string, known: string[]): string | undefined {
  let best: string | undefined;
  let bd = Infinity;
  for (const k of known) {
    const dd = distance(name, k);
    if (dd < bd) (bd = dd), (best = k);
  }
  const norm = (s: string) => s.toLowerCase().replace(/[\s_-]+/g, "");
  if (best !== undefined && (norm(best) === norm(name) || bd <= Math.max(1, Math.floor(Math.min(name.length, best.length) / 3)))) return best;
  return undefined;
}

function spanTarget(state: unknown, path: unknown): unknown {
  if (typeof path !== "string" || !path) return state;
  return path
    .split(/\.|\[|\]/)
    .filter(Boolean)
    .reduce<unknown>((o, k) => (o !== null && typeof o === "object" ? (o as Record<string, unknown>)[k] : undefined), state);
}

/** Is this span usable for training against this row's state? */
function spanFits(s: Record<string, unknown>, state: unknown): boolean {
  const t = spanTarget(state, s.path);
  if (typeof t !== "string") return false;
  if (typeof s.start === "number" || typeof s.end === "number")
    return Number.isInteger(s.start) && Number.isInteger(s.end) && (s.start as number) >= 0 && (s.start as number) < (s.end as number) && (s.end as number) <= t.length;
  return typeof s.text === "string" && !!s.text && t.includes(s.text);
}

const TRUE = new Set(["true", "yes", "y", "1"]);
const FALSE = new Set(["false", "no", "n", "0"]);

interface Group { rows: Set<number>; count: number }
const bump = (m: Map<string, Group>, k: string, i: number, n = 1) => {
  const g = m.get(k) ?? { rows: new Set<number>(), count: 0 };
  g.rows.add(i);
  g.count += n;
  m.set(k, g);
};

export function findMismatches(questions: Questions, rows: Example[], infer: (rows: Example[]) => Questions): Mismatch[] {
  const names = Object.keys(questions);
  const out: Mismatch[] = [];
  const unknownKeys = new Map<string, Group>();
  const badValue = new Map<string, Group>(); // `${q}\u0000${value}`
  const badType = new Map<string, Group>(); // q
  const badSpanLabel = new Map<string, Group>(); // `${q}\u0000${label}`
  const badSpanPos = new Map<string, Group>(); // q
  const labeled = new Map<string, number>(names.map((n) => [n, 0]));

  rows.forEach((r, i) => {
    const a = answersOf(r);
    if (!a) return;
    for (const [k, v] of Object.entries(a)) {
      if (v === undefined || v === null) continue;
      const q = questions[k];
      if (!q) {
        bump(unknownKeys, k, i);
        continue;
      }
      labeled.set(k, (labeled.get(k) ?? 0) + 1);
      switch (q.type) {
        case "noul":
          if (typeof v === "boolean" || (typeof v === "number" && v >= 0 && v <= 1)) break;
          bump(badType, k, i);
          break;
        case "choice": {
          const opts = isObj(q.criteria) ? Object.keys(q.criteria) : [];
          if (typeof v === "string") {
            if (!opts.includes(v)) bump(badValue, `${k}\u0000${v}`, i);
          } else if (!(isObj(v) && isObj(v.probabilities))) bump(badType, k, i);
          break;
        }
        case "score": {
          const n = Array.isArray(q.criteria) ? q.criteria.length : 0;
          if (typeof v === "number") {
            if (v < 0 || v > n - 1) bump(badValue, `${k}\u0000${v}`, i);
          } else if (typeof v === "string") {
            const ok = (q.criteria as string[]).includes(v) || (/^\d+$/.test(v) && Number(v) < n);
            if (!ok) bump(badValue, `${k}\u0000${v}`, i);
          } else if (!(isObj(v) && isObj(v.probabilities))) bump(badType, k, i);
          break;
        }
        case "spans": {
          if (!Array.isArray(v)) {
            bump(badType, k, i);
            break;
          }
          const labels = isObj(q.criteria) ? Object.keys(q.criteria) : [];
          for (const s of v) {
            if (!isObj(s)) bump(badSpanPos, k, i);
            else if (typeof s.label !== "string" || !labels.includes(s.label)) bump(badSpanLabel, `${k}\u0000${String(s.label)}`, i);
            else if (!spanFits(s, r.state)) bump(badSpanPos, k, i);
          }
          break;
        }
      }
    }
  });

  const cells = (g: Group, q: string) => [...g.rows].map((i) => [i, q] as [number, string]);
  const removeLabels = (q: string, rowsSet: Set<number>, pred: (v: unknown) => boolean): Fix => ({
    label: "Remove these labels",
    done: `Removed ${plural(rowsSet.size, "label")} from ${q}`,
    apply: (_, rs) => {
      for (const i of rowsSet) {
        const a = answersOf(rs[i]);
        if (a && pred(a[q])) delete a[q];
      }
    },
  });

  // 1. answer keys that are not questions
  for (const [k, g] of unknownKeys) {
    const guess = closest(k, names);
    const fixes: Fix[] = [];
    if (guess)
      fixes.push({
        label: `Rename to ${guess}`,
        done: `Renamed ${k} → ${guess} in ${plural(g.rows.size, "row")}`,
        apply: (_, rs) => {
          for (const i of g.rows) {
            const a = answersOf(rs[i]);
            if (!a) continue;
            if (a[guess] === undefined || a[guess] === null) a[guess] = a[k];
            delete a[k];
          }
        },
      });
    fixes.push({
      label: "Add as a question",
      done: `Added the question ${k}`,
      apply: (qs, rs) => {
        const inferred = infer([...g.rows].map((i) => rs[i]))[k];
        return { ...qs, [k]: inferred ?? { type: "noul", instructions: "" } };
      },
    });
    fixes.push({
      label: "Remove from rows",
      done: `Removed ${k} from ${plural(g.rows.size, "row")}`,
      apply: (_, rs) => {
        for (const i of g.rows) delete answersOf(rs[i])?.[k];
      },
    });
    out.push({
      id: `key:${k}`,
      severity: "error",
      title: `\`${k}\` is used in ${plural(g.rows.size, "row")} but isn't a question${guess ? `. Did you mean \`${guess}\`?` : "."}`,
      detail: "Training only reads answers whose key is a question name, so these labels are ignored.",
      lost: g.count,
      rows: [...g.rows],
      cells: [],
      fixes,
    });
  }

  // 2. values that are not an option / level
  for (const [key, g] of badValue) {
    const [q, v] = key.split("\u0000");
    const qq = questions[q];
    if (qq.type === "choice") {
      const opts = Object.keys(qq.criteria);
      const guess = closest(v, opts);
      const fixes: Fix[] = [];
      if (guess)
        fixes.push({
          label: `Change to ${guess}`,
          done: `Changed ${q}: ${v} → ${guess} in ${plural(g.rows.size, "row")}`,
          apply: (_, rs) => {
            for (const i of g.rows) {
              const a = answersOf(rs[i]);
              if (a && a[q] === v) a[q] = guess;
            }
          },
        });
      fixes.push({
        label: "Add as an option",
        done: `Added ${v} as an option of ${q}`,
        apply: (qs) => ({ ...qs, [q]: { ...qq, criteria: { ...qq.criteria, [v]: "" } } as Q }),
      });
      fixes.push(removeLabels(q, g.rows, (x) => x === v));
      out.push({
        id: `val:${key}`,
        severity: "error",
        title: `\`${v}\` in \`${q}\`, ${plural(g.rows.size, "row")}: not an option${guess ? `. Did you mean \`${guess}\`?` : "."}`,
        detail: `${q} offers ${opts.join(", ")}. A label that isn't one of them is ignored.`,
        lost: g.count,
        rows: [...g.rows],
        cells: cells(g, q),
        fixes,
      });
    } else if (qq.type === "score") {
      const levels = qq.criteria as readonly string[];
      const num = Number(v);
      const fixes: Fix[] = [];
      if (Number.isInteger(num) && num > levels.length - 1)
        fixes.push({
          label: `Add levels up to ${num}`,
          done: `Added levels ${levels.length}–${num} to ${q}`,
          apply: (qs) => ({ ...qs, [q]: { ...qq, criteria: [...levels, ...Array.from({ length: num - levels.length + 1 }, (_, j) => `Level ${levels.length + j}`)] } as Q }),
        });
      if (Number.isFinite(num))
        fixes.push({
          label: `Clamp to ${num < 0 ? 0 : levels.length - 1}`,
          done: `Clamped ${q} in ${plural(g.rows.size, "row")}`,
          apply: (_, rs) => {
            for (const i of g.rows) {
              const a = answersOf(rs[i]);
              if (a && Number(a[q]) === num) a[q] = Math.max(0, Math.min(levels.length - 1, num));
            }
          },
        });
      fixes.push(removeLabels(q, g.rows, (x) => String(x) === v));
      out.push({
        id: `val:${key}`,
        severity: "error",
        title: `\`${q}\` = ${v} in ${plural(g.rows.size, "row")}: the levels go 0–${levels.length - 1}.`,
        detail: "Out-of-range scores are clamped or dropped in training, so the model learns the wrong level.",
        lost: g.count,
        rows: [...g.rows],
        cells: cells(g, q),
        fixes,
      });
    }
  }

  // 3. values of the wrong type for the question
  for (const [q, g] of badType) {
    const qq = questions[q];
    const fixes: Fix[] = [];
    if (qq.type === "noul")
      fixes.push({
        label: "Convert yes/no text to true/false",
        done: `Converted ${q} values in ${plural(g.rows.size, "row")}`,
        apply: (_, rs) => {
          for (const i of g.rows) {
            const a = answersOf(rs[i]);
            const s = String(a?.[q]).trim().toLowerCase();
            if (a && TRUE.has(s)) a[q] = true;
            else if (a && FALSE.has(s)) a[q] = false;
          }
        },
      });
    fixes.push(removeLabels(q, g.rows, () => true));
    const want = { noul: "true or false", choice: "an option name", score: "a level number", spans: "a list of spans" }[qq.type];
    out.push({
      id: `type:${q}`,
      severity: "error",
      title: `\`${q}\` has values of the wrong type in ${plural(g.rows.size, "row")}.`,
      detail: `${q} is a ${qq.type} question, so each label should be ${want}.`,
      lost: g.count,
      rows: [...g.rows],
      cells: cells(g, q),
      fixes,
    });
  }

  // 4. span labels that are not labels of the question
  for (const [key, g] of badSpanLabel) {
    const [q, l] = key.split("\u0000");
    const qq = questions[q] as Extract<Q, { type: "spans" }>;
    const labels = Object.keys(qq.criteria);
    const guess = closest(l, labels);
    const each = (rs: Example[], fn: (s: Record<string, unknown>) => Record<string, unknown> | undefined) => {
      for (const i of g.rows) {
        const a = answersOf(rs[i]);
        if (!a || !Array.isArray(a[q])) continue;
        a[q] = (a[q] as unknown[]).map((s) => (isObj(s) && String(s.label) === l ? fn(s) : s)).filter((s) => s !== undefined);
      }
    };
    const fixes: Fix[] = [];
    if (guess) fixes.push({ label: `Rename to ${guess}`, done: `Renamed span label ${l} → ${guess}`, apply: (_, rs) => each(rs, (s) => ({ ...s, label: guess })) });
    fixes.push({ label: "Add as a label", done: `Added ${l} as a label of ${q}`, apply: (qs) => ({ ...qs, [q]: { ...qq, criteria: { ...qq.criteria, [l]: "" } } as Q }) });
    fixes.push({ label: "Remove these spans", done: `Removed ${l} spans`, apply: (_, rs) => each(rs, () => undefined) });
    out.push({
      id: `span:${key}`,
      severity: "error",
      title: `Span label \`${l}\` in \`${q}\`, ${plural(g.rows.size, "row")}: not a label${guess ? `. Did you mean \`${guess}\`?` : "."}`,
      detail: `${q} labels are ${labels.join(", ")}.`,
      lost: g.count,
      rows: [...g.rows],
      cells: cells(g, q),
      fixes,
    });
  }

  // 5. spans that do not point at the text
  for (const [q, g] of badSpanPos) {
    out.push({
      id: `pos:${q}`,
      severity: "error",
      title: `${plural(g.count, "span")} in \`${q}\` ${g.count === 1 ? "doesn't" : "don't"} match the text (${plural(g.rows.size, "row")}).`,
      detail: "Their start/end fall outside the text, or their text doesn't appear in it. Usually the state was edited after labeling.",
      lost: g.count,
      rows: [...g.rows],
      cells: cells(g, q),
      fixes: [
        {
          label: "Remove those spans",
          done: `Removed ${plural(g.count, "span")} that didn't match`,
          apply: (_, rs) => {
            for (const i of g.rows) {
              const a = answersOf(rs[i]);
              const labels = Object.keys((questions[q] as Extract<Q, { type: "spans" }>).criteria);
              // Keep spans that fit; spans with an unknown label belong to their own mismatch.
              if (a && Array.isArray(a[q])) a[q] = (a[q] as unknown[]).filter((s) => isObj(s) && (!labels.includes(String(s.label)) || spanFits(s, rs[i].state)));
            }
          },
        },
      ],
    });
  }

  // 6. questions nobody labeled
  if (rows.length)
    for (const [q, n] of labeled)
      if (n === 0)
        out.push({
          id: `empty:${q}`,
          severity: "warning",
          title: `\`${q}\` has no labels in any row.`,
          detail: "Training skips it, so asking it later falls back to zero-shot.",
          lost: 0,
          rows: [],
          cells: [],
          fixes: [
            {
              label: "Delete the question",
              done: `Deleted the question ${q}`,
              apply: (qs) => {
                const next = { ...qs };
                delete next[q];
                return next;
              },
            },
          ],
        });

  return out.sort((a, b) => b.lost - a.lost || (a.severity === b.severity ? 0 : a.severity === "error" ? -1 : 1));
}

export const ignoredLabels = (ms: Mismatch[]) => ms.reduce((n, m) => n + m.lost, 0);
