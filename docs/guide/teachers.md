# Teachers and feedback

## Distilling from an LLM

No labels? Let an LLM label unlabeled states, then train on its answers. Teachers speak the two common HTTP dialects, so any local runtime works.

```ts
const teacher = hunch.teacher.openai({
  baseURL: "http://localhost:11434/v1",   // Ollama, llama.cpp, LM Studio, vLLM
  model: "qwen3:14b",
});

const tuned = await hunch.train({
  base: "hunch-small",
  task: Triage,
  teacher,
  unlabeled: states,
  teacherOptions: { samples: 5, concurrency: 4, cache: "./.hunch/labels.jsonl" },
});
```

```ts
hunch.teacher.anthropic({ baseURL: "https://api.anthropic.com", model: "claude-sonnet-5-5", apiKey, allowNetwork: true });
```

How it works:

1. The task compiles to **one strict JSON Schema** (booleans for noul, enums for choice and score, `{label, text}` arrays for spans), so each state costs one call. OpenAI-style teachers get `response_format: json_schema`; Anthropic-style teachers get a forced tool call.
2. With `samples > 1` the teacher is sampled at temperature 1 and the answers are averaged into **soft labels** (for example `{ payments: 0.8, shipping: 0.2 }`), which keeps the student calibrated.
3. Span answers come back as text; Hunch locates each in the state and drops the ones it cannot find.
4. `cache` keeps labels across runs (a `Map`, or a JSONL path on Bun/Node).

Human labels passed in `data` win over teacher labels for the same state.

### Offline guard

Hunch is offline by default. A teacher whose `baseURL` is not localhost throws `NETWORK_DISABLED` unless you pass `allowNetwork: true`. The CLI equivalent is `--allow-network`:

```sh
hunch distill --task task.json --unlabeled states.jsonl \
  --teacher openai --base-url http://localhost:11434/v1 --model qwen3:14b --samples 3 -o labeled.jsonl
hunch train models/hunch-small.hunch --task task.json --data labeled.jsonl -o triage.hunch
```

You can also point a teacher at another `hunch serve`: its OpenAI and Anthropic routes accept exactly the schema teachers send.

## Feedback loop

Log production calls, correct the wrong ones, retrain.

```ts
const log = hunch.feedback(await hunch.stores.sqlite("feedback.db")); // or .file("log.jsonl"), .memory()

const r = await Triage.ask(tuned, state, { log });
// later, a human fixes it
await log.correct(r.extra.id, { team: "shipping" });

const retrained = await hunch.train({ base: tuned, task: Triage, data: await log.dataset() });
```

`dataset()` returns only corrected calls by default, with the corrections as labels. `dataset({ include: "all" })` also returns uncorrected calls, labeled with the model's own answers (useful for self-training, risky for drift). Stores are local: memory, a JSONL file, or `bun:sqlite`. Implement `FeedbackStore` for anything else.
