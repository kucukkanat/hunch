# TypeScript API

```ts
import { hunch, q, HunchError } from "hunch";
```

## Questions and tasks

| | |
|---|---|
| `q.noul(instructions, { true?, false? })` | yes/no |
| `q.choice(instructions, { option: description })` | option names become a literal union |
| `q.score(instructions, ["level 0", "level 1", ...])` | ordered scale |
| `q.spans(instructions, { label: description }, { threshold? })` | entity extraction |
| `hunch.task(questions, name?)` | a `Task<Q>`; `extra` is a reserved question name |
| `task.ask(model, state, { strict?, log? })` | typed answers plus `extra` |
| `task.askBatch(model, states, opts?)` | one encoder pass per batch |

## Models

| | |
|---|---|
| `hunch.load(bytes \| path \| name)` | names resolve to `$HUNCH_HOME/<name>.hunch` (default `~/.cache/hunch`); browsers pass bytes |
| `model.info` | tier, source encoder, tasks and their metrics |
| `model.decide(request)` / `model.decideBatch(states, request)` | raw Jev calls |
| `model.evaluate(questions, rows, { zeroShot? })` | metrics per question |
| `model.toBytes()` / `model.save(path)` / `model.clone()` | serialize |
| `hunch.init(wasm?)` | custom location for `hunch_bg.wasm` (otherwise automatic) |

## Training

```ts
hunch.train({
  base, task, name?,
  data?,                               // labeled rows
  teacher?, unlabeled?, teacherOptions?, // distillation
  epochs?, lr?, batchSize?, validation?, seed?, spanEpochs?, onProgress?,
}): Promise<Model & { report: TrainReport }>
```

## Teachers, feedback, schema

| | |
|---|---|
| `hunch.teacher.openai({ baseURL, model, apiKey?, allowNetwork?, headers?, fetch? })` | OpenAI-compatible |
| `hunch.teacher.anthropic({ ... })` | Anthropic-compatible |
| `hunch.distill(teacher, questions, states, { samples?, concurrency?, cache?, onLabel? })` | labeled rows |
| `hunch.feedback(store)` → `log.correct(id, answers)`, `log.dataset({ task?, include? })` | feedback loop |
| `hunch.stores.memory()`, `.file(path)`, `.sqlite(path)` | stores |
| `hunch.schema.fromQuestions(q)`, `.toQuestions(schema)` | JSON Schema bridge |

Every failure is a `HunchError` with a `code` (see [Errors and warnings](./errors)).
