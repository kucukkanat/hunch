import { describe, expect, test } from "bun:test";
import { readFileSync, existsSync } from "node:fs";
import { hunch, q, HunchError } from "./index";

// Build one with: hunch import --depth 4 -o ~/.cache/hunch/needle-4.hunch
const MODEL = process.env.HUNCH_TEST_MODEL ?? `${process.env.HOME}/.cache/hunch/needle-4.hunch`;
const hasModel = existsSync(MODEL);
const ds = (name: string) => ({
  task: JSON.parse(readFileSync(`${import.meta.dir}/../../../datasets/${name}/task.json`, "utf8")),
  rows: readFileSync(`${import.meta.dir}/../../../datasets/${name}/data.jsonl`, "utf8").trim().split("\n").map((l) => JSON.parse(l)),
});

const Triage = hunch.task(
  {
    urgent: q.noul("Does this need a response within the hour?", { true: "Customer is blocked", false: "Can wait" }),
    team: q.choice("Which team owns it?", { payments: "Charges and refunds", shipping: "Parcels and delivery" }),
    severity: q.score("How severe?", ["cosmetic", "degraded", "blocked", "outage"]),
    people: q.spans("Extract people", { person: "A person's name" }),
  },
  "triage",
);

describe("schema bridge", () => {
  test("questions round-trip through JSON Schema", async () => {
    const schema = await hunch.schema.fromQuestions(Triage.questions);
    expect(schema.properties.team.enum).toEqual(["payments", "shipping"]);
    const back = await hunch.schema.toQuestions(schema);
    expect(back.team.type).toBe("choice");
    expect(back.people.type).toBe("spans");
  });
});

describe("teacher guard", () => {
  test("remote teachers need allowNetwork", () => {
    expect(() => hunch.teacher.openai({ baseURL: "https://api.openai.com/v1", model: "x" })).toThrow(HunchError);
    expect(() => hunch.teacher.openai({ baseURL: "http://localhost:11434/v1", model: "x" })).not.toThrow();
  });

  test("distill aggregates samples into soft labels", async () => {
    let n = 0;
    const fake = hunch.teacher.openai({
      baseURL: "http://localhost:1/v1",
      model: "fake",
      fetch: (async () => {
        const team = n++ % 4 === 3 ? "shipping" : "payments";
        const content = JSON.stringify({ team, urgent: true, severity: 2, people: [{ label: "person", text: "Ana" }] });
        return new Response(JSON.stringify({ choices: [{ message: { content } }] }));
      }) as unknown as typeof fetch,
    });
    const [row] = await hunch.distill(fake, Triage.questions, ["Ana was charged twice"], { samples: 4, concurrency: 1 });
    expect((row.answers.team as any).probabilities).toEqual({ payments: 0.75, shipping: 0.25 });
    expect(row.answers.urgent).toBe(1);
  });
});

describe("generate", () => {
  test("invents inputs, then labels them", async () => {
    let k = 0;
    const fake = hunch.teacher.openai({
      baseURL: "http://localhost:1/v1",
      model: "fake",
      fetch: (async (_url: string, init: { body: string }) => {
        const body = JSON.parse(init.body);
        const props = body.response_format.json_schema.schema.properties;
        const content = props.inputs ? JSON.stringify({ inputs: [`case ${k++}`, `case ${k++}`] }) : JSON.stringify({ team: "shipping", urgent: false, severity: 0, people: [] });
        return new Response(JSON.stringify({ choices: [{ message: { content } }] }));
      }) as unknown as typeof fetch,
    });
    const rows = await hunch.generate(fake, Triage.questions, { count: 5, batch: 2, concurrency: 1 });
    expect(rows).toHaveLength(5);
    expect(new Set(rows.map((r) => r.state)).size).toBe(5);
    expect((rows[0].answers.team as { probabilities: Record<string, number> }).probabilities.shipping).toBe(1);
  });
});

describe.skipIf(!hasModel)("model", () => {
  test("decide returns Jev-shaped typed answers", async () => {
    const model = await hunch.load(MODEL);
    const a = await Triage.ask(model, { subject: "Charged twice", body: "Ana here, I was charged twice for my order" });
    expect(a.team.type).toBe("choice");
    expect(["payments", "shipping"]).toContain(a.team.choice);
    expect(a.urgent.noul).toBeGreaterThanOrEqual(0);
    expect(a.severity.score).toBeGreaterThanOrEqual(0);
    expect(Array.isArray(a.people.spans)).toBe(true);
    expect(a.extra.id).toMatch(/^dec-/);
  });

  test("tool calls fit the schema; embeddings are unit vectors", async () => {
    const model = await hunch.load(MODEL);
    const tools = [{ name: "get_weather", description: "Get the weather for a city.", parameters: { type: "object", properties: { city: { type: "string" } }, required: ["city"] } }];
    const r = await model.call("What's the weather in Lagos?", tools, { requireCall: true });
    expect(r.calls[0].name).toBe("get_weather");
    expect(typeof r.calls[0].arguments.city).toBe("string");
    const [e] = await model.embed(["hello world"]);
    expect(e.length).toBe(3072);
    expect(Math.abs(Math.hypot(...e) - 1)).toBeLessThan(1e-3);
  }, 120_000);

  test("train (LoRA), warn on fallback, save and reload", async () => {
    const { task, rows } = ds("ticket-triage");
    const T = hunch.task(task.questions as typeof task.questions, "ticket-triage");
    const losses: number[] = [];
    const tuned = await hunch.train({ base: MODEL, task: T, data: rows.slice(0, 24), epochs: 1, batchSize: 4, validation: 0.2, skipBaseline: true, onProgress: (p) => void losses.push(p.loss) });
    expect(tuned.report.train_examples).toBeGreaterThan(10);
    expect(losses.length).toBeGreaterThan(2);
    expect(losses[losses.length - 1]).toBeLessThan(losses[0]);
    const extra = hunch.task({ ...T.questions, mood: q.choice("Mood?", { happy: "", angry: "" }) });
    const a = await extra.ask(tuned, rows[0].state);
    expect(a.extra.warnings.map((w) => w.code)).toContain("ZERO_SHOT_FALLBACK");
    await expect(extra.ask(tuned, rows[0].state, { strict: true })).rejects.toThrow(HunchError);
    const again = await hunch.load(tuned.toBytes());
    expect(Object.keys(again.info.tasks)).toEqual(["ticket-triage"]);
    expect(again.info.adapter?.rank).toBe(16);
  }, 1_200_000);

  test("feedback loop records and corrects", async () => {
    const model = await hunch.load(MODEL);
    const log = hunch.feedback();
    const r = await Triage.ask(model, "my parcel never arrived", { log });
    await log.correct(r.extra.id, { team: "shipping" });
    const data = await log.dataset();
    expect(data).toHaveLength(1);
    expect(data[0].answers.team).toBe("shipping");
  });
});
