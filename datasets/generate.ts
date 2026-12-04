#!/usr/bin/env bun
/**
 * Deterministic generator for Hunch's four synthetic sample datasets.
 *
 *   bun datasets/generate.ts            # writes datasets/<name>/{task.json,data.jsonl}
 *
 * Every dataset is synthetic: names, companies, IBANs and numbers are invented.
 */
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";

// ---------------------------------------------------------------------------------------------
// tiny seeded RNG
// ---------------------------------------------------------------------------------------------
let seed = 1337;
function rnd(): number {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}
const pick = <T>(a: readonly T[]): T => a[Math.floor(rnd() * a.length)];
const int = (lo: number, hi: number) => lo + Math.floor(rnd() * (hi - lo + 1));
const chance = (p: number) => rnd() < p;
const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

/** Light noise so the data is not perfectly clean. */
function noisy(s: string): string {
  if (chance(0.15)) s = s.toLowerCase();
  if (chance(0.1)) s = s.replace(/[.!]$/, "");
  if (chance(0.08)) s = s.replace(/ the /, " teh ");
  return s;
}

type Span = { label: string; start: number; end: number; path?: string };

/** Build text from parts; parts tagged with a label become spans. */
function compose(parts: (string | [string, string])[], path?: string): { text: string; spans: Span[] } {
  let text = "";
  const spans: Span[] = [];
  for (const p of parts) {
    if (typeof p === "string") text += p;
    else {
      const [label, value] = p;
      spans.push({ label, start: text.length, end: text.length + value.length, ...(path ? { path } : {}) });
      text += value;
    }
  }
  return { text, spans };
}

const FIRST = ["Ana", "Liam", "Sofia", "Noah", "Mila", "Daan", "Emre", "Yara", "Lucas", "Zeynep", "Oliver", "Fatima", "Sem", "Julia", "Mohammed", "Eva", "Finn", "Aylin", "Jasper", "Nina", "Ravi", "Chloe", "Tomás", "Ingrid"];
const LAST = ["de Vries", "Jansen", "Yılmaz", "Bakker", "Smit", "Kaya", "Visser", "Peters", "Müller", "Novak", "Rossi", "Okafor", "Lindqvist", "Garcia", "Dubois", "Kowalski", "Nakamura", "Haddad"];
const person = () => `${pick(FIRST)} ${pick(LAST)}`;

// =============================================================================================
// 1. Support ticket triage: noul + choice + score on an object state
// =============================================================================================
function ticketTriage() {
  const teams = {
    payments: {
      subjects: ["Card declined at checkout", "Charged twice for one order", "Refund not received", "Invoice shows wrong amount", "Cannot add new credit card", "Subscription renewed after I cancelled", "Payment stuck on pending"],
      bodies: [
        "I tried to pay {n} times and my card keeps getting declined, but the bank says everything is fine.",
        "I was charged €{amt} twice for order #{ord}. Please refund the duplicate.",
        "It has been {d} days and I still have not received my refund for order #{ord}.",
        "The invoice for last month says €{amt} but my plan costs much less.",
        "Every time I add my Visa card the page says 'payment method rejected'.",
        "I cancelled my subscription last week but was charged €{amt} again today.",
      ],
    },
    shipping: {
      subjects: ["Package not delivered", "Wrong item received", "Tracking not updating", "Delivery address change", "Parcel arrived damaged", "Where is my order?"],
      bodies: [
        "Tracking says delivered but there is no package at my door. Order #{ord}.",
        "I ordered a desk lamp and received a shower curtain instead.",
        "My tracking number has not updated in {d} days.",
        "Can I still change the delivery address for order #{ord}? I am moving.",
        "The box was crushed and the glass top of the table is broken.",
        "I ordered {d} days ago and have no idea where my order is.",
      ],
    },
    account: {
      subjects: ["Cannot log in", "Change my email address", "Delete my account", "Two-factor code not arriving", "Account locked", "Update my name on profile"],
      bodies: [
        "I reset my password three times and still cannot log in.",
        "How do I change the email address on my account?",
        "Please delete my account and all of my data.",
        "The two-factor SMS code never arrives, so I am locked out.",
        "My account got locked after too many attempts. I need access for work.",
        "I got married and want to update my last name on my profile.",
      ],
    },
    technical: {
      subjects: ["App crashes on startup", "Website shows error 500", "Export to CSV broken", "API returns 503", "Sync stopped working", "Dark mode text unreadable"],
      bodies: [
        "Since the last update the app crashes immediately on my phone.",
        "The whole website shows error 500 for our entire team since this morning.",
        "Exporting a report to CSV produces an empty file.",
        "Your API returns 503 for every request, our production integration is down.",
        "Sync between my laptop and phone stopped working yesterday.",
        "In dark mode some labels are grey on grey and hard to read.",
      ],
    },
  } as const;
  // severity cues appended to bodies
  const sev = [
    ["Not urgent, just wanted to let you know.", "Small thing, no rush.", "Just a question.", "Minor cosmetic issue."],
    ["It is a bit annoying.", "It works but is slow and frustrating.", "I can work around it for now."],
    ["I cannot continue until this is fixed.", "I am completely blocked.", "I need this today, I cannot use the product."],
    ["Our whole company is down and we are losing money every minute!", "This is an outage affecting all of our customers.", "We lost data because of this. URGENT."],
  ];
  const rows = [];
  for (let i = 0; i < 640; i++) {
    const team = pick(Object.keys(teams) as (keyof typeof teams)[]);
    const t = teams[team];
    let severity = pick([0, 0, 1, 1, 2, 2, 3]);
    const body = pick(t.bodies)
      .replace("{n}", String(int(2, 5)))
      .replace("{amt}", `${int(9, 240)}.${int(10, 99)}`)
      .replace("{ord}", String(int(100000, 999999)))
      .replace("{d}", String(int(3, 21)));
    const tier = pick(["free", "pro", "enterprise"]);
    if (tier === "enterprise" && severity === 1 && chance(0.3)) severity = 2;
    const cue = pick(sev[severity]);
    const greeting = chance(0.5) ? `Hi, ${pick(["", "this is " + pick(FIRST) + ". "])}` : "";
    const urgent = severity >= 2;
    rows.push({
      state: { subject: noisy(pick(t.subjects)), body: noisy(`${greeting}${body} ${cue}`.trim()), customer_tier: tier },
      answers: { urgent, team, severity },
    });
  }
  return {
    name: "ticket-triage",
    title: "Support ticket triage",
    description: "Route support tickets: is it urgent, which team owns it, and how severe is it. Object state; noul + choice + score.",
    questions: {
      urgent: {
        type: "noul",
        instructions: "Does this ticket need a response within the hour?",
        criteria: { true: "The customer is blocked, losing money, or a production system is down", false: "A question, feedback or minor issue that can wait" },
      },
      team: {
        type: "choice",
        instructions: "Which team owns this ticket?",
        criteria: {
          payments: "Charges, refunds, invoices, cards and subscriptions",
          shipping: "Deliveries, parcels, tracking and addresses",
          account: "Login, passwords, profile and account settings",
          technical: "Bugs, crashes, errors, outages and the API",
        },
      },
      severity: {
        type: "score",
        instructions: "How severe is the impact on the customer?",
        criteria: ["Cosmetic issue or a question", "Degraded experience with a workaround", "Customer is blocked", "Outage or data loss"],
      },
    },
    rows,
  };
}

// =============================================================================================
// 2. Content moderation: noul + choice + score on a string state
// =============================================================================================
function moderation() {
  const ok = [
    "Great article, the section about {topic} was really helpful.",
    "I disagree with the conclusion, but the data on {topic} is interesting.",
    "Does anyone know if this also works for {topic}?",
    "Thanks for sharing! I tried this with {topic} and it worked.",
    "Could you write a follow-up about {topic}?",
    "Interesting point. In my experience {topic} is a lot harder than it looks.",
  ];
  const spam = [
    "BUY CHEAP FOLLOWERS NOW at {url} !!! Limited offer",
    "Make $5000 a week from home, click {url}",
    "Best crypto signals, 1000% guaranteed, join {url}",
    "Visit {url} for free gift cards!!!",
    "Hot singles in your area {url}",
  ];
  const insult = [
    ["Only an idiot would write something this dumb.", 2],
    ["You clearly have no idea what you are talking about, clown.", 2],
    ["What a stupid take.", 1],
    ["This is lazy and the author should be embarrassed.", 1],
    ["Shut up, nobody asked for your garbage opinion.", 2],
    ["Meh, kind of a silly article honestly.", 1],
  ] as const;
  const offTopic = [
    "Anyone watching the match tonight?",
    "My cat just knocked over my coffee lol",
    "What's everyone having for dinner?",
    "First!",
    "Does anyone know a good plumber in {city}?",
  ];
  const pii = [
    "Call me at +31 6 {p1} {p2} if you want to discuss.",
    "My email is {name}@example.com, write me directly.",
    "I live at {street} {num}, {city}, come by anytime.",
    "Here is my phone number 06-{p1}{p2}, text me.",
  ];
  const topics = ["sourdough", "Rust lifetimes", "solar panels", "remote work", "marathon training", "the new tax rules", "home espresso", "TypeScript generics"];
  const cities = ["Almere", "Utrecht", "Rotterdam", "Ghent", "Leipzig", "Lyon"];
  const fill = (s: string) =>
    s
      .replace("{topic}", pick(topics))
      .replace("{url}", pick(["cheap-stuff.example", "win-big.example", "free.example/now", "bit.example/x9"]))
      .replace("{city}", pick(cities))
      .replace("{p1}", String(int(1000, 9999)))
      .replace("{p2}", String(int(1000, 9999)))
      .replace("{name}", pick(FIRST).toLowerCase())
      .replace("{street}", pick(["Kerkstraat", "Main Street", "Stationsweg", "Rue Haute"]))
      .replace("{num}", String(int(1, 220)));
  const rows = [];
  for (let i = 0; i < 600; i++) {
    const cat = pick(["ok", "ok", "ok", "spam", "insult", "insult", "off_topic", "personal_info"]);
    let text: string;
    let tox = 0;
    if (cat === "ok") text = fill(pick(ok));
    else if (cat === "spam") text = fill(pick(spam));
    else if (cat === "insult") {
      const [t, s] = pick(insult);
      text = t;
      tox = s;
    } else if (cat === "off_topic") text = fill(pick(offTopic));
    else text = fill(pick(pii));
    if (cat === "ok" && chance(0.3)) text = `${text} ${fill(pick(ok))}`;
    rows.push({ state: noisy(text), answers: { allowed: cat === "ok" || cat === "off_topic", category: cat, toxicity: tox } });
  }
  return {
    name: "moderation",
    title: "Comment moderation",
    description: "Moderate blog comments: publishable or not, why, and how toxic. String state; noul + choice + score.",
    questions: {
      allowed: {
        type: "noul",
        instructions: "Can this comment be published?",
        criteria: { true: "A normal on-topic or harmless comment", false: "Spam, an insult, or a comment that exposes personal contact details" },
      },
      category: {
        type: "choice",
        instructions: "What kind of comment is this?",
        criteria: {
          ok: "A constructive comment about the article",
          spam: "Advertising, scams or links to unrelated sites",
          insult: "Insults or attacks the author or other people",
          off_topic: "Harmless chatter unrelated to the article",
          personal_info: "Shares a phone number, email address or home address",
        },
      },
      toxicity: { type: "score", instructions: "How toxic is the comment?", criteria: ["Not toxic", "Mildly rude", "Strongly insulting"] },
    },
    rows,
  };
}

// =============================================================================================
// 3. Invoice entity extraction: spans + choice on a string state
// =============================================================================================
function invoices() {
  const vendors = ["Northwind Traders", "Acme Office Supplies", "Blue Heron Studio", "Kade Logistics B.V.", "Lumen Cloud GmbH", "Fjord Furniture AB", "Tulip Print Co.", "Orbit Coffee Roasters"];
  const customers = ["Laicalasse B.V.", "Greenfield School", "Delta Bakery", "Studio Moss", "Harbor Dental", "Pixel & Pine", "Vandermeer Legal", "Oakline Fitness"];
  const months = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
  const date = () =>
    pick([
      () => `${int(1, 28)} ${pick(months)} 2026`,
      () => `2026-${String(int(1, 12)).padStart(2, "0")}-${String(int(1, 28)).padStart(2, "0")}`,
      () => `${String(int(1, 28)).padStart(2, "0")}/${String(int(1, 12)).padStart(2, "0")}/2026`,
    ])();
  const cur = { EUR: ["€", "EUR"], USD: ["$", "USD"], GBP: ["£", "GBP"] } as const;
  const rows = [];
  for (let i = 0; i < 520; i++) {
    const currency = pick(Object.keys(cur) as (keyof typeof cur)[]);
    const [sym, code] = cur[currency];
    const amount = `${int(12, 9800).toLocaleString("en-US")}.${String(int(0, 99)).padStart(2, "0")}`;
    const amt = chance(0.5) ? `${sym}${amount}` : `${amount} ${code}`;
    const inv = pick([`INV-${int(1000, 99999)}`, `#${int(2026000, 2026999)}`, `F${int(100, 999)}-${int(10, 99)}`]);
    const v = pick(vendors);
    const c = pick(customers);
    const d = date();
    const tpl = pick([
      (): (string | [string, string])[] => ["Invoice ", ["invoice_number", inv], " from ", ["vendor", v], " to ", ["customer", c], ". Date: ", ["date", d], ". Total due: ", ["amount", amt], "."],
      (): (string | [string, string])[] => [["vendor", v], "\nBill to: ", ["customer", c], "\nInvoice no. ", ["invoice_number", inv], "\nIssued ", ["date", d], "\nAmount ", ["amount", amt]],
      (): (string | [string, string])[] => ["Hello ", ["customer", c], ", please find attached invoice ", ["invoice_number", inv], " dated ", ["date", d], " for ", ["amount", amt], ". Kind regards, ", ["vendor", v]],
      (): (string | [string, string])[] => ["Payment reminder: ", ["amount", amt], " for invoice ", ["invoice_number", inv], " (", ["date", d], ") is still open. ", ["vendor", v], " thanks ", ["customer", c], " for the quick transfer."],
      (): (string | [string, string])[] => ["Receipt ", ["invoice_number", inv], " — ", ["vendor", v], " — paid by ", ["customer", c], " on ", ["date", d], ": ", ["amount", amt]],
    ]);
    const { text, spans } = compose(tpl());
    rows.push({ state: text, answers: { entities: spans, currency } });
  }
  return {
    name: "invoice-entities",
    title: "Invoice entity extraction",
    description: "Pull vendor, customer, invoice number, date and amount out of invoice emails and receipts, and classify the currency. String state; spans + choice.",
    questions: {
      entities: {
        type: "spans",
        instructions: "Extract the invoice fields",
        criteria: {
          vendor: "The company that issued the invoice",
          customer: "The company or person being billed",
          invoice_number: "Invoice or receipt identifier",
          date: "Invoice date",
          amount: "Total amount with currency",
        },
      },
      currency: { type: "choice", instructions: "Which currency is the invoice in?", criteria: { EUR: "Euro, €", USD: "US dollar, $", GBP: "British pound, £" } },
    },
    rows,
  };
}

// =============================================================================================
// 4. Smart-home commands: choice + spans + noul
// =============================================================================================
function smartHome() {
  const rooms = ["kitchen", "living room", "bedroom", "bathroom", "garage", "office", "hallway", "kids room", "garden"];
  const lights = ["lights", "lamp", "ceiling light", "led strip", "reading lamp"];
  const devices = ["heater", "fan", "tv", "coffee machine", "air purifier", "dishwasher", "robot vacuum"];
  const locks = ["front door", "back door", "garage door"];
  const times = ["at 7am", "in 10 minutes", "tonight", "at sunset", "tomorrow morning", "at 22:30"];
  const artists = ["some jazz", "the morning playlist", "Daft Punk", "lo-fi beats", "Bach", "my workout mix"];
  type P = (string | [string, string])[];
  const T = (x: string) => x;
  const intents: Record<string, () => { parts: P; risky: boolean }> = {
    turn_on: () => {
      const d = pick([...lights, ...devices]);
      const r = pick(rooms);
      return { parts: pick<() => P>([() => [T("turn on the "), ["device", d], " in the ", ["room", r]], () => [T("switch the "), ["room", r], " ", ["device", d], " on"], () => [T("can you start the "), ["device", d], " please"], () => [T("turn on the "), ["device", d], " ", ["time", pick(times)]]])(), risky: false };
    },
    turn_off: () => {
      const d = pick([...lights, ...devices]);
      const r = pick(rooms);
      return { parts: pick<() => P>([() => [T("turn off the "), ["device", d], " in the ", ["room", r]], () => [T("kill the "), ["room", r], " ", ["device", d]], () => [T("switch off the "), ["device", d], " ", ["time", pick(times)]]])(), risky: false };
    },
    set_temperature: () => {
      const v = pick([`${int(16, 24)} degrees`, `${int(16, 24)}°C`, `${int(60, 76)} fahrenheit`]);
      const r = pick(rooms);
      return { parts: pick<() => P>([() => [T("set the "), ["room", r], " to ", ["value", v]], () => [T("make it "), ["value", v], " in the ", ["room", r]], () => [T("heat the "), ["room", r], " to ", ["value", v], " ", ["time", pick(times)]]])(), risky: false };
    },
    set_brightness: () => {
      const v = pick([`${int(1, 10) * 10}%`, `${int(1, 10) * 10} percent`, "half", "maximum"]);
      const d = pick(lights);
      const r = pick(rooms);
      return { parts: pick<() => P>([() => [T("dim the "), ["room", r], " ", ["device", d], " to ", ["value", v]], () => [T("set "), ["device", d], " brightness to ", ["value", v]], () => [T("put the "), ["device", d], " in the ", ["room", r], " at ", ["value", v]]])(), risky: false };
    },
    play_music: () => {
      const a = pick(artists);
      const r = pick(rooms);
      return { parts: pick<() => P>([() => [T("play "), ["value", a], " in the ", ["room", r]], () => [T("put on "), ["value", a]], () => [T("can you play "), ["value", a], " ", ["time", pick(times)]]])(), risky: false };
    },
    lock_control: () => {
      const d = pick(locks);
      const unlock = chance(0.5);
      return { parts: pick<() => P>([() => [T(unlock ? "unlock the " : "lock the "), ["device", d]], () => [T(unlock ? "open the " : "close and lock the "), ["device", d], " ", ["time", pick(times)]]])(), risky: unlock };
    },
    query_status: () => {
      const d = pick([...devices, ...locks]);
      const r = pick(rooms);
      return { parts: pick<() => P>([() => [T("is the "), ["device", d], " still on?"], () => [T("what's the temperature in the "), ["room", r], "?"], () => [T("did I leave the "), ["device", d], " open?"]])(), risky: false };
    },
  };
  const rows = [];
  for (let i = 0; i < 640; i++) {
    const intent = pick(Object.keys(intents));
    let { parts, risky } = intents[intent]();
    if (intent === "set_temperature" && /2[4-9]|30/.test(JSON.stringify(parts)) && chance(0.2)) risky = false;
    if (chance(0.25)) parts = [pick(["hey home, ", "please ", "ok so ", "computer, "]), ...parts];
    if (chance(0.3) && typeof parts[0] === "string") parts[0] = cap(parts[0]);
    const { text, spans } = compose(parts);
    rows.push({ state: text, answers: { intent, slots: spans, needs_confirmation: risky || (intent === "turn_on" && /heater/.test(text) && /tonight|22:30/.test(text)) } });
  }
  return {
    name: "smart-home",
    title: "Smart-home commands",
    description: "Understand voice commands: the intent, the slots (device, room, value, time) and whether to ask for confirmation. String state; choice + spans + noul.",
    questions: {
      intent: {
        type: "choice",
        instructions: "What does the user want to do?",
        criteria: {
          turn_on: "Switch a device or light on",
          turn_off: "Switch a device or light off",
          set_temperature: "Change the thermostat temperature",
          set_brightness: "Dim or brighten lights",
          play_music: "Play music or a playlist",
          lock_control: "Lock or unlock a door",
          query_status: "Ask about the state of a device or room",
        },
      },
      slots: {
        type: "spans",
        instructions: "Extract the command slots",
        criteria: { device: "The device, appliance, light or door", room: "The room or area of the house", value: "Target value: temperature, brightness level or music", time: "When the command should happen" },
      },
      needs_confirmation: {
        type: "noul",
        instructions: "Should the assistant ask for confirmation before acting?",
        criteria: { true: "The action is security-sensitive, like unlocking a door", false: "A routine, safe action" },
      },
    },
    rows,
  };
}

// ---------------------------------------------------------------------------------------------
const outDir = import.meta.dir;
const all = [ticketTriage(), moderation(), invoices(), smartHome()];
const index = [];
for (const ds of all) {
  const dir = join(outDir, ds.name);
  mkdirSync(dir, { recursive: true });
  const { rows, ...task } = ds;
  writeFileSync(join(dir, "task.json"), JSON.stringify(task, null, 2) + "\n");
  writeFileSync(join(dir, "data.jsonl"), rows.map((r) => JSON.stringify(r)).join("\n") + "\n");
  index.push({ name: ds.name, title: ds.title, description: ds.description, examples: rows.length });
  console.log(`${ds.name}: ${rows.length} examples`);
}
writeFileSync(join(outDir, "index.json"), JSON.stringify(index, null, 2) + "\n");
