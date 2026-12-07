// ---------------------------------------------------------------------------------------------
// Stable, readable data-testid on every UI element, so a person can point at any part of the
// page ("data.lab-card.lq-team.opt-payments") when reporting a fix.
//
// Ids are derived, not hand-written: the page re-renders often, so each id comes from where the
// element sits (its nearest named scope) and what it is (class, label, text, JSON path). Same
// content → same id after every re-render. Elements that already have a data-testid keep it.
//
// Inspector: add ?testids to the URL, press Alt+Shift+T, or use "Test IDs" in the top bar.
// Hover shows the id; Alt+click (or press C while hovering) copies it.
// ---------------------------------------------------------------------------------------------

const ATTR = "data-testid";
/** Ids we assigned (so we can recompute them when content changes). */
const AUTO = "data-testid-auto";

/** Elements that start a new naming scope: their descendants are named relative to them. */
const SCOPES = [
  "top", "rail", "tabs", "head", "split", "pane", "snippet-pane", "answer",
  "dt", "explain2", "anatomy", "an-panel", "restored", "mm", "ready", "rd-card", "train-box", "train-settings", "dt-bar",
  "lab", "lab-list", "lab-card", "lab-state", "lq", "tbl-pane", "je", "jt", "jn", "dlg", "role-tip", "curve", "metrics", "cm",
];
const SCOPE_SEL = SCOPES.map((c) => `.${c}`).join(",");

/** Never tag inside these: per-character highlight layers and code blocks would add thousands of ids. */
const SKIP_INSIDE = ".je-code, .je-gutter, pre.jsonv, code.jsonv, pre.snippet, .jn-prev, .an-code, svg";

const INTERACTIVE = "button, a, input, textarea, select, summary, label, option, details, [role], [tabindex], mark, th, td, tr, table, h1, h2, h3, h4";

const slug = (s: string, max = 28) =>
  s
    .normalize("NFKD")
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, max)
    .replace(/-+$/, "");

/** What kind of thing the element is: its first meaningful class, else its tag. */
function kind(el: Element): string {
  for (const c of el.classList) if (!/^(on|active|done|sugg|bad|ok|low|good|err|warn|has-|link-on|r-|j-|flash|invalid|unknown|pending|selected)/.test(c)) return c;
  return el.tagName.toLowerCase();
}

/** Visible label text: a bold title if there is one, without key hints, badges and notes. */
function label(el: Element): string {
  const title = el.querySelector(":scope > strong, :scope > b");
  if (title && el.matches("button, a, summary, label")) return title.textContent ?? "";
  let out = "";
  for (const n of el.childNodes) {
    if (n.nodeType === Node.TEXT_NODE) out += n.textContent;
    else if (n instanceof Element && !n.matches("kbd, small, em, .sw, sub, input, select, textarea")) out += ` ${label(n)} `;
  }
  // Symbols only (←, ×): fall back to the tooltip.
  return slug(out) ? out.trim() : el.getAttribute("title") ?? el.getAttribute("aria-label") ?? "";
}

/** Text-derived keys drop counts ("Train on 300 rows" → "train-on-rows") so ids survive data changes. */
const textKey = (t: string) => {
  const k = slug(t, 40);
  const words = k.split("-").filter((w) => !/^\d+$/.test(w));
  return words.length ? words.join("-").slice(0, 28).replace(/-+$/, "") : k;
};

/** A short distinguishing key: JSON path, linked name, label, or visible text. */
function key(el: Element): string {
  const d = (el as HTMLElement).dataset;
  if (d.path !== undefined) return slug(d.path.replace(/^\//, "").replace(/\//g, "."), 48) || "root";
  if (el.classList.contains("lq") || el.classList.contains("rd-card")) return slug(el.querySelector("b")?.textContent ?? "");
  if (el.classList.contains("lab-item")) return el.querySelector(".num")?.textContent ?? "";
  // The card's identity shouldn't change as you move between rows.
  if (el.classList.contains("lab-card")) return "";
  if (el.classList.contains("je") && d.editor) return d.editor;
  if (d.link) return slug(d.link.split(":").slice(1).join("-"));
  const aria = el.getAttribute("aria-label");
  if (aria) return slug(aria);
  if (el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement || el instanceof HTMLSelectElement)
    return slug(el.getAttribute("placeholder") ?? el.closest("label")?.firstChild?.textContent ?? el.name ?? "");
  if (el.matches("button, a, summary, label, option, th, h1, h2, h3, h4, b, strong, kbd, .chip, .fchip, .opt, .rd-bar, .span-chip, .mini"))
    return textKey(label(el));
  return "";
}

function scopeOf(el: Element): Element | null {
  return el.parentElement?.closest(SCOPE_SEL) ?? null;
}

function idFor(el: Element, scopeId: string, used: Map<string, number>): string {
  const k = key(el);
  const base = `${scopeId}.${kind(el)}${k ? `-${k}` : ""}`;
  const n = (used.get(base) ?? 0) + 1;
  used.set(base, n);
  return n === 1 ? base : `${base}-${n}`;
}

/** Tags every UI element under `root` (and open dialogs / the role tooltip). */
export function tagAll() {
  const roots = [document.getElementById("app"), ...document.querySelectorAll("dialog.dlg, .role-tip")].filter(Boolean) as Element[];
  const used = new Map<string, number>();
  const scopeIds = new Map<Element, string>();
  for (const root of roots) {
    const rootId = root.id === "app" ? "app" : (root as HTMLElement).dataset.testid && !root.hasAttribute(AUTO) ? (root as HTMLElement).dataset.testid! : `${kind(root)}${key(root) ? `-${key(root)}` : ""}`;
    if (root.id !== "app" && (!root.hasAttribute(ATTR) || root.hasAttribute(AUTO))) root.setAttribute(ATTR, rootId), root.setAttribute(AUTO, "");
    scopeIds.set(root, root.getAttribute(ATTR) ?? rootId);
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT, {
      acceptNode: (n) => ((n as Element).matches(SKIP_INSIDE) ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT),
    });
    for (let n = walker.nextNode() as Element | null; n; n = walker.nextNode() as Element | null) {
      const isScope = n.matches(SCOPE_SEL);
      if (!isScope && !n.matches(INTERACTIVE) && !n.classList.length) continue;
      const sc = scopeOf(n);
      const scopeId = (sc && scopeIds.get(sc)) ?? scopeIds.get(root)!;
      // Respect ids written by hand; recompute the ones we assigned (content may have changed).
      if (n.hasAttribute(ATTR) && !n.hasAttribute(AUTO)) {
        if (isScope) scopeIds.set(n, n.getAttribute(ATTR)!);
        continue;
      }
      const id = idFor(n, scopeId === "app" ? "" : scopeId, used).replace(/^\./, "");
      if (n.getAttribute(ATTR) !== id) n.setAttribute(ATTR, id);
      n.setAttribute(AUTO, "");
      if (isScope) scopeIds.set(n, id);
    }
  }
}

// ---------------------------------------------------------------------------------------------
// keep tags current, and the inspector
// ---------------------------------------------------------------------------------------------
let scheduled = 0;
let tagging = false;
function schedule() {
  if (scheduled || tagging) return;
  scheduled = requestAnimationFrame(() => {
    scheduled = 0;
    tagging = true;
    tagAll();
    // our own attribute writes trigger the observer: ignore that echo
    observer.takeRecords();
    tagging = false;
  });
}
const observer = new MutationObserver(schedule);

let inspecting = false;
let badge: HTMLElement | undefined;
let box: HTMLElement | undefined;
let hovered: HTMLElement | null = null;

function ensureOverlay() {
  if (badge) return;
  badge = document.body.appendChild(Object.assign(document.createElement("div"), { className: "tid-badge" }));
  box = document.body.appendChild(Object.assign(document.createElement("div"), { className: "tid-box" }));
  badge.setAttribute("data-testid-ignore", "");
  box.setAttribute("data-testid-ignore", "");
}

function toast(msg: string) {
  const t = document.body.appendChild(Object.assign(document.createElement("div"), { className: "tid-toast", textContent: msg }));
  setTimeout(() => t.remove(), 1800);
}

async function copy(id: string) {
  try {
    await navigator.clipboard.writeText(id);
  } catch {
    const ta = document.body.appendChild(document.createElement("textarea"));
    ta.value = id;
    ta.select();
    document.execCommand("copy");
    ta.remove();
  }
  toast(`Copied ${id}`);
}

function onMove(e: MouseEvent) {
  const el = (e.target as Element | null)?.closest?.(`[${ATTR}]`) as HTMLElement | null;
  hovered = el;
  if (!el || !badge || !box) return;
  const r = el.getBoundingClientRect();
  Object.assign(box.style, { display: "block", left: `${r.left}px`, top: `${r.top}px`, width: `${r.width}px`, height: `${r.height}px` });
  badge.textContent = el.getAttribute(ATTR);
  badge.style.display = "block";
  const bw = badge.offsetWidth;
  badge.style.left = `${Math.max(4, Math.min(r.left, innerWidth - bw - 4))}px`;
  badge.style.top = `${r.top > 26 ? r.top - 24 : r.bottom + 4}px`;
}

function onClick(e: MouseEvent) {
  if (!e.altKey || !hovered) return;
  e.preventDefault();
  e.stopPropagation();
  copy(hovered.getAttribute(ATTR)!);
}

function onKey(e: KeyboardEvent) {
  const t = e.target as HTMLElement;
  if ((e.key === "c" || e.key === "C") && !e.altKey && !e.metaKey && !e.ctrlKey && hovered && !t.closest("input, textarea, select, [contenteditable]")) {
    e.preventDefault();
    copy(hovered.getAttribute(ATTR)!);
  }
}

export function setInspector(on: boolean) {
  inspecting = on;
  document.documentElement.classList.toggle("tid-on", on);
  if (on) {
    ensureOverlay();
    tagAll();
    window.addEventListener("mousemove", onMove, true);
    window.addEventListener("click", onClick, true);
    window.addEventListener("keydown", onKey, true);
    toast("Test IDs on: hover to see, Alt+click or C to copy");
  } else {
    window.removeEventListener("mousemove", onMove, true);
    window.removeEventListener("click", onClick, true);
    window.removeEventListener("keydown", onKey, true);
    if (badge) badge.style.display = "none";
    if (box) box.style.display = "none";
    hovered = null;
  }
  const u = new URL(location.href);
  if (on) u.searchParams.set("testids", "");
  else u.searchParams.delete("testids");
  history.replaceState(null, "", u.toString().replace("testids=", "testids"));
}
export const inspectorOn = () => inspecting;

export function startTestIds() {
  observer.observe(document.body, { childList: true, subtree: true, characterData: true });
  schedule();
  window.addEventListener("keydown", (e: KeyboardEvent) => {
    if (e.altKey && e.shiftKey && e.code === "KeyT") {
      e.preventDefault();
      setInspector(!inspecting);
    }
  });
  if (new URLSearchParams(location.search).has("testids")) setInspector(true);
}
