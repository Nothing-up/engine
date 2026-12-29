// The `js` tool's sandbox, as the corpus builder runs it (19 November 2026).
//
// One process, many scripts: a JSON line in on stdin, a JSON line out on stdout. Each script runs in a fresh V8
// realm (`vm.createContext`) that holds the language's own built-ins (Math, BigInt, Date, Intl, RegExp, JSON, Array,
// Map, Set ...) and nothing of Node's: no require, no process, no fetch, no timers, no filesystem. The process
// itself runs under Node's permission model (`node --permission`), so even an escape from the realm cannot read a
// file or start a process.
//
// The result is the same text the browser's Web Worker gives back (ships/plans/ned-kelly-200m-plan-2026-11-19.md,
// "The result"): what the script printed, one line a print, then the value of its last expression; an error as
// `Error: <name>: <message>`; a script over its time as `Error: timed out after <ms> ms`; output over its cap cut
// with ` …[cut]`. The clock can be fixed (`now`, ms since the epoch) and Math.random seeded (`seed`), so a trace's
// result is reproducible from its own record.
//
//   {"id": "t1", "code": "37 * 41", "now": 1700000000000, "seed": 7}  ->  {"id": "t1", "ok": true, "text": "1517"}
//
// The page (20 November, Justin: "could we train it on something like randomising cards on the homepage"): a job
// may carry `page: {cards: [{id, title}], hidden?: [ids]}`, the cards the page lets a model arrange. The realm then
// holds `page`, a few actions on that list and nothing of the document:
//
//   page.cards()            the cards in their order now: [{id, title}], the hidden ones left out
//   page.order([a, b])      these first, in this order, the rest after as they were; a card is named by its id or its
//                           title (any case), or by a part of its title only one card has
//   page.shuffle()          a new random order (seeded, so a trace replays), never the one it had
//   page.hide(a), page.show(a), page.highlight(a)
//
// Each action returns a line saying what the page now shows ("order: New here, Leaderboard, ..."), so the model
// reads back what it did. The answer carries the page's final state (`page: {order, hidden, highlight}`), which the
// house applies to the cards marked movable and to nothing else: the script never touches the document.
//
// The logic engine (22 November, Justin: "have a small logic engine built in javascript, the 7m could call"): every
// realm holds `logic(program)`, which reads facts, rules and questions and returns what follows (`logicEngine` below
// says how). It is Boole's 1s and 0s and a finite slice of Frege's "every" and "some", so it always finishes.

//
// The units (26 November, Justin: "lets enforce units there as a primitive"): every realm holds `units`, a table of
// measures by dimension and old money (units.mjs says what it holds and what it refuses).

import readline from "node:readline";
import vm from "node:vm";

import { UNITS } from "./units.mjs";

const TIME_MS = 200;
const OUT_CHARS = 1000;

function show(v) {
  if (v === undefined) return undefined;
  if (v === null) return "null";
  if (typeof v === "string") return v;
  if (typeof v === "number" || typeof v === "boolean" || typeof v === "bigint") return String(v);
  if (typeof v === "function") return "[function]";
  if (typeof v.then === "function") return undefined; // a promise: what it prints is the result, not the promise
  if (typeof v === "symbol") return String(v);
  if (v instanceof Date) return isNaN(v.getTime()) ? "Invalid Date" : v.toISOString();
  if (v instanceof Map) v = Object.fromEntries(v);
  if (v instanceof Set) v = [...v];
  try {
    return JSON.stringify(v, (_, x) => (typeof x === "bigint" ? String(x) : x));
  } catch {
    return String(v);
  }
}

// The prelude every realm starts with: print/console.log, a fixed clock when asked, a seeded Math.random.
const PRELUDE = `
"use strict";
(() => {
  const show = (v) => {
    if (v === undefined) return undefined;
    if (v === null) return "null";
    if (typeof v === "string") return v;
    if (typeof v === "number" || typeof v === "boolean" || typeof v === "bigint") return String(v);
    if (typeof v === "function") return "[function]";
    if (typeof v.then === "function") return undefined;
    if (typeof v === "symbol") return String(v);
    if (v instanceof Date) return isNaN(v.getTime()) ? "Invalid Date" : v.toISOString();
    if (v instanceof Map) v = Object.fromEntries(v);
    if (v instanceof Set) v = [...v];
    try { return JSON.stringify(v, (_, x) => (typeof x === "bigint" ? String(x) : x)); } catch { return String(v); }
  };
  const out = [];
  const cfg = JSON.parse(globalThis.__cfg_json);
  delete globalThis.__cfg_json;
  const print = (...a) => { out.push(a.map((x) => (typeof x === "string" ? x : show(x))).join(" ")); };
  globalThis.print = print;
  globalThis.console = Object.freeze({ log: print, info: print, warn: print, error: print });
  Object.defineProperty(globalThis, "__nu_read__", {
    value: (hasVal, val) => {
      const last = hasVal ? show(val) : undefined;
      if (last !== undefined && !(out.length && val === undefined)) out.push(last);
      return JSON.stringify(out);
    },
    enumerable: false,
    configurable: false,
    writable: false,
  });
  if (cfg.now !== null) {
    const Real = Date;
    const NOW = cfg.now;
    class FixedDate extends Real {
      constructor(...a) { if (a.length === 0) super(NOW); else super(...a); }
      static now() { return NOW; }
    }
    FixedDate.UTC = Real.UTC; FixedDate.parse = Real.parse;
    globalThis.Date = FixedDate;
  }
  let s = (cfg.seed >>> 0) || 1;
  Math.random = () => { s = (s + 0x6d2b79f5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  globalThis.__page = cfg.page;
})();
`;

// The page's actions, added to a realm whose job carries a page. `__page` is the state the answer reads back.
const PAGE = `
"use strict";
(() => {
  const st = globalThis.__page;
  delete globalThis.__page;
  const all = st.cards.map((c) => ({ id: String(c.id), title: String(c.title) }));
  const byId = new Map(all.map((c) => [c.id, c]));
  const title = (id) => byId.get(id).title;
  const find = (name) => {
    const n = String(name).trim().toLowerCase();
    let hit = all.filter((c) => c.id.toLowerCase() === n || c.title.toLowerCase() === n);
    if (!hit.length) hit = all.filter((c) => c.title.toLowerCase().includes(n) || c.id.toLowerCase().includes(n));
    if (hit.length === 1) return hit[0].id;
    const names = all.map((c) => c.title).join(", ");
    if (!hit.length) throw new Error("no card called " + JSON.stringify(String(name)) + "; the cards are " + names);
    throw new Error(JSON.stringify(String(name)) + " could be " + hit.map((c) => c.title).join(" or "));
  };
  const shown = () => st.order.filter((id) => !st.hidden.includes(id));
  const say = () => "order: " + shown().map(title).join(", ") +
    (st.hidden.length ? "; hidden: " + st.hidden.map(title).join(", ") : "") +
    (st.highlight ? "; highlighted: " + title(st.highlight) : "");
  const page = {
    cards: () => shown().map((id) => ({ id, title: title(id) })),
    order(names) {
      if (!Array.isArray(names)) names = [names];
      const first = [];
      for (const nm of names) { const id = find(nm); if (!first.includes(id)) first.push(id); }
      st.order = first.concat(st.order.filter((id) => !first.includes(id)));
      st.changed = true;
      return say();
    },
    shuffle() {
      const was = st.order.join("|");
      for (let tries = 0; tries < 20; tries++) {
        const o = st.order.slice();
        for (let i = o.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [o[i], o[j]] = [o[j], o[i]]; }
        st.order = o;
        if (o.join("|") !== was || o.length < 2) break;
      }
      st.changed = true;
      return say();
    },
    hide(name) { const id = find(name); if (!st.hidden.includes(id)) st.hidden.push(id); st.changed = true; return say(); },
    show(name) { const id = find(name); st.hidden = st.hidden.filter((x) => x !== id); st.changed = true; return say(); },
    highlight(name) { st.highlight = find(name); st.changed = true; return say(); },
  };
  globalThis.page = Object.freeze(page);
  Object.defineProperty(globalThis, "__nu_page_json__", {
    value: () => JSON.stringify({ order: st.order, hidden: st.hidden, highlight: st.highlight, changed: st.changed }),
    enumerable: false,
    configurable: false,
    writable: false,
  });
})();
`;

// The logic engine, put into every realm as `logic(program)`. It runs inside the realm, so it is written to close over
// nothing of this module: the realm is given its source (`LOGIC`), not the function.
//
// A program is statements, one a line or ended with a full stop, read in lower case:
//
//   tom is a shearer                      a fact (shearer(tom)); "tom is not a sheep" is checked, not assumed
//   hours(tom, 43)   names_book           a fact with names and numbers, or a bare one
//   every shearer is a worker             a rule: if ?x is a shearer then ?x is a worker
//   no shearer is a sheep                 a check: a name that is both is a contradiction
//   if ?x is a shearer and hours(?x, ?h) and ?h > 40 and not ?x is a boss then ?x is owed overtime
//   ? tom is a worker    ? who is a worker    ? every shearer is a worker    ? some worker is not a shearer
//
// What follows is worked out to the end (every rule tried until nothing new follows, a rule with `not` only after
// what it denies is settled), and what is not given and does not follow is taken as false. The answer, one question
// a block: `yes: worker(tom)` with the steps that got there (`- worker(tom) from shearer(tom)`), `no: ... does not
// follow`, the names that fit, or a contradiction first. A statement it cannot read is `Error: LogicError: ...`.
function logicEngine() {
  "use strict";
  class LogicError extends Error {
    constructor(message) {
      super(message);
      this.name = "LogicError";
    }
  }
  const MAX_FACTS = 5000;
  const MAX_STEPS = 12;
  const MAX_NAMES = 20;
  const NAME = /^[a-z_][a-z0-9_]*$/;
  const TERM = /^(\?[a-z_][a-z0-9_]*|-?\d+(\.\d+)?|[a-z_][a-z0-9_]*)$/;
  const NUMBER = /^-?\d+(\.\d+)?$/;
  const CMP = /^(\S+)\s*(>=|<=|!=|=|>|<)\s*(\S+)$/;
  const isVar = (t) => t[0] === "?";
  const key = (pred, args) => (args.length ? pred + "(" + args.join(", ") + ")" : pred);
  const show = (s) => JSON.stringify(s.trim());

  const name = (words, where) => {
    const n = words.trim().replace(/^(an?|the) /, "").replace(/\s+/g, "_");
    if (!NAME.test(n)) throw new LogicError(where + ": " + show(words) + " is not a name");
    return n;
  };
  const term = (t, where) => {
    t = t.trim();
    if (!TERM.test(t)) throw new LogicError(where + ": " + show(t) + " is not a name, a number or a ?variable");
    return t;
  };
  // p(a, b) | p | S is a P | S is not a P | a > b, any of them after "not "
  const literal = (text, where) => {
    let s = text.trim();
    let neg = false;
    if (s.startsWith("not ")) {
      neg = true;
      s = s.slice(4).trim();
    }
    let m = CMP.exec(s);
    if (m && !s.includes("(")) {
      if (neg) throw new LogicError(where + ": write the opposite comparison rather than not");
      return { cmp: m[2], args: [term(m[1], where), term(m[3], where)] };
    }
    m = /^(\S+) is not (.+)$/.exec(s);
    if (m) {
      if (neg) throw new LogicError(where + ": " + show(text) + " says not twice");
      return { neg: true, pred: name(m[2], where), args: [term(m[1], where)] };
    }
    m = /^(\S+) is (.+)$/.exec(s);
    if (m) return { neg, pred: name(m[2], where), args: [term(m[1], where)] };
    m = /^([a-z_][a-z0-9_]*)\s*\((.*)\)$/.exec(s);
    if (m) return { neg, pred: m[1], args: m[2].trim() ? m[2].split(",").map((a) => term(a, where)) : [] };
    return { neg, pred: name(s, where), args: [] };
  };
  const varsOf = (l) => l.args.filter(isVar);

  const rule = (ifText, thenText, where, text) => {
    const body = ifText.split(/\s+and\s+/).map((b) => literal(b, where));
    const head = literal(thenText, where);
    if (head.cmp || head.neg) throw new LogicError(where + ": a rule must end in a fact, not a comparison or a not");
    const bound = new Set(body.filter((l) => !l.cmp && !l.neg).flatMap(varsOf));
    for (const l of [head, ...body]) {
      for (const v of varsOf(l)) {
        if (!bound.has(v)) throw new LogicError(where + ": " + v + " must be in a fact the rule looks for");
      }
    }
    return { body, head, text };
  };
  const unary = (a) => ({ pred: a, args: ["?x"] });

  const question = (s, where) => {
    s = s.replace(/\?+$/, "").trim();
    let m;
    if ((m = /^every (.+?) is not (.+)$/.exec(s)) || (m = /^no (.+?) is (.+)$/.exec(s))) {
      return { kind: "no", a: name(m[1], where), b: name(m[2], where) };
    }
    if ((m = /^every (.+?) is (.+)$/.exec(s))) return { kind: "every", a: name(m[1], where), b: name(m[2], where) };
    if ((m = /^some (.+?) is not (.+)$/.exec(s))) return { kind: "some", neg: true, a: name(m[1], where), b: name(m[2], where) };
    if ((m = /^some (.+?) is (.+)$/.exec(s))) return { kind: "some", neg: false, a: name(m[1], where), b: name(m[2], where) };
    if ((m = /^(?:who|what) is (.+)$/.exec(s))) return { kind: "lit", lit: { neg: false, ...unary(name(m[1], where)) } };
    const lit = literal(s, where);
    if (lit.cmp) throw new LogicError(where + ": ask about a fact, not a comparison");
    if (lit.neg && varsOf(lit).length) throw new LogicError(where + ": a question with not needs names, not ?variables");
    return { kind: "lit", lit };
  };

  const parse = (program) => {
    const facts = [];
    const rules = [];
    const checks = [];
    const asks = [];
    const parts = String(program).toLowerCase().split(/\n|\.(?=\s|$)/).map((s) => s.trim()).filter(Boolean);
    parts.forEach((s, i) => {
      const where = "statement " + (i + 1);
      let m;
      if (/^\?(?![a-z_])/.test(s)) asks.push(question(s.slice(1), where));
      else if ((m = /^if (.+?) then (.+)$/.exec(s))) rules.push(rule(m[1], m[2], where, s));
      else if ((m = /^every (.+?) is not (.+)$/.exec(s)) || (m = /^no (.+?) is (.+)$/.exec(s))) {
        checks.push({ kind: "no", a: name(m[1], where), b: name(m[2], where) });
      } else if ((m = /^every (.+?) is (.+)$/.exec(s))) {
        rules.push({ body: [unary(name(m[1], where))], head: unary(name(m[2], where)), text: s });
      } else {
        const lit = literal(s, where);
        if (lit.cmp) throw new LogicError(where + ": a comparison belongs inside an if");
        if (varsOf(lit).length) throw new LogicError(where + ": a fact cannot hold a ?variable; start a question with ?");
        if (lit.neg) checks.push({ kind: "not", lit });
        else facts.push(lit);
      }
    });
    return { facts, rules, checks, asks };
  };

  const value = (t) => (NUMBER.test(t) ? Number(t) : t);
  const compare = (op, a, b) => {
    const x = value(a);
    const y = value(b);
    if (op === "=") return x === y;
    if (op === "!=") return x !== y;
    if (typeof x !== "number" || typeof y !== "number") throw new LogicError("cannot compare " + a + " " + op + " " + b + ": not numbers");
    return op === ">" ? x > y : op === "<" ? x < y : op === ">=" ? x >= y : x <= y;
  };

  function run(program) {
    const { facts, rules, checks, asks } = parse(program);
    const known = new Map();
    const byPred = new Map();
    const add = (pred, args, why) => {
      const k = key(pred, args);
      if (known.has(k)) return false;
      if (known.size >= MAX_FACTS) throw new LogicError("more than " + MAX_FACTS + " facts follow; ask something smaller");
      const f = { pred, args, why, k };
      known.set(k, f);
      if (!byPred.has(pred)) byPred.set(pred, []);
      byPred.get(pred).push(f);
      return true;
    };
    for (const f of facts) add(f.pred, f.args, null);

    // every way the positive literals match what is known, then the comparisons and the nots on what they bound
    function* matches(body) {
      const pos = body.filter((l) => !l.cmp && !l.neg);
      const rest = body.filter((l) => l.cmp || l.neg);
      function* go(i, env, used) {
        if (i === pos.length) {
          const tests = [];
          for (const l of rest) {
            const args = l.args.map((a) => (isVar(a) ? env[a] : a));
            if (l.cmp) {
              if (!compare(l.cmp, args[0], args[1])) return;
              tests.push(args[0] + " " + l.cmp + " " + args[1]);
            } else {
              if (known.has(key(l.pred, args))) return;
              tests.push("not " + key(l.pred, args));
            }
          }
          yield { env, used: used.concat(tests) };
          return;
        }
        const l = pos[i];
        for (const f of (byPred.get(l.pred) || []).slice()) {
          if (f.args.length !== l.args.length) continue;
          const e = { ...env };
          let ok = true;
          for (let j = 0; j < l.args.length && ok; j++) {
            const a = l.args[j];
            if (!isVar(a)) ok = a === f.args[j];
            else if (Object.prototype.hasOwnProperty.call(e, a)) ok = e[a] === f.args[j];
            else e[a] = f.args[j];
          }
          if (ok) yield* go(i + 1, e, used.concat([f.k]));
        }
      }
      yield* go(0, {}, []);
    }

    // strata: a rule with "not p" runs only once p can grow no more; a not that leads back to itself has no answer
    const preds = new Set(facts.map((f) => f.pred));
    for (const r of rules) {
      preds.add(r.head.pred);
      for (const l of r.body) if (!l.cmp) preds.add(l.pred);
    }
    const level = new Map([...preds].map((p) => [p, 0]));
    for (let changed = true; changed; ) {
      changed = false;
      for (const r of rules) {
        for (const l of r.body) {
          if (l.cmp) continue;
          const need = level.get(l.pred) + (l.neg ? 1 : 0);
          if (level.get(r.head.pred) < need) {
            level.set(r.head.pred, need);
            changed = true;
            if (need > preds.size) throw new LogicError("a rule's not leads back to its own conclusion, so nothing is settled: " + show(r.text));
          }
        }
      }
    }
    const top = Math.max(0, ...level.values());
    for (let s = 0; s <= top; s++) {
      const here = rules.filter((r) => level.get(r.head.pred) === s);
      for (let grew = true; grew; ) {
        grew = false;
        for (const r of here) {
          for (const { env, used } of matches(r.body)) {
            const args = r.head.args.map((a) => (isVar(a) ? env[a] : a));
            if (add(r.head.pred, args, { used })) grew = true;
          }
        }
      }
    }

    const steps = (k) => {
      const lines = [];
      const seen = new Set();
      const walk = (k) => {
        const f = known.get(k);
        if (!f || !f.why || seen.has(k)) return;
        seen.add(k);
        for (const u of f.why.used) walk(u);
        lines.push("- " + k + " from " + f.why.used.join(", "));
      };
      walk(k);
      return lines.length > MAX_STEPS ? lines.slice(0, MAX_STEPS).concat(["- …"]) : lines;
    };
    const names = (list) => (list.length > MAX_NAMES ? list.slice(0, MAX_NAMES).join(", ") + ", …" : list.join(", "));
    const members = (a) => (byPred.get(a) || []).filter((f) => f.args.length === 1).map((f) => f.args[0]);
    const has = (p, x) => known.has(key(p, [x]));

    const out = [];
    for (const c of checks) {
      if (c.kind === "no") {
        for (const x of members(c.a)) {
          if (has(c.b, x)) out.push("contradiction: " + x + " is " + c.a + " and " + c.b + ", but no " + c.a + " is " + c.b);
        }
      } else if (known.has(key(c.lit.pred, c.lit.args))) {
        out.push("contradiction: " + key(c.lit.pred, c.lit.args) + " follows, but it was given as not");
      }
    }
    for (const q of asks) {
      if (q.kind === "lit") {
        const l = q.lit;
        const vars = varsOf(l);
        if (!vars.length) {
          const k = key(l.pred, l.args);
          const f = known.get(k);
          if (l.neg) out.push(f ? "no: " + k + " follows" : "yes: not " + k, ...(f ? steps(k) : []));
          else if (!f) out.push("no: " + k + " does not follow");
          else if (!f.why) out.push("yes: " + k + " (given)");
          else out.push("yes: " + k, ...steps(k));
        } else {
          const found = [];
          for (const { env } of matches([{ ...l, neg: false }])) {
            const v = vars.length === 1 ? env[vars[0]] : [...new Set(vars)].map((x) => x + "=" + env[x]).join(" ");
            if (!found.includes(v)) found.push(v);
          }
          out.push(key(l.pred, l.args) + ": " + (found.length ? names(found) : "none"));
        }
      } else if (q.kind === "every") {
        const xs = members(q.a);
        const not = xs.filter((x) => !has(q.b, x));
        if (!xs.length) out.push("every " + q.a + " is " + q.b + ": no " + q.a + " is known");
        else if (not.length) out.push("no: " + not[0] + " is " + q.a + " but not " + q.b + (not.length > 1 ? " (and " + (not.length - 1) + " more)" : ""));
        else out.push("yes: every " + q.a + " is " + q.b + " (" + names(xs) + ")");
      } else if (q.kind === "no") {
        const both = members(q.a).filter((x) => has(q.b, x));
        out.push(both.length ? "no: " + both[0] + " is " + q.a + " and " + q.b : "yes: no " + q.a + " is " + q.b);
      } else {
        const hit = members(q.a).find((x) => has(q.b, x) !== q.neg);
        const b = (q.neg ? "not " : "") + q.b;
        out.push(hit ? "yes: " + hit + " is " + q.a + " and " + b : "no: no " + q.a + " is " + b);
      }
    }
    if (!asks.length) {
      const derived = [...known.values()].filter((f) => f.why).map((f) => f.k);
      out.push("follows: " + (derived.length ? names(derived) : "nothing new"));
    }
    return out.join("\n");
  }

  globalThis.logic = run;
}
const LOGIC = "(" + logicEngine.toString() + ")();";

function run(job) {
  const pg = job.page && Array.isArray(job.page.cards)
    ? { cards: job.page.cards, order: job.page.cards.map((c) => String(c.id)),
        hidden: (job.page.hidden || []).map(String), highlight: null, changed: false }
    : null;
  // Pass only a primitive JSON string onto a null-prototype sandbox object so zero host-realm
  // constructors (Array/Object/Function) leak into the VM context.
  const sandboxObj = Object.create(null);
  sandboxObj.__cfg_json = JSON.stringify({
    now: Number.isFinite(job.now) ? job.now : null,
    seed: job.seed || 1,
    page: pg,
  });
  const ctx = vm.createContext(
    sandboxObj,
    { codeGeneration: { strings: false, wasm: false }, microtaskMode: "afterEvaluate" },
  );
  const ms = job.time_ms || TIME_MS;
  let text;
  let ok = true;
  let outPage = pg ? { order: pg.order, hidden: pg.hidden, highlight: pg.highlight, changed: pg.changed } : null;
  try {
    vm.runInContext(PRELUDE, ctx, { timeout: ms });
    vm.runInContext(LOGIC, ctx, { timeout: ms });
    vm.runInContext(UNITS, ctx, { timeout: ms });
    if (pg) vm.runInContext(PAGE, ctx, { timeout: ms });
    else vm.runInContext('delete globalThis.__page;', ctx, { timeout: ms });
    const value = vm.runInContext(String(job.code ?? ""), ctx, { timeout: ms, filename: "tool.js" });
    const readFn = vm.runInContext("globalThis.__nu_read__", ctx, { timeout: ms });
    const outArr = JSON.parse(readFn(true, value));
    text = outArr.length ? outArr.join("\n") : "(no value)";
    if (pg) {
      const pageFn = vm.runInContext("globalThis.__nu_page_json__", ctx, { timeout: ms });
      outPage = JSON.parse(pageFn());
    }
  } catch (e) {
    ok = false;
    if (e && e.code === "ERR_SCRIPT_EXECUTION_TIMEOUT") text = `Error: timed out after ${ms} ms`;
    else text = `Error: ${(e && e.name) || "Error"}: ${(e && e.message) || String(e)}`;
    if (pg) {
      try {
        const pageFn = vm.runInContext("globalThis.__nu_page_json__", ctx, { timeout: 50 });
        outPage = JSON.parse(pageFn());
      } catch {
        // leave default outPage
      }
    }
  }
  const cap = job.out_chars || OUT_CHARS;
  if (text.length > cap) text = text.slice(0, cap) + " …[cut]";
  const res = { id: job.id, ok, text };
  if (pg && outPage) res.page = outPage;
  return res;
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on("line", (line) => {
  if (!line.trim()) return;
  let job;
  try {
    job = JSON.parse(line);
  } catch {
    process.stdout.write(JSON.stringify({ id: null, ok: false, text: "Error: bad job" }) + "\n");
    return;
  }
  process.stdout.write(JSON.stringify(run(job)) + "\n");
});
