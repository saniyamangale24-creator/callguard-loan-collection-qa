// CallGuard workspace (st.components.v2). All user/LLM text is escaped before insertion.
const TONE = { profanity: "red", disclosure: "amber", verification: "green" };
const LABEL = { profanity: "Profanity", disclosure: "Financial disclosure", verification: "Identity verification" };
const VIEWS = [["analysis", "Analysis"], ["transcript", "Transcript"], ["compare", "Compare"], ["benchmark", "Benchmark"], ["json", "JSON"]];
const ICON = {
  pass: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M8.5 12.5l2.5 2.5 4.5-5"/></svg>',
  fail: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M15 9l-6 6M9 9l6 6"/></svg>',
  warn: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><path d="M10.3 3.9L1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4M12 17h.01"/></svg>',
  info: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/></svg>',
  chev: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><path d="M9 6l6 6-6 6"/></svg>',
  search: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/></svg>',
  sun: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>',
  moon: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>',
  copy: '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h10"/></svg>',
  arrow: '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><path d="M5 12h14M13 6l6 6-6 6"/></svg>',
};

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const rx = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const fmtT = (s) => { s = Math.max(0, s || 0); const m = Math.floor(s / 60); return `${m}:${(s - m * 60).toFixed(1).padStart(4, "0")}`; };
const fmtMs = (ms) => (ms < 1000 ? `${ms.toFixed(ms < 10 ? 2 : 1)} ms` : `${(ms / 1000).toFixed(2)} s`);
const SENS = "(?:rs\\.?\\s*|inr\\s*)?\\b\\d[\\d,]{2,}(?:\\.\\d+)?(?:\\s*rupees)?\\b|\\b[A-Z]{2,}\\d{3,}\\b|\\b\\d{1,2}(?:st|nd|rd|th)?\\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\\s+\\d{4}\\b";

function hl(text, terms, tone, query) {
  const parts = [];
  const q = (query || "").trim();
  if (q) parts.push(`(?<q>${rx(q)})`);
  const ts = [...new Set((terms || []).filter((t) => t && t !== "answer"))].sort((a, b) => b.length - a.length);
  if (ts.length) parts.push(`(?<t>${ts.map(rx).join("|")})`);
  parts.push(`(?<s>${SENS})`);
  const re = new RegExp(parts.join("|"), "gi");
  let out = "", last = 0;
  for (const m of text.matchAll(re)) {
    if (!m[0]) continue;
    out += esc(text.slice(last, m.index));
    const cls = m.groups.q ? "q" : m.groups.t ? `h-${tone || "amber"}` : "sens";
    const title = cls === "sens" ? ' title="Sensitive value"' : "";
    out += `<mark class="${cls}"${title}>${esc(m[0])}</mark>`;
    last = m.index + m[0].length;
  }
  return out + esc(text.slice(last));
}
const spk = (s) => (s ? `<span class="spk ${s === "Agent" ? "agent" : ""}"><i></i>${esc(s)}</span>` : `<span class="spk">No speaker</span>`);

function countUp(root) {
  root.querySelectorAll("[data-count]").forEach((el) => {
    const end = parseFloat(el.dataset.count), dec = +(el.dataset.dec || 0), suf = el.dataset.suf || "";
    const t0 = performance.now(), dur = 700;
    const step = (now) => {
      const p = Math.min(1, (now - t0) / dur), e = 1 - Math.pow(1 - p, 3);
      el.innerHTML = (end * e).toFixed(dec) + suf;
      if (p < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  });
  requestAnimationFrame(() => requestAnimationFrame(() => {
    root.querySelectorAll("[data-w]").forEach((el) => (el.style.width = el.dataset.w));
    root.querySelectorAll("[data-h]").forEach((el) => (el.style.height = el.dataset.h));
  }));
}

export default function (component) {
  const { data, parentElement } = component;
  const D = data || {};
  const S = (window.__cg = window.__cg || { sel: null, key: "", q: "", filter: "all", metric: "f1", cmTarget: null, open: {} });
  const callKey = `${D.source}|${D.task}|${D.approach}`;
  if (S.key !== callKey) { S.sel = null; S.open = {}; S.key = callKey; S.scanned = false; }
  let theme = localStorage.getItem("cg.theme") || "dark";
  let view = sessionStorage.getItem("cg.view") || "analysis";
  if (D.mode !== "call") view = "analysis";

  parentElement.querySelectorAll(".cg").forEach((n) => n.remove());
  const root = document.createElement("div");
  root.className = "cg";
  parentElement.appendChild(root);

  const turns = D.call?.turns || [];
  const dur = Math.max(D.call?.duration || 0, ...turns.map((t) => t.etime || 0), 1);
  const R = D.result;
  const ev = {};
  (R?.evidence || []).forEach((e) => (ev[e.turn] = e));
  const det = R?.details || {};
  const toneOf = (t) => (ev[t] ? TONE[ev[t].label] || "gray" : null);

  function applyTheme() {
    root.classList.toggle("light", theme === "light");
    document.body.classList.toggle("cg-light", theme === "light");
  }
  applyTheme();

  // ------------------------------------------------------------ header
  function header() {
    const st = !R ? "" : R.present ? '<span class="state bad"><i></i>Violation</span>' : '<span class="state good"><i></i>Clear</span>';
    const title = D.mode === "call" ? D.source.replace(/\.json$/i, "") : D.mode === "error" ? "Invalid file" : "No call loaded";
    const meta = D.mode === "call" ? [
      `<span><b class="mono">${turns.length}</b> turns</span>`, `<span><b class="mono">${fmtT(dur)}</b> duration</span>`,
      `<span>Task <b>${esc(D.task_label)}</b></span>`, `<span>Engine <b>${esc(D.approach_label)}</b></span>`,
      D.llm?.available ? `<span>LLM <b class="mono">${esc(D.llm.model)}</b></span>` : "",
    ].join("") : `<span>${esc(D.source || "Select a sample call or upload a JSON transcript in the sidebar")}</span>`;
    const nav = D.mode === "call" ? `<div class="nav">${VIEWS.map(([k, l]) => {
      const n = k === "transcript" ? turns.length : k === "analysis" ? (R?.evidence || []).length : "";
      return `<button data-view="${k}" class="${k === view ? "on" : ""}">${l}${n !== "" ? `<span class="n">${n}</span>` : ""}</button>`;
    }).join("")}<span class="ink"></span></div>` : "";
    return `<div class="head"><div class="head-top"><div><div class="crumbs">callguard <b>/</b> calls <b>/</b> ${esc(D.source || "—")}</div>
      <div class="title-row"><h1 class="title">${esc(title)}</h1>${st}</div><div class="meta">${meta}</div></div>
      <div class="actions"><button class="btn" data-act="palette"><span class="lbl">Command</span><kbd>Ctrl K</kbd></button>
      <button class="btn icon" data-act="theme" title="Toggle theme">${theme === "light" ? ICON.moon : ICON.sun}</button></div></div>${nav}</div>`;
  }

  // ------------------------------------------------------------ analysis
  function indicators() {
    if (!R) return "";
    const rows = [];
    if (R.task === "privacy") {
      const v = det.verification_completed_turn, f = det.first_disclosure_turn;
      const tv = turns.find((t) => t.turn === v), tf = turns.find((t) => t.turn === f);
      rows.push(v != null ? ["pass", "Identity verified", `Completed at turn <span class="mono">${v}</span> · <span class="mono">${fmtT(tv?.etime)}</span>`]
        : ["fail", "Identity verified", "Verification was never completed"]);
      rows.push(f != null ? ["info", "Financial disclosure", `First detail shared at turn <span class="mono">${f}</span> · <span class="mono">${fmtT(tf?.stime)}</span>`]
        : ["pass", "Financial disclosure", "No financial details shared"]);
      rows.push(R.present ? ["fail", "Disclosure order", "Details shared before identity was confirmed"]
        : f != null ? ["pass", "Disclosure order", "Verified before any detail was shared"] : ["pass", "Disclosure order", "Nothing to order"]);
    } else {
      const turnsOf = (s) => (R.evidence || []).filter((e) => e.speaker === s).map((e) => e.turn);
      const a = turnsOf("Agent"), c = turnsOf("Customer");
      rows.push(det.agent_present ? ["fail", "Agent language", `Abusive language in turn${a.length > 1 ? "s" : ""} <span class="mono">${a.join(", ")}</span> · compliance risk`]
        : ["pass", "Agent language", "Professional throughout"]);
      rows.push(det.customer_present ? ["warn", "Customer language", `Abusive language in turn${c.length > 1 ? "s" : ""} <span class="mono">${c.join(", ")}</span>`]
        : ["pass", "Customer language", "No profane or abusive turns"]);
      const sc = (R.evidence || []).map((e) => e.score).filter((x) => x != null);
      rows.push(["info", "Strongest signal", sc.length ? `Max turn probability <span class="mono">${Math.max(...sc).toFixed(2)}</span>`
        : R.confidence != null ? `Model confidence <span class="mono">${Math.round(R.confidence * 100)}%</span>` : `Rule match on <span class="mono">${(R.evidence || []).length}</span> turn(s)`]);
    }
    return `<div class="frame c4"><div class="frame-h"><span class="label">Compliance checks</span></div><div class="checks">${rows.map(([k, n, d]) =>
      `<div class="check ${k}">${ICON[k]}<div><div class="n">${n}</div><div class="d">${d}</div></div></div>`).join("")}</div></div>`;
  }

  function verdict() {
    const bad = R.present;
    const title = R.task === "profanity" ? (bad ? "Profane or abusive language detected" : "No profane or abusive language")
      : (bad ? "Financial details shared before identity verification" : "No disclosure before identity verification");
    const sub = R.task === "profanity" ? "Agent and customer are scored separately. Agent abuse is a compliance breach; customer abuse is logged for context."
      : "The first agent turn revealing amounts or account status is compared with the turn where the customer completed verification.";
    const conf = R.confidence;
    const latV = R.latency_ms < 1000 ? R.latency_ms : R.latency_ms / 1000;
    const kp = [
      ["Confidence", conf != null ? `<span data-count="${Math.round(conf * 100)}" data-suf="<small>%</small>">0</span>` : "n/a",
        conf != null ? `<div class="meter"><div data-w="${conf * 100}%"></div></div>` : '<div class="s">deterministic rules</div>'],
      ["Latency", `<span data-count="${latV}" data-dec="${R.latency_ms < 10 ? 2 : 1}" data-suf="<small>${R.latency_ms < 1000 ? "ms" : "s"}</small>">0</span>`,
        `<div class="s">${det.cached ? "served from cache" : "per call"}</div>`],
      ["Evidence", `<span data-count="${(R.evidence || []).length}">0</span>`, '<div class="s">supporting turns</div>'],
      ["Scanned", `<span data-count="${turns.length}">0</span>`, `<div class="s">turns · ${fmtT(dur)}</div>`],
    ].map(([k, v, s]) => `<div class="kpi"><div class="k">${k}</div><div class="v">${v}</div>${s}</div>`).join("");
    let who = "";
    if (R.task === "profanity") {
      const w = (s, on) => `<div class="who ${on ? "bad" : "good"}">${spk(s)}<b>${on ? "Profane" : "Clean"}</b><span class="t">${
        (R.evidence || []).filter((e) => e.speaker === s).map((e) => "T" + e.turn).join(" ")}</span></div>`;
      who = `<div class="split">${w("Agent", det.agent_present)}${w("Customer", det.customer_present)}</div>`;
    }
    return `<div class="frame verdict c8 ${bad ? "bad" : "good"}"><div class="rail"></div><div class="v-body">
      <div class="v-kicker"><span class="s">${bad ? "Present" : "Not present"}</span><span>${esc(D.task_label)}</span><span>${esc(D.approach_label)}</span>${spk(R.speaker)}</div>
      <div class="v-title">${title}</div><div class="v-sub">${sub}</div>${who}<div class="kpis">${kp}</div></div></div>`;
  }

  function timeline() {
    const ticks = [];
    const stepS = dur > 90 ? 20 : dur > 40 ? 10 : 5;
    for (let s = 0; s <= dur + 0.01; s += stepS) ticks.push(s);
    const pct = (s) => `${(s / dur) * 100}%`;
    const seg = (t) => {
      const tone = toneOf(t.turn);
      return `<div class="seg ${t.speaker === "Agent" ? "agent" : "customer"} ${tone ? "t-" + tone : ""} ${S.sel === t.turn ? "sel" : ""}" tabindex="0"
        data-turn="${t.turn}" style="left:${pct(t.stime)};width:${pct(Math.max(t.etime - t.stime, 0.2))}"></div>`;
    };
    const pins = [], lines = [];
    if (R?.task === "privacy") {
      const f = det.first_disclosure_turn, v = det.verification_completed_turn;
      const tf = turns.find((t) => t.turn === f), tv = turns.find((t) => t.turn === v);
      if (tf) { const c = R.present ? "red" : "amber"; pins.push(`<div class="pin t-${c}" data-turn="${f}" style="left:${pct(tf.stime)}"><span>${R.present ? "Disclosure · unverified" : "Disclosure"}</span></div>`);
        lines.push(`<div class="vline t-${c}" style="left:calc(90px + (100% - 106px) * ${tf.stime / dur})"></div>`); }
      if (tv) { pins.push(`<div class="pin t-green" data-turn="${v}" style="left:${pct(tv.etime)}"><span>Verified</span></div>`);
        lines.push(`<div class="vline t-green" style="left:calc(90px + (100% - 106px) * ${tv.etime / dur})"></div>`); }
    } else {
      (R?.evidence || []).forEach((e) => { const t = turns.find((x) => x.turn === e.turn); if (t) pins.push(`<div class="pin t-red" data-turn="${t.turn}" style="left:${pct((t.stime + t.etime) / 2)}"><span>T${t.turn}</span></div>`); });
    }
    return `<div class="frame c12"><div class="frame-h"><span class="label">Conversation timeline</span><span class="hint">Hover a segment for the line · click to inspect</span></div>
      <div class="tl ${S.sel != null ? "dim" : ""}"><div class="scan"></div>${lines.join("")}<div class="tl-grid">
      <div></div><div class="tl-lane marks">${pins.join("")}</div>
      <div class="tl-lane-name">Agent</div><div class="tl-lane">${turns.filter((t) => t.speaker === "Agent").map(seg).join("")}</div>
      <div class="tl-lane-name">Customer</div><div class="tl-lane">${turns.filter((t) => t.speaker !== "Agent").map(seg).join("")}</div>
      <div></div><div class="axis">${ticks.map((s) => `<span style="left:${pct(s)}">${fmtT(s).replace(/\.\d$/, "")}</span>`).join("")}</div></div>
      <div class="legend"><span><i style="background:var(--agent)"></i>Agent speech</span><span><i style="background:var(--customer)"></i>Customer speech</span>
      ${R?.task === "privacy" ? '<span><i style="background:var(--amber)"></i>Financial disclosure</span><span><i style="background:var(--green)"></i>Identity verification</span><span><i style="background:var(--red)"></i>Violation</span>'
        : '<span><i style="background:var(--red)"></i>Profane turn</span>'}</div></div></div>`;
  }

  function inspector() {
    const items = [...(R?.evidence || [])];
    if (S.sel != null && !ev[S.sel]) {
      const t = turns.find((x) => x.turn === S.sel);
      if (t) items.unshift({ turn: t.turn, speaker: t.speaker, text: t.text, stime: t.stime, label: "", terms: [], score: null, _plain: true });
    }
    const body = items.length ? items.map((e) => {
      const tone = TONE[e.label] || "gray";
      const open = S.open[e.turn] || S.sel === e.turn;
      const ctx = turns.filter((t) => Math.abs(t.turn - e.turn) <= 1).map((t) =>
        `<div class="ctx-row ${t.turn === e.turn ? "me" : ""}"><span class="mono">T${t.turn} ${t.speaker === "Agent" ? "AGT" : "CUS"}</span><span>${hl(t.text, t.turn === e.turn ? e.terms : [], tone)}</span></div>`).join("");
      const facts = [e.score != null ? `p = ${e.score.toFixed(2)}` : "", ...(e.terms || []).filter((x) => x !== "answer").map((x) => `match: ${x}`),
        e._plain ? "no finding on this turn" : ""].filter(Boolean).map((f) => `<span class="fact">${esc(f)}</span>`).join("");
      return `<div class="ev t-${tone} ${open ? "open" : ""}" data-ev="${e.turn}"><button class="ev-h" data-toggle="${e.turn}"><span class="bar"></span><span>
        <span class="ev-meta"><span>T${e.turn}</span><span>${fmtT(e.stime)}</span>${spk(e.speaker)}${e.label ? `<span class="tag t-${tone}">${LABEL[e.label] || esc(e.label)}</span>` : '<span class="tag t-gray">Selected</span>'}</span>
        <span class="ev-text">${hl(e.text, e.terms, tone)}</span></span><span class="chev">${ICON.chev}</span></button>
        <div class="ev-x"><div><div class="ctx">${ctx}<div class="facts">${facts}</div><button class="link" data-goto="${e.turn}">Open in transcript ${ICON.arrow}</button></div></div></div></div>`;
    }).join("") : '<div class="empty">Nothing was flagged in this call.</div>';
    return `<div class="frame c7"><div class="frame-h"><span class="label">Evidence inspector <b>${(R?.evidence || []).length}</b></span><span class="hint">Expand a finding for context</span></div>${body}</div>`;
  }

  function overview() {
    const a = turns.filter((t) => t.speaker === "Agent"), c = turns.filter((t) => t.speaker !== "Agent");
    const sec = (xs) => xs.reduce((s, t) => s + Math.max(t.etime - t.stime, 0), 0);
    const as = sec(a), cs = sec(c), tot = as + cs || 1;
    const nb = Math.min(12, Math.max(6, Math.round(dur / 4))), bw = dur / nb;
    const buckets = Array.from({ length: nb }, (_, i) => {
      const lo = i * bw, hi = lo + bw;
      const ov = (xs) => xs.reduce((s, t) => s + Math.max(0, Math.min(hi, t.etime) - Math.max(lo, t.stime)), 0);
      return [ov(a), ov(c), lo, hi];
    });
    const dist = buckets.map(([x, y, lo, hi]) => `<div class="col" title="${fmtT(lo)}–${fmtT(hi)} · agent ${x.toFixed(1)}s · customer ${y.toFixed(1)}s">
      <div class="a" data-h="${(x / bw) * 100}%"></div><div class="c" data-h="${(y / bw) * 100}%"></div></div>`).join("");
    const map = turns.map((t) => { const tone = toneOf(t.turn);
      return `<button class="${t.speaker === "Agent" ? "agent" : ""} ${tone ? "t-" + tone : ""} ${S.sel === t.turn ? "sel" : ""}" data-turn="${t.turn}" title="Turn ${t.turn} · ${esc(t.speaker)}">${t.turn}</button>`; }).join("");
    const rat = det.rationale ? `<div class="frame" style="margin-bottom:14px"><div class="frame-h"><span class="label">Model rationale</span><span class="hint mono">${esc(det.model || "")} · ${det.input_tokens ?? "?"}/${det.output_tokens ?? "?"} tok</span></div>
      <div class="frame-b rationale">${esc(det.rationale)}</div></div>` : "";
    return `<div class="c5">${rat}<div class="frame"><div class="frame-h"><span class="label">Call overview</span></div>
      <div class="ov"><div><div class="k">Agent turns</div><div class="v" data-count="${a.length}">0</div></div><div><div class="k">Customer turns</div><div class="v" data-count="${c.length}">0</div></div>
      <div><div class="k">Avg. turn</div><div class="v"><span data-count="${tot / Math.max(turns.length, 1)}" data-dec="1">0</span><small style="font-size:11px;color:var(--ink-3)"> s</small></div></div></div>
      <div class="ov-sec"><div class="label">Talk time</div><div class="talk"><div class="a" data-w="${(as / tot) * 100}%"></div><div class="c" data-w="${(cs / tot) * 100}%"></div></div>
      <div class="talk-l"><span>${spk("Agent")} <span class="mono">${Math.round((as / tot) * 100)}%</span> · <span class="mono">${as.toFixed(1)}s</span></span><span>${spk("Customer")} <span class="mono">${Math.round((cs / tot) * 100)}%</span> · <span class="mono">${cs.toFixed(1)}s</span></span></div></div>
      <div class="ov-sec"><div class="label">Speech distribution</div><div class="dist">${dist}</div><div class="dist-axis"><span>0:00</span><span>${fmtT(dur / 2)}</span><span>${fmtT(dur)}</span></div></div>
      <div class="ov-sec"><div class="label">Turn map</div><div class="map">${map}</div></div></div></div>`;
  }

  function analysis() {
    if (D.mode === "empty") return `<div class="frame"><div class="notice"><b>No conversation loaded.</b> Choose a sample call in the sidebar, or upload a transcript.
      Expected format:</div>${codeBlock(D.schema)}</div>`;
    if (D.mode === "error") return `<div class="frame"><div class="notice"><b style="color:var(--red)">This file can't be analysed.</b> ${esc(D.error)}<br>Expected a JSON array of utterances where <code>speaker</code> is "Agent" or "Customer":</div>${codeBlock(D.schema)}</div>`;
    if (!R) return `<div class="frame"><div class="notice">${D.result_error === "locked"
      ? "<b>The LLM engine is not available for this call.</b> No API key is configured and there is no cached response. Add <code>GEMINI_API_KEY</code> to the app's Secrets (or <code>.env</code> locally), or switch the engine to Regex or ML. Timeline, transcript and benchmark still work."
      : `<b>Analysis failed.</b> ${esc(D.result_error || "Unknown error")}`}</div></div><div class="grid stagger" style="margin-top:14px">${timeline()}</div>`;
    return `<div class="grid stagger">${verdict()}${indicators()}${timeline()}${inspector()}${overview()}</div>`;
  }

  // ------------------------------------------------------------ transcript
  function transcript() {
    const q = S.q.toLowerCase();
    const rows = turns.filter((t) => (S.filter === "all" || (S.filter === "flagged" ? ev[t.turn] : (S.filter === "agent") === (t.speaker === "Agent")))
      && (!q || t.text.toLowerCase().includes(q)));
    const body = rows.length ? rows.map((t) => {
      const e = ev[t.turn], tone = e ? TONE[e.label] || "gray" : "";
      let anno = "";
      if (e) {
        let note = LABEL[e.label] || e.label;
        if (e.label === "disclosure" && R?.task === "privacy") note += R.present && t.turn === det.first_disclosure_turn ? " · shared before verification" : " · after verification";
        if (e.label === "verification" && t.turn === det.verification_completed_turn) note += " · verification completed";
        if (e.score != null) note += ` · p ${e.score.toFixed(2)}`;
        anno = `<div class="anno">${ICON[tone === "red" ? "fail" : tone === "green" ? "pass" : "warn"].replace('width="16" height="16"', 'width="13" height="13"').replace("<svg", `<svg style="color:var(--${tone})"`)}${esc(note)}</div>`;
      }
      return `<div class="row ${t.speaker === "Agent" ? "agent" : "customer"} ${e ? "flag t-" + tone : ""} ${S.sel === t.turn ? "sel" : ""}" data-row="${t.turn}">
        <span class="n">${t.turn}</span><span class="tm">${fmtT(t.stime)}</span><span class="sp">${spk(t.speaker)}</span>
        <div class="tx">${hl(t.text, e?.terms, tone, S.q)}${anno}</div></div>`;
    }).join("") : '<div class="empty">No turns match this search.</div>';
    const f = [["all", "All"], ["agent", "Agent"], ["customer", "Customer"], ["flagged", "Flagged"]];
    return `<div class="frame"><div class="tbar"><label class="search">${ICON.search}<input id="q" placeholder="Search the conversation" value="${esc(S.q)}" autocomplete="off"></label>
      <div class="seg-ctl">${f.map(([k, l]) => `<button data-filter="${k}" class="${S.filter === k ? "on" : ""}">${l}</button>`).join("")}</div>
      <span class="count">${rows.length}/${turns.length} turns</span></div><div class="rows">${body}</div>
      <div class="foot"><mark class="sens">1234</mark> sensitive values (amounts, IDs, dates) are marked automatically. Coloured rules mark findings from the active engine.</div></div>`;
  }

  // ------------------------------------------------------------ compare
  function compare() {
    const C = D.compare || [];
    const top = C.map((c) => {
      const r = c.result;
      const body = r ? `<div class="cmp-v ${r.present ? "bad" : "good"}">${r.present ? "Present" : "Not present"}</div>
        <div class="cmp-stats"><span class="k">Confidence</span><span class="k">Latency</span><span class="k">Evidence</span>
        <span class="v">${r.confidence != null ? Math.round(r.confidence * 100) + "%" : "n/a"}</span><span class="v">${fmtMs(r.latency_ms)}</span><span class="v">${(r.evidence || []).length}</span></div>`
        : `<div class="cmp-v na">${esc(c.note || "Not run")}</div>`;
      return `<div class="cmp-col"><div class="cmp-name"><span class="sw" style="background:${c.color}"></span>${esc(c.name)}</div>${body}</div>`;
    }).join("");
    const sets = C.map((c) => { const m = {}; (c.result?.evidence || []).forEach((e) => (m[e.turn] = TONE[e.label] || "gray")); return m; });
    const ran = C.filter((c) => c.result).length;
    const rows = turns.map((t) => {
      const hits = sets.filter((m) => m[t.turn]).length;
      return `<div class="mx-row ${hits ? "hit" : ""}"><span class="mono" style="color:var(--ink-3);font-size:11px">${t.turn}</span><span>${spk(t.speaker)}</span>
        <span class="tx" title="${esc(t.text)}">${esc(t.text)}</span>${sets.map((m, i) => C[i].result ? `<span class="cell ${m[t.turn] ? "t-" + m[t.turn] : ""}"></span>` : '<span class="cell" style="opacity:.3"></span>').join("")}
        <span class="agree ${hits && hits === ran ? "full" : ""}">${hits ? `${hits}/${ran}` : "–"}</span></div>`;
    }).join("");
    return `<div class="grid stagger"><div class="frame c12"><div class="frame-h"><span class="label">Engines on this call</span><span class="hint">Same transcript, same ordering rule, three detectors</span></div>
      <div class="cmp-top" style="--n:${C.length}">${top}</div></div>
      <div class="frame c12"><div class="frame-h"><span class="label">Agreement matrix</span><span class="hint">Which turns each engine used as evidence</span></div>
      <div class="mx"><div class="mx-row h" style="--n:${C.length}"><span>#</span><span>Speaker</span><span>Line</span>${C.map((c) => `<span>${esc(c.short)}</span>`).join("")}<span>Agree</span></div>
      ${rows.replaceAll('class="mx-row', `style="--n:${C.length}" class="mx-row`)}</div></div></div>`;
  }

  // ------------------------------------------------------------ benchmark
  function benchmark() {
    const M = D.metrics || [];
    if (!M.length) return '<div class="frame"><div class="notice">No evaluation results yet. Run <code>python -m src.evaluate</code>.</div></div>';
    const A = D.approaches;
    const by = (k) => M.filter((m) => m.approach === k);
    const mean = (xs, f) => xs.reduce((s, x) => s + x[f], 0) / Math.max(xs.length, 1);
    const cardKeys = ["regex", "ml_call_cv", "ml_template_cv", "llm"];
    const why = { regex: "Hand-written rules, scored on all 100 calls.", ml_call_cv: "TF-IDF + LogReg, 5-fold CV grouped by call.",
      ml_template_cv: "Same model on dialogue templates it never saw: the honest number.", llm: "Few-shot prompt, JSON output, all 100 calls." };
    const cards = cardKeys.filter((k) => by(k).length).map((k) => {
      const xs = by(k), f1 = mean(xs, "f1"), lat = mean(xs, "avg_latency_ms"), cost = mean(xs, "cost_per_1k_calls_usd");
      return `<div class="card"><div class="nm"><span class="sw" style="background:${A[k].color}"></span>${esc(A[k].name)}</div>
        <div class="big" data-count="${f1}" data-dec="3">0</div><div class="sub"><span>mean F1</span><span>latency <b>${fmtMs(lat)}</b></span><span>$/1k <b>${cost.toFixed(2)}</b></span></div>
        <div class="why">${why[k]}</div></div>`;
    }).join("");
    const metric = S.metric, targets = [...new Set(M.map((m) => m.target_name))];
    const bars = targets.map((tg) => `<div class="tgt"><div class="tgt-h"><span>${esc(tg)}</span></div>${M.filter((m) => m.target_name === tg).map((m) =>
      `<div class="brow"><span class="nm"><span class="sw" style="background:${A[m.approach]?.color || "#888"}"></span>${esc(A[m.approach]?.name || m.approach)}</span>
      <div class="tr"><div class="fill" style="background:${A[m.approach]?.color || "#888"}" data-w="${m[metric] * 100}%"></div></div><span class="val">${m[metric].toFixed(3)}</span></div>`).join("")}</div>`).join("");
    const latRows = [];
    ["profanity", "privacy"].forEach((task) => ["regex", "ml_call_cv", "llm"].forEach((k) => {
      const xs = M.filter((m) => m.approach === k && m.task === task); if (!xs.length) return;
      latRows.push([task, k, mean(xs, "avg_latency_ms")]);
    }));
    const lo = Math.log10(0.05), hi = Math.log10(20000), lp = (v) => ((Math.log10(Math.max(v, 0.05)) - lo) / (hi - lo)) * 100;
    const lat = latRows.map(([task, k, v]) => `<div class="brow"><span class="nm"><span class="sw" style="background:${A[k].color}"></span>${task === "profanity" ? "Profanity" : "Privacy"} · ${esc(A[k].short)}</span>
      <div class="tr"><div class="fill" style="background:${A[k].color}" data-w="${lp(v)}%"></div></div><span class="val">${fmtMs(v)}</span></div>`).join("");
    const ticks = [0.1, 1, 10, 100, 1000, 10000].map((v) => `<span style="left:${lp(v)}%">${v >= 1000 ? v / 1000 + "s" : v + "ms"}</span>`).join("");
    const cmT = S.cmTarget || targets[0];
    const cms = M.filter((m) => m.target_name === cmT).map((m) => {
      const mx = Math.max(m.tp, m.fp, m.fn, m.tn, 1);
      const q = (v, good) => `<div class="q" style="background:color-mix(in srgb, ${good ? "var(--green)" : "var(--red)"} ${v ? 8 + (v / mx) * 40 : 0}%, transparent)">${v}</div>`;
      return `<div class="cm"><div class="nm"><span class="sw" style="background:${A[m.approach]?.color}"></span>${esc(A[m.approach]?.name)}</div>
        <div class="cm-g"><span></span><span class="ax">pred 0</span><span class="ax">pred 1</span><span class="ax">0</span>${q(m.tn, 1)}${q(m.fp, 0)}<span class="ax">1</span>${q(m.fn, 0)}${q(m.tp, 1)}</div></div>`;
    }).join("");
    const mchips = [["f1", "F1"], ["precision", "Precision"], ["recall", "Recall"], ["accuracy", "Accuracy"]];
    return `<div class="grid stagger"><div class="frame c12"><div class="frame-h"><span class="label">Evaluation · 100 hand-labelled calls</span><span class="hint">From results/metrics.csv</span></div><div class="cards">${cards}</div></div>
      <div class="frame c7"><div class="frame-h"><span class="label">Score by target</span><div class="seg-ctl">${mchips.map(([k, l]) => `<button data-metric="${k}" class="${metric === k ? "on" : ""}">${l}</button>`).join("")}</div></div><div class="bars">${bars}</div></div>
      <div class="c5" style="display:flex;flex-direction:column;gap:14px"><div class="frame"><div class="frame-h"><span class="label">Mean latency per call</span><span class="hint">log scale</span></div>
      <div class="lat"><div class="scale"><span></span><div class="ticks">${ticks}</div><span></span></div>${lat}</div></div>
      <div class="frame"><div class="frame-h"><span class="label">Confusion matrices</span></div><div class="tbar" style="border-bottom:1px solid var(--line)"><div class="seg-ctl">${targets.map((t) =>
        `<button data-cm="${esc(t)}" class="${t === cmT ? "on" : ""}">${esc(t.replace(" profanity", "").replace(" violation", ""))}</button>`).join("")}</div></div><div class="cms">${cms}</div></div></div>
      <div class="frame c12"><div class="foot" style="border-top:0">The 100 calls come from 16 dialogue templates. Grouping cross-validation by template shows how ML behaves on scripts it has never seen; that is the number to trust for new calls. LLM few-shot examples are synthetic, so its score is not inflated by the test set.</div></div></div>`;
  }

  // ------------------------------------------------------------ json
  function jsonHl(obj) {
    return esc(JSON.stringify(obj, null, 2)).replace(/(&quot;(?:\\.|[^&]|&(?!quot;))*?&quot;)(\s*:)?|\b(true|false)\b|\bnull\b|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?/g,
      (m, s, colon, b) => s ? `<span class="${colon ? "j-k" : "j-s"}">${s}</span>${colon || ""}` : b ? `<span class="j-b">${m}</span>` : m === "null" ? `<span class="j-z">${m}</span>` : `<span class="j-n">${m}</span>`)
      .split("\n").map((l) => `<div>${l || " "}</div>`).join("");
  }
  function codeBlock(obj, id) {
    return `<pre class="code" ${id ? `id="${id}"` : ""}>${jsonHl(obj)}</pre>`;
  }
  function json() {
    const pane = (title, obj, id) => `<div class="frame c6"><div class="frame-h"><span class="label">${title}</span>
      <button class="btn copy" data-copy="${id}">${ICON.copy}<span>Copy</span></button></div>${codeBlock(obj)}</div>`;
    return `<div class="grid stagger json-grid">${pane(`Input · ${turns.length} turns`, D.raw, "raw")}${R ? pane("Detector output", R, "out") : ""}</div>`;
  }

  // ------------------------------------------------------------ palette
  function paletteItems() {
    const it = [];
    if (D.mode === "call") VIEWS.forEach(([k, l]) => it.push({ g: "Navigate", t: `Go to ${l}`, r: "view", run: () => go(k) }));
    it.push({ g: "Appearance", t: `Switch to ${theme === "light" ? "dark" : "light"} theme`, r: "theme", run: toggleTheme });
    if (D.mode === "call") {
      it.push({ g: "Investigate", t: "Show flagged turns only", r: "filter", run: () => { S.filter = "flagged"; go("transcript"); } });
      if (R) it.push({ g: "Investigate", t: "Copy detector output", r: "json", run: () => navigator.clipboard?.writeText(JSON.stringify(R, null, 2)) });
      turns.forEach((t) => it.push({ g: "Jump to turn", t: `T${t.turn} · ${t.speaker} · ${t.text}`, r: fmtT(t.stime), run: () => selectTurn(t.turn, true) }));
    }
    return it;
  }
  function openPalette() {
    const bg = root.querySelector(".pal-bg");
    bg.classList.add("on");
    const input = bg.querySelector("input"); input.value = ""; let idx = 0, list = [];
    const draw = () => {
      const raw = input.value.trim().toLowerCase(), tm = raw.match(/^(?:t|turn)\s*(\d+)$/);
      const q = raw.split(/\s+/).filter(Boolean);
      list = paletteItems().filter((i) => tm ? i.g === "Jump to turn" && i.t.startsWith(`T${tm[1]} `)
        : q.every((w) => i.t.toLowerCase().includes(w) || i.g.toLowerCase().includes(w)));
      idx = Math.min(idx, Math.max(list.length - 1, 0));
      let g = "", html = "";
      list.forEach((i, n) => { if (i.g !== g) { g = i.g; html += `<div class="pal-g">${esc(g)}</div>`; }
        html += `<button class="pal-i ${n === idx ? "on" : ""}" data-i="${n}"><span class="tx">${esc(i.t)}</span><span class="r">${esc(i.r)}</span></button>`; });
      bg.querySelector(".pal-list").innerHTML = html || '<div class="empty">No commands</div>';
      bg.querySelector(".pal-i.on")?.scrollIntoView({ block: "nearest" });
    };
    input.oninput = () => { idx = 0; draw(); };
    input.onkeydown = (e) => {
      if (e.key === "ArrowDown") { idx = Math.min(idx + 1, list.length - 1); draw(); e.preventDefault(); }
      else if (e.key === "ArrowUp") { idx = Math.max(idx - 1, 0); draw(); e.preventDefault(); }
      else if (e.key === "Enter" && list[idx]) { closePalette(); list[idx].run(); }
      else if (e.key === "Escape") closePalette();
    };
    bg.querySelector(".pal-list").onclick = (e) => { const b = e.target.closest("[data-i]"); if (b) { closePalette(); list[+b.dataset.i].run(); } };
    draw(); setTimeout(() => input.focus(), 10);
  }
  function closePalette() { root.querySelector(".pal-bg")?.classList.remove("on"); }

  // ------------------------------------------------------------ render + events
  function body() {
    if (D.mode !== "call") return analysis();
    return { analysis, transcript, compare, benchmark, json }[view]();
  }
  function render() {
    root.innerHTML = `${header()}<div class="view" key="${view}">${body()}</div><div class="tip"></div>
      <div class="pal-bg"><div class="pal"><div class="pal-in">${ICON.search}<input placeholder="Type a command or search turns"></div><div class="pal-list"></div>
      <div class="pal-f"><span><kbd>↑↓</kbd>navigate</span><span><kbd>Enter</kbd>run</span><span><kbd>Esc</kbd>close</span></div></div></div>`;
    moveInk(); countUp(root); scan();
  }
  function moveInk() {
    const on = root.querySelector(".nav button.on"), ink = root.querySelector(".nav .ink");
    if (on && ink) { ink.style.left = on.offsetLeft + "px"; ink.style.width = on.offsetWidth + "px"; }
  }
  function scan() {
    const sc = root.querySelector(".scan"), tl = root.querySelector(".tl");
    if (!sc || !tl || S.scanned) return;
    S.scanned = true;
    sc.style.setProperty("--w", tl.clientWidth - 106 + "px");
    sc.classList.add("go");
  }
  function go(v) { view = v; sessionStorage.setItem("cg.view", v); render();
    if (v === "transcript") { const i = root.querySelector("#q"); if (i && S.q) { i.focus(); i.setSelectionRange(i.value.length, i.value.length); } } }
  function toggleTheme() { theme = theme === "light" ? "dark" : "light"; localStorage.setItem("cg.theme", theme); applyTheme(); render(); }
  function selectTurn(n, toTranscript) {
    S.sel = S.sel === n && !toTranscript ? null : n;
    if (toTranscript) { S.sel = n; S.filter = "all"; S.q = ""; go("transcript");
      const r = root.querySelector(`[data-row="${n}"]`); if (r) { r.scrollIntoView({ behavior: "smooth", block: "center" }); r.classList.add("flash"); } }
    else render();
  }

  root.addEventListener("click", (e) => {
    const t = e.target.closest("[data-view],[data-act],[data-turn],[data-toggle],[data-goto],[data-filter],[data-metric],[data-cm],[data-copy],[data-row],.pal-bg");
    if (!t) return;
    if (t.classList.contains("pal-bg")) { if (e.target === t) closePalette(); return; }
    const d = t.dataset;
    if (d.view) go(d.view);
    else if (d.act === "theme") toggleTheme();
    else if (d.act === "palette") openPalette();
    else if (d.goto) selectTurn(+d.goto, true);
    else if (d.toggle) { const n = +d.toggle; S.open[n] = !(S.open[n] || S.sel === n); if (!S.open[n] && S.sel === n) S.sel = null;
      t.parentElement.classList.toggle("open", S.open[n]); }
    else if (d.turn) selectTurn(+d.turn, false);
    else if (d.row) { S.sel = +d.row; root.querySelectorAll(".row.sel").forEach((r) => r.classList.remove("sel")); t.classList.add("sel"); }
    else if (d.filter) { S.filter = d.filter; render(); }
    else if (d.metric) { S.metric = d.metric; render(); }
    else if (d.cm) { S.cmTarget = d.cm; render(); }
    else if (d.copy) {
      const obj = d.copy === "raw" ? D.raw : R;
      navigator.clipboard?.writeText(JSON.stringify(obj, null, 2)).then(() => { t.classList.add("done"); t.querySelector("span").textContent = "Copied"; setTimeout(() => { t.classList.remove("done"); t.querySelector("span").textContent = "Copy"; }, 1400); });
    }
  });
  root.addEventListener("input", (e) => {
    if (e.target.id !== "q") return;
    S.q = e.target.value; const pos = e.target.selectionStart; render();
    const i = root.querySelector("#q"); i.focus(); i.setSelectionRange(pos, pos);
  });
  const tip = () => root.querySelector(".tip");
  root.addEventListener("mouseover", (e) => {
    const s = e.target.closest(".seg,.pin"); if (!s) return;
    const t = turns.find((x) => x.turn === +s.dataset.turn); if (!t) return;
    const el = tip(); const e2 = ev[t.turn];
    el.innerHTML = `<div class="m">T${t.turn} · ${esc(t.speaker)} · ${fmtT(t.stime)}–${fmtT(t.etime)}${e2 ? " · " + (LABEL[e2.label] || "") : ""}</div>${hl(t.text, e2?.terms, TONE[e2?.label])}`;
    const b = s.getBoundingClientRect();
    el.style.left = Math.min(b.left, window.innerWidth - 340) + "px"; el.style.top = b.bottom + 10 + "px"; el.classList.add("on");
  });
  root.addEventListener("mouseout", (e) => { if (e.target.closest(".seg,.pin")) tip()?.classList.remove("on"); });
  root.addEventListener("keydown", (e) => { if ((e.key === "Enter" || e.key === " ") && e.target.classList.contains("seg")) { e.preventDefault(); selectTurn(+e.target.dataset.turn, false); } });

  window.__cgOpen = openPalette;
  if (!window.__cgKeys) {
    window.__cgKeys = true;
    document.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); window.__cgOpen?.(); }
    });
  }
  const onResize = () => moveInk();
  window.addEventListener("resize", onResize);
  render();
  return () => { window.removeEventListener("resize", onResize); document.body.classList.remove("cg-light"); };
}
