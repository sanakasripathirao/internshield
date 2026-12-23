"use strict";

const $ = (id) => document.getElementById(id);
const state = {
  dash: null,
  listings: [],
  filters: { q: "", risk: "", source: "", sort: "newest" },
  loadedAt: null,
  syncing: false,
};

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

async function api(path, options) {
  const res = await fetch(path, options);
  let body = null;
  try { body = await res.json(); } catch (_) {}
  if (!res.ok) {
    const msg = (body && (body.detail || body.error)) || `Request failed (${res.status})`;
    throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
  }
  return body;
}

function riskLabel(level) {
  return level === "high" ? "High risk" : level === "medium" ? "Elevated" : "Low signal";
}

function timeAgo(iso) {
  if (!iso) return "never";
  const then = new Date(iso).getTime();
  if (Number.isNaN(then)) return "unknown";
  const s = Math.max(0, Math.round((Date.now() - then) / 1000));
  if (s < 45) return `${s}s ago`;
  if (s < 3600) return `${Math.round(s / 60)}m ago`;
  if (s < 86400) return `${Math.round(s / 3600)}h ago`;
  return `${Math.round(s / 86400)}d ago`;
}

function shortDate(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? "" : d.toLocaleDateString(undefined, { day: "numeric", month: "short" });
}

function toast(message) {
  const node = $("toast");
  node.textContent = message;
  node.classList.add("open");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => node.classList.remove("open"), 4200);
}

/* ---------- dashboard ---------- */

async function loadDashboard() {
  const dash = await api("/api/dashboard");
  state.dash = dash;
  state.loadedAt = Date.now();
  renderHeader(dash);
  renderStats(dash.stats);
  renderSources(dash.sources);
  renderDistribution(dash.stats.risk_distribution, dash.stats.active);
  renderTrend(dash.stats.risk_trend);
  renderNew(dash.listings);
  renderPredictions(dash.predictions);
  renderModel(dash.model);
  populateSourceFilter(dash.sources);
  $("disclaimer").textContent = dash.disclaimer;
}

function renderHeader(dash) {
  const pill = $("livePill");
  const last = dash.stats.last_success;
  const interval = dash.config.sync_interval_minutes;
  const stale = last && Date.now() - new Date(last).getTime() > interval * 2 * 60000;
  pill.classList.toggle("stale", Boolean(stale));
  $("liveText").textContent = stale ? "stale snapshot" : "live";
  $("lastSyncText").textContent = last
    ? `last sync ${timeAgo(last)} · every ${interval}m`
    : "no successful sync yet";
}

function renderStats(s) {
  const row = $("statsRow");
  row.replaceChildren();
  const cells = [
    { n: s.active, label: s.stale ? `active sites · ${s.stale} not seen recently` : "active internships (not marked removed)", cls: "" },
    { n: s.new_24h, label: "newly discovered in the last 24h", cls: "" },
    { n: s.high_risk, label: "high-risk listings — review evidence", cls: "alert" },
    { n: s.payment_warnings, label: "listings mentioning a payment demand", cls: "warn" },
    { n: `${s.sources_online}/${s.sources_total}`, label: "sources online right now", cls: s.sources_online > 0 ? "ok" : "alert" },
    { n: s.removed, label: "postings marked removed at source", cls: "" },
  ];
  cells.forEach((c) => {
    const cell = el("div", `stat ${c.cls}`.trim());
    cell.append(el("b", null, String(c.n)), el("span", null, c.label));
    row.append(cell);
  });
}

const SOURCE_LABELS = { ok: "live", degraded: "partial", error: "error", not_configured: "not configured", pending: "waiting for sync" };

function renderSources(sources) {
  const box = $("sourceChips");
  box.replaceChildren();
  if (!sources.length) {
    box.append(el("span", "chip off", "No source adapters have run yet."));
    return;
  }
  sources.forEach((s) => {
    const cls = s.status === "ok" ? "ok" : s.status === "degraded" ? "degraded" : s.status === "error" ? "error" : "off";
    const chip = el("div", `chip ${cls}`);
    chip.append(el("span", "dot"));
    const label = el("b", null, s.source);
    chip.append(label);
    chip.append(el("small", null, SOURCE_LABELS[s.status] || s.status));
    if (s.status === "ok" || s.status === "degraded") {
      chip.append(el("small", null, `${s.intern_jobs} intern / ${s.jobs_seen} seen`));
      chip.append(el("small", null, timeAgo(s.last_success)));
    }
    if (s.message) chip.title = s.message;
    box.append(chip);
  });
}

function populateSourceFilter(sources) {
  const sel = $("sourceFilter");
  const current = state.filters.source;
  sel.replaceChildren(el("option", null, "All sources"));
  sel.firstChild.value = "";
  sources.forEach((s) => {
    const o = el("option", null, s.source);
    o.value = s.source;
    sel.append(o);
  });
  sel.value = current;
}

function renderDistribution(dist, active) {
  const box = $("distBox");
  box.replaceChildren();
  if (!active) {
    box.append(el("p", "faint", "No active listings yet."));
    return;
  }
  [["low", "Low"], ["medium", "Elevated"], ["high", "High"]].forEach(([key, label]) => {
    const n = dist[key] || 0;
    const pct = active ? Math.max(2, Math.round((n / active) * 100)) : 0;
    const row = el("div", `dist-row ${key}`);
    row.append(el("span", null, label));
    const bar = el("div", "bar");
    const fill = el("i");
    fill.style.width = `${pct}%`;
    bar.append(fill);
    row.append(bar, el("b", null, String(n)));
    box.append(row);
  });
  box.append(el("p", "faint", `${active} active · ${dist.high || 0} need review`));
}

function renderTrend(trend) {
  const box = $("trendBox");
  box.replaceChildren();
  if (!trend || !trend.length) {
    box.append(el("p", "faint", "No analyses in the last seven days."));
    return;
  }
  const max = Math.max(...trend.map((t) => t.total), 1);
  trend.slice(-7).forEach((t) => {
    const row = el("div", "dist-row");
    const day = el("span", null, new Date(`${t.day}T00:00:00Z`).toLocaleDateString(undefined, { weekday: "short" }));
    const bar = el("div", "bar");
    const fill = el("i");
    fill.style.width = `${Math.max(3, Math.round((t.total / max) * 100))}%`;
    if (t.high > 0) fill.style.background = "var(--bad)";
    bar.append(fill);
    row.append(day, bar, el("b", null, `${t.high}/${t.total}`));
    box.append(row);
  });
}

function miniRow(title, sub, level, iso) {
  const row = el("div", "mini-row");
  const grow = el("div", "grow");
  grow.append(el("div", null, title));
  grow.append(el("div", "faint", sub));
  row.append(grow);
  if (level) {
    const b = el("span", `badge ${level}`, riskLabel(level));
    row.append(b);
  }
  row.append(el("time", null, timeAgo(iso)));
  return row;
}

function renderNew(listings) {
  const box = $("newList");
  box.replaceChildren();
  if (!listings || !listings.length) {
    box.append(el("p", "faint", "Nothing discovered yet."));
    return;
  }
  listings.slice(0, 5).forEach((l) => {
    box.append(miniRow(l.title, `${l.company || l.source} · ${l.source}`, l.risk_level, l.first_seen));
  });
}

function renderPredictions(items) {
  const box = $("predList");
  box.replaceChildren();
  if (!items || !items.length) {
    box.append(el("p", "faint", "No analyses recorded yet."));
    return;
  }
  items.forEach((p) => {
    const score = p.ml_score === null ? "—" : `${Math.round(p.ml_score * 100)}%`;
    const what = p.title ? `${p.title}${p.company ? ` · ${p.company}` : ""}` : `listing #${p.external_id}`;
    box.append(miniRow(`${p.source} · ${score} model score`, what, p.risk_level, p.created_at));
  });
}

function renderModel(model) {
  const box = $("modelBox");
  box.replaceChildren();
  if (!model || !model.ready) {
    box.append(el("p", null, "Model artifact not found. Run the training script; until then manual checks fall back to rules only."));
    return;
  }
  const m = model.holdout || {};
  const rows = [
    ["Version", model.model_version],
    ["Holdout ROC-AUC", m.roc_auc != null ? m.roc_auc.toFixed(3) : "—"],
    ["Holdout PR-AUC", m.pr_auc != null ? m.pr_auc.toFixed(3) : "—"],
    ["Precision / recall", m.precision != null ? `${m.precision.toFixed(3)} / ${m.recall.toFixed(3)}` : "—"],
  ];
  rows.forEach(([k, v]) => {
    const row = el("div", "kv");
    row.append(el("span", null, k), el("b", null, String(v)));
    box.append(row);
  });
  box.append(el("p", "faint", "Trained on EMSCAD. Scores screen descriptions; they do not verify an employer."));
}

/* ---------- listings ---------- */

async function loadListings() {
  const f = state.filters;
  const params = new URLSearchParams({ status: "active", sort: f.sort, limit: "40" });
  if (f.q) params.set("q", f.q);
  if (f.risk) params.set("risk", f.risk);
  if (f.source) params.set("source", f.source);
  const data = await api(`/api/listings?${params.toString()}`);
  state.listings = data.items || [];
  renderListings(state.listings);
}

function renderListings(items) {
  const box = $("listingsList");
  box.replaceChildren();
  $("countLabel").textContent = `${items.length} shown`;

  if (!items.length) {
    const sources = (state.dash && state.dash.sources) || [];
    const configured = sources.filter((s) => s.status === "ok" || s.status === "degraded").length;
    const empty = el("div", "empty");
    empty.append(el("b", null, configured ? "No live internships matched" : "No live sources responding"));
    empty.append(el("span", null, configured
      ? "The sources returned no current internship postings in this window. Try clearing filters."
      : "Add board tokens or API keys in .env, then press Refresh now. No sample data is shown."));
    if (state.dash && state.dash.stats.last_success) {
      empty.append(el("div", "faint", `Last successful sync: ${new Date(state.dash.stats.last_success).toLocaleString()}`));
    }
    box.append(empty);
    return;
  }

  items.forEach((l) => {
    const card = el("article", `card ${l.risk_level || "low"}`);
    const top = el("div", "card-top");
    top.append(el("span", `badge ${l.risk_level || "low"}`, riskLabel(l.risk_level)));
    top.append(el("span", "mono faint", l.source));
    if (l.status === "removed") top.append(el("span", "badge", "removed at source"));
    const interval = (state.dash && state.dash.config.sync_interval_minutes) || 15;
    if (l.last_seen && Date.now() - new Date(l.last_seen).getTime() > interval * 2 * 60000) {
      top.append(el("span", "badge medium", "not seen recently"));
    }
    card.append(top);

    const h3 = el("h3");
    const a = el("a", null, l.title);
    a.href = l.url;
    a.target = "_blank";
    a.rel = "noopener noreferrer";
    h3.append(a);
    card.append(h3);

    card.append(el("p", "meta", `${l.company || "unknown company"} · ${l.location || "location not listed"}`));

    const critical = (l.indicators || []).find((i) => i.severity === "critical");
    const strong = (l.indicators || []).find((i) => i.severity === "strong");
    const first = critical || strong;
    const line = el("p", "flagline");
    line.append(el("b", null, first ? first.label : "No payment or contact red flags in the text"));
    if (first) line.append(el("span", "dotsep"), el("span", null, first.why));
    card.append(line);

    const foot = el("div", "card-foot");
    const original = el("a", null, "View original posting ↗");
    original.href = l.url;
    original.target = "_blank";
    original.rel = "noopener noreferrer";
    foot.append(original);

    const why = el("button", null, "Why this score");
    why.type = "button";
    foot.append(why);
    foot.append(el("span", "src", `first seen ${shortDate(l.first_seen)} · last seen ${timeAgo(l.last_seen)}`));
    card.append(foot);

    const evidence = el("div", "evidence");
    buildEvidence(evidence, l);
    why.addEventListener("click", () => {
      const open = evidence.classList.toggle("open");
      why.textContent = open ? "Hide evidence" : "Why this score";
    });
    card.append(evidence);
    box.append(card);
  });
}

function buildEvidence(box, l) {
  const head = el("h4", null, `Model score ${l.ml_score === null ? "unavailable" : Math.round(l.ml_score * 100) + "%"}`);
  box.append(head);

  if (l.indicators && l.indicators.length) {
    const ul = el("ul");
    l.indicators.forEach((i) => {
      const li = el("li");
      li.append(el("b", null, `${i.label} (${i.severity})`));
      li.append(el("div", null, `“${i.snippet}”`));
      li.append(el("div", "why", i.why));
      ul.append(li);
    });
    box.append(ul);
  } else {
    box.append(el("p", "faint", "No explicit red-flag patterns matched this description."));
  }

  if (l.reasons && l.reasons.length) {
    box.append(el("h4", null, "Policy reasons"));
    const ul = el("ul");
    l.reasons.forEach((r) => ul.append(el("li", null, r)));
    box.append(ul);
  }
  box.append(el("p", "faint", "Evidence is quoted from the source text. The score is a screening signal, not proof."));
}

/* ---------- manual check ---------- */

async function runManual() {
  const text = $("manualText").value.trim();
  const url = $("manualUrl").value.trim();
  const err = $("manualErr");
  const out = $("manualResult");
  err.classList.remove("open");
  out.classList.remove("open");

  if ((!text && !url) || (text && url)) {
    err.textContent = "Provide either a message/description or a URL — one at a time.";
    err.classList.add("open");
    return;
  }
  if (text && text.length < 20) {
    err.textContent = "Paste at least 20 characters.";
    err.classList.add("open");
    return;
  }

  const btn = $("analyzeBtn");
  btn.disabled = true;
  btn.textContent = "Analysing…";
  try {
    const payload = url ? { url } : { text };
    const res = await api("/api/analyze", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(payload),
    });
    renderManual(out, res);
    out.classList.add("open");
  } catch (e) {
    err.textContent = e.message;
    err.classList.add("open");
  } finally {
    btn.disabled = false;
    btn.textContent = "Analyse for scam indicators";
  }
}

function renderManual(out, res) {
  out.replaceChildren();
  const a = res.assessment;
  const head = el("div", "score");
  head.append(el("b", null, a.ml_score === null ? "—" : `${Math.round(a.ml_score * 100)}%`));
  head.append(el("span", null, "model score"));
  head.append(el("span", `badge ${a.risk_level}`, riskLabel(a.risk_level)));
  out.append(head);

  if (a.reasons && a.reasons.length) {
    const ul = el("ul");
    a.reasons.forEach((r) => ul.append(el("li", null, r)));
    out.append(ul);
  }

  if (a.indicators && a.indicators.length) {
    const ul = el("ul");
    a.indicators.forEach((i) => {
      const li = el("li");
      li.append(el("b", null, i.label));
      li.append(el("div", null, `“${i.snippet}”`));
      li.append(el("div", "why", i.why));
      ul.append(li);
    });
    out.append(ul);
  } else {
    out.append(el("p", "faint", "No explicit red-flag patterns matched this text."));
  }

  if (a.model_reasons && a.model_reasons.length) {
    out.append(el("h4", null, "Words driving the model score"));
    const tokens = el("div", "tokens");
    a.model_reasons.forEach((t) => tokens.append(el("span", null, t.token)));
    out.append(tokens);
  }

  const note = el("p", "faint", "This is a screening signal. Check the employer's domain, ask for a written offer, and never pay to be selected.");
  note.style.marginTop = "10px";
  out.append(note);
}

/* ---------- safety copilot ---------- */

async function loadCopilotStatus() {
  try {
    const data = await api("/api/copilot/status");
    const c = data.copilot;
    const r = c.retrieval || {};
    const llm = c.llm || {};
    $("copilotMode").textContent = c.mode === "llm" ? "local LLM + hybrid RAG" : "extractive RAG";
    const parts = [
      `retrieval ${r.mode || "bm25"} · ${r.documents || 0} handbook docs / ${r.chunks || 0} chunks`,
      c.mode === "llm"
        ? `LLM ${llm.model_id || "local"} (${llm.loaded ? "loaded" : "loads on first request"})`
        : "LLM disabled — set INTERNSHIELD_COPILOT_LLM=1 to enable Qwen synthesis",
      `${(c.tools || []).length} tools`,
    ];
    $("copilotStatus").textContent = parts.join(" · ");
  } catch (e) {
    $("copilotMode").textContent = "status unavailable";
  }
}

function appendCited(parent, text, citeIds) {
  const re = /\[([a-z][a-z0-9_]*)\]/g;
  let last = 0;
  let m;
  while ((m = re.exec(text))) {
    if (m.index > last) parent.append(text.slice(last, m.index));
    if (citeIds.has(m[1])) {
      const tag = el("span", "citeinline", m[1]);
      tag.title = "Cited handbook source";
      parent.append(tag);
    } else {
      parent.append(m[0]);
    }
    last = re.lastIndex;
  }
  if (last < text.length) parent.append(text.slice(last));
}

function copilotAnswerNode(text, citeIds) {
  const wrap = el("div", "copilot-answer");
  let ul = null;
  (text || "").split(/\n/).forEach((raw) => {
    const line = raw.trim();
    if (!line) { ul = null; return; }
    if (line.startsWith("- ")) {
      if (!ul) { ul = el("ul"); wrap.append(ul); }
      const li = el("li");
      appendCited(li, line.slice(2), citeIds);
      ul.append(li);
    } else {
      ul = null;
      const p = el("p");
      appendCited(p, line, citeIds);
      wrap.append(p);
    }
  });
  return wrap;
}

function renderCopilot(out, res) {
  out.replaceChildren();
  out.classList.add("open");
  const agent = res.agent || {};
  const guard = agent.guardrails || {};
  const a = res.assessment;

  const meta = el("div", "copilot-meta");
  const modeLabel = agent.mode === "llm" ? "LLM synthesis" : agent.mode === "scope" ? "out of scope" : "extractive RAG";
  meta.append(el("span", "badge", modeLabel));
  if (agent.planner) meta.append(el("span", "badge", `planner: ${agent.planner}`));
  if (a) {
    meta.append(el("span", `badge ${a.risk_level}`, riskLabel(a.risk_level)));
    const score = a.ml_score === null ? "no model score" : `${Math.round(a.ml_score * 100)}% model score`;
    meta.append(el("span", "score-inline", score));
    const count = (a.indicators || []).length;
    meta.append(el("span", "score-inline", `${count} red flag${count === 1 ? "" : "s"}`));
  }
  if (guard.injection_neutralized) meta.append(el("span", "badge medium", `${guard.injection_neutralized} injection neutralized`));
  meta.append(el("span", "score-inline", `${agent.retrieval_mode || "bm25"} · ${agent.latency_ms || 0} ms`));
  out.append(meta);

  if (res.listing_title) {
    out.append(el("p", "faint", `${res.listing_title}${res.listing_company ? ` · ${res.listing_company}` : ""}`));
  }

  const cited = new Set((res.citations || []).map((c) => c.id));
  out.append(copilotAnswerNode(res.answer, cited));

  if (a && a.indicators && a.indicators.length) {
    out.append(el("div", "copilot-sub", "Detector evidence"));
    const chips = el("div", "cites");
    a.indicators.forEach((i) => {
      const chip = el("span", "cite");
      chip.append(el("b", null, i.severity === "critical" ? "critical" : i.severity));
      chip.append(el("span", null, i.label));
      chip.title = i.why || "";
      chips.append(chip);
    });
    out.append(chips);
  }

  if (res.citations && res.citations.length) {
    out.append(el("div", "copilot-sub", "Handbook sources cited"));
    const chips = el("div", "cites");
    res.citations.forEach((c) => {
      const chip = el("span", "cite");
      chip.append(el("b", null, `[${c.id}]`));
      chip.append(el("span", null, `${c.title} — ${c.heading}`));
      if (c.excerpt) chip.title = c.excerpt;
      chips.append(chip);
    });
    out.append(chips);
  }

  const steps = agent.steps || [];
  const trace = el("details", "trace");
  const summary = `Agent trace · ${steps.length} steps · guardrails ${guard.final_ok ? "passed" : "flagged"}`;
  trace.append(el("summary", null, summary));
  const ol = el("ol");
  steps.forEach((s) => {
    const li = el("li");
    const code = el("code", null, s.name === "tool" ? `tool:${s.tool || s.name}` : s.name);
    li.append(code, ` — ${s.detail || s.status || ""} (${s.duration_ms || 0} ms)`);
    if (s.args && Object.keys(s.args).length) li.append(el("span", "faint", ` args=${JSON.stringify(s.args)}`));
    ol.append(li);
  });
  trace.append(ol);
  const guardBits = [
    `citations valid: ${guard.citation_precision === undefined ? "—" : Math.round(guard.citation_precision * 100) + "%"}`,
    `repaired drafts: ${guard.repaired_ok ? "yes" : "no"}`,
    `PII redactions: ${guard.pii_redactions || 0}`,
    `injections neutralized: ${guard.injection_neutralized || 0}`,
  ];
  trace.append(el("div", "trace-guard", guardBits.join(" · ")));
  if (guard.issues && guard.issues.length) trace.append(el("div", "trace-guard", `Open issues: ${guard.issues.join("; ")}`));
  out.append(trace);

  if (res.disclaimer) out.append(el("p", "copilot-disclaimer", res.disclaimer));
}

async function runCopilot() {
  const question = $("copilotQuestion").value.trim();
  const text = $("copilotText").value.trim();
  const err = $("copilotErr");
  const out = $("copilotResult");
  err.classList.remove("open");

  if (question.length < 3) {
    err.textContent = "Ask a question with at least 3 characters.";
    err.classList.add("open");
    return;
  }
  if (text && text.length < 20) {
    err.textContent = "Paste at least 20 characters, or leave the listing box empty.";
    err.classList.add("open");
    return;
  }

  const btn = $("copilotBtn");
  btn.disabled = true;
  btn.textContent = "Thinking…";
  const status = $("copilotStatus");
  const previousStatus = status.textContent;
  status.textContent = "Running detector and handbook tools… a local LLM answer can take up to a minute on CPU.";
  try {
    const payload = text ? { question, text } : { question };
    const res = await api("/api/copilot", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(payload),
    });
    renderCopilot(out, res);
  } catch (e) {
    err.textContent = e.message;
    err.classList.add("open");
  } finally {
    btn.disabled = false;
    btn.textContent = "Ask Copilot";
    status.textContent = previousStatus;
  }
}

/* ---------- sync + polling ---------- */

async function startSync() {
  if (state.syncing) return;
  state.syncing = true;
  const btn = $("refreshBtn");
  btn.disabled = true;
  try {
    await api("/api/sync", { method: "POST" });
    toast("Sync started — fetching live sources.");
    await waitForSync();
  } catch (e) {
    if (/already running/i.test(e.message)) {
      toast("A sync is already running — waiting for it to finish.");
      await waitForSync();
    } else {
      toast(e.message);
    }
  } finally {
    state.syncing = false;
    btn.disabled = false;
  }
}

async function waitForSync() {
  for (let i = 0; i < 45; i += 1) {
    await new Promise((resolve) => setTimeout(resolve, 2500));
    try {
      const s = await api("/api/sync/status");
      if (!s.running) {
        await loadAll();
        toast("Sync complete — dashboard updated.");
        return;
      }
    } catch (_) {}
  }
  toast("Sync is taking longer than expected; the scheduled job will finish it.");
}

async function loadAll() {
  try {
    await Promise.all([loadDashboard(), loadListings()]);
  } catch (e) {
    toast(`Could not load dashboard: ${e.message}`);
  }
}

function debounce(fn, ms) {
  let t;
  return (...args) => {
    clearTimeout(t);
    t = setTimeout(() => fn(...args), ms);
  };
}

function bind() {
  $("refreshBtn").addEventListener("click", startSync);
  $("analyzeBtn").addEventListener("click", runManual);
  $("copilotBtn").addEventListener("click", runCopilot);
  $("copilotQuestion").addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); runCopilot(); }
  });
  $("copilotSampleBtn").addEventListener("click", () => {
    $("copilotQuestion").value = "A recruiter wants a registration fee before the interview. What should I do?";
    $("copilotText").value =
      "Congratulations! You have been selected for a data entry internship at Global Tech Solutions. " +
      "To confirm your seat, pay the registration fee of 1500 rupees within 24 hours. Send your Aadhaar " +
      "card and bank account details on WhatsApp. Immediate joining, no interview required. " +
      "Contact hr.globaltech@gmail.com or +91 98765 43210.";
    $("copilotSampleNote").style.display = "block";
    $("copilotQuestion").focus();
    $("copilotQuestion").setSelectionRange(0, 0);
  });
  $("sampleBtn").addEventListener("click", () => {
    $("manualUrl").value = "";
    $("manualText").value =
      "Congratulations! You have been selected for a data entry internship at Global Tech " +
      "Solutions. To confirm your seat, pay the registration fee of 1500 rupees via UPI or " +
      "bitcoin within 24 hours. Send your Aadhaar card, PAN card and bank account details on " +
      "WhatsApp for onboarding. Immediate joining, no interview required. Earn 25000 per week " +
      "with no experience.";
    $("sampleNote").style.display = "block";
    $("manualText").focus();
  });
  $("searchInput").addEventListener("input", debounce((e) => {
    state.filters.q = e.target.value.trim();
    loadListings().catch((err) => toast(err.message));
  }, 320));
  $("riskFilter").addEventListener("change", (e) => {
    state.filters.risk = e.target.value;
    loadListings().catch((err) => toast(err.message));
  });
  $("sourceFilter").addEventListener("change", (e) => {
    state.filters.source = e.target.value;
    loadListings().catch((err) => toast(err.message));
  });
  $("sortFilter").addEventListener("change", (e) => {
    state.filters.sort = e.target.value;
    loadListings().catch((err) => toast(err.message));
  });
}

function poll() {
  if (document.hidden) return;
  loadAll();
}

bind();
loadAll();
loadCopilotStatus();
setInterval(poll, 20000);
document.addEventListener("visibilitychange", () => { if (!document.hidden) loadAll(); });
