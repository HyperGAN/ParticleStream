/* ParticleStream Forge Leaderboard — Lean Static Space Frontend
 * Loads data/leaderboard.json & streams goal.gif animations directly from:
 *   https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence
 * Local preview: ?local=1&data_path=data/leaderboard.json
 */
(() => {
  "use strict";

  const DEFAULT_DATASET = "HyperGAN/particlestream-forge-evidence";
  const params = new URLSearchParams(window.location.search);
  const CFG = {
    dataset: params.get("dataset") || DEFAULT_DATASET,
    rev: params.get("rev") || "main",
    dataPath: params.get("data_path") || "data/leaderboard.json",
    local: params.get("local") === "1" || params.get("local") === "true",
    initialTab: params.get("tab") || "leaderboard",
  };

  const state = {
    data: null,
    tab: CFG.initialTab,
    lbMode: "families",
    tierFilter: "all",
    adapterFilter: "all",
    lbSearch: "",
    selectedCandidateId: null,
    capSearch: "",
    selectedCap: null,
    mediaFamily: "all",
    mediaTask: "all",
    mediaVerdict: "all",
  };

  const $ = (id) => document.getElementById(id);

  function esc(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function resolveUrl(relpath) {
    const clean = String(relpath || "").replace(/^\/+/, "");
    if (CFG.local) return clean;
    return `https://huggingface.co/datasets/${CFG.dataset}/resolve/${encodeURIComponent(CFG.rev)}/${clean}`;
  }

  function statusClass(status) {
    const s = String(status || "").toLowerCase();
    if (s === "pass") return "pass";
    if (s === "fail") return "fail";
    if (s === "partial" || s === "blocked" || s === "contested") return "partial";
    return "";
  }

  function pill(text, cls) {
    return `<span class="pill ${esc(cls ?? statusClass(text))}">${esc(text)}</span>`;
  }

  function progressBar(pass, total) {
    const pct = total > 0 ? Math.round((100 * pass) / total) : 0;
    return `<div class="bar"><div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div><span>${pass}/${total}</span></div>`;
  }

  function taskMap() {
    const m = new Map();
    for (const t of state.data?.tasks || []) m.set(t.id, t);
    return m;
  }

  function filteredTasks() {
    return (state.data?.tasks || []).filter((t) => {
      if (state.tierFilter !== "all" && String(t.tier) !== state.tierFilter) return false;
      if (state.adapterFilter !== "all" && t.adapter !== state.adapterFilter) return false;
      return true;
    });
  }

  function countForTasks(cand, tasks) {
    let reqPass = 0, reqTot = 0, strPass = 0, strTot = 0, measured = 0;
    const outcomes = cand.task_outcomes || {};
    for (const t of tasks) {
      const o = outcomes[t.id];
      const st = o ? o.status : "NOT_RUN";
      if (st === "PASS" || st === "FAIL") measured += 1;
      if (t.importance === "required") {
        reqTot += 1;
        if (st === "PASS") reqPass += 1;
      } else {
        strTot += 1;
        if (st === "PASS") strPass += 1;
      }
    }
    return { reqPass, reqTot, strPass, strTot, measured, total: tasks.length };
  }

  function renderProvenance() {
    const m = state.data.metadata || {};
    const p = m.protocol || {};
    $("protocol-pill").textContent = `batch_size=${p.batch_size ?? 1} · seed=${p.seed ?? 0} · replay=${p.replay_policy ?? "none"}`;
    const dsUrl = `https://huggingface.co/datasets/${CFG.dataset}`;
    $("link-dataset").href = dsUrl;
    $("footer-data-url").href = resolveUrl(CFG.dataPath);
    const sha = m.git_commit ? m.git_commit.slice(0, 10) : "local";
    $("prov-bar").innerHTML = [
      `<span>Dataset: <code>${esc(CFG.dataset)}</code> (${esc(CFG.rev)})</span>`,
      `<span>Engine: <code>${esc(m.engine)}==${esc(m.engine_version)}</code></span>`,
      `<span>Device: <code>${esc(m.device)}</code></span>`,
      `<span>View: <code>${esc(m.view_id)}</code> rev ${esc(m.view_revision)}</span>`,
      `<span>Git: <code>${esc(sha)}</code></span>`,
      `<span>Generated: <code>${esc(m.generated_at)}</code></span>`,
    ].join("");
  }

  function renderKPIs() {
    const d = state.data;
    const execCands = (d.candidates || []).filter((c) => c.executable);
    const leader = execCands[0];
    const kpis = [
      {
        label: "Leading Global Recipe",
        val: leader ? leader.id : "—",
        sub: leader ? `${leader.technique} · ${leader.required_pass}/${leader.required_total} req, ${leader.stretch_pass}/${leader.stretch_total} stretch` : "No executable receipts",
      },
      {
        label: "Families & Recipes",
        val: `${(d.families || []).length} / ${execCands.length}`,
        sub: `${(d.candidates || []).length - execCands.length} historical read-only`,
      },
      {
        label: "Tasks & Receipts",
        val: `${(d.tasks || []).length} / ${d.receipts_summary?.total_receipts ?? 0}`,
        sub: `${(d.media || []).length} actual-training GIFs indexed`,
      },
      {
        label: "Capabilities & Theories",
        val: `${(d.capabilities || []).length} / ${(d.theories || []).length}`,
        sub: `${(d.studies || []).length} study cards recorded`,
      },
    ];
    $("kpi-grid").innerHTML = kpis
      .map((k) => `<div class="kpi-card"><div class="kpi-label">${esc(k.label)}</div><div class="kpi-val">${esc(k.val)}</div><div class="kpi-sub">${esc(k.sub)}</div></div>`)
      .join("");
  }

  function renderLeaderboard() {
    const d = state.data;
    const tasks = filteredTasks();
    const q = state.lbSearch.trim().toLowerCase();
    const candsById = new Map((d.candidates || []).map((c) => [c.id, c]));

    let rows = [];
    if (state.lbMode === "families") {
      rows = (d.families || [])
        .map((f) => (f.representative_id ? candsById.get(f.representative_id) : null))
        .filter(Boolean);
    } else if (state.lbMode === "all") {
      rows = (d.candidates || []).filter((c) => c.executable);
    } else {
      rows = (d.candidates || []).filter((c) => !c.executable);
    }

    if (q) {
      rows = rows.filter((c) => `${c.technique} ${c.id} ${c.recipe_preset}`.toLowerCase().includes(q));
    }

    if (!rows.length) {
      $("lb-table-wrap").innerHTML = `<div class="card muted">No matching recipes.</div>`;
      return;
    }

    const body = rows.map((c) => {
      const cnt = countForTasks(c, tasks);
      const selected = c.id === state.selectedCandidateId ? "selected" : "";
      return `<tr class="clickable ${selected}" data-cid="${esc(c.id)}">
        <td><strong>${esc(c.technique)}</strong></td>
        <td><code>${esc(c.id)}</code></td>
        <td><code>${esc(c.recipe_preset)}</code></td>
        <td>${c.executable ? progressBar(cnt.reqPass, cnt.reqTot) : "—"}</td>
        <td>${c.executable ? progressBar(cnt.strPass, cnt.strTot) : "—"}</td>
        <td>${c.executable ? `${cnt.reqPass + cnt.strPass}/${cnt.total}` : "—"}</td>
        <td>${c.executable ? `${cnt.measured}/${cnt.total}` : "—"}</td>
        <td>${pill(c.status)}</td>
      </tr>`;
    }).join("");

    $("lb-table-wrap").innerHTML = `<table>
      <thead><tr>
        <th>Family</th><th>Global Recipe</th><th>Preset</th>
        <th>Required</th><th>Stretch</th><th>Total Pass</th><th>Measured</th><th>Status</th>
      </tr></thead>
      <tbody>${body}</tbody>
    </table>`;

    $("lb-table-wrap").querySelectorAll("tr[data-cid]").forEach((tr) => {
      tr.addEventListener("click", () => {
        state.selectedCandidateId = tr.dataset.cid;
        renderLeaderboard();
        renderCandidateDetail();
      });
    });

    if (!state.selectedCandidateId && rows[0]) {
      state.selectedCandidateId = rows[0].id;
    }
    renderCandidateDetail();
  }

  function renderCandidateDetail() {
    const box = $("candidate-detail");
    const cand = (state.data.candidates || []).find((c) => c.id === state.selectedCandidateId);
    if (!cand) {
      box.classList.add("hidden");
      return;
    }
    box.classList.remove("hidden");
    const tasks = filteredTasks();
    const rows = tasks.map((t) => {
      const o = (cand.task_outcomes || {})[t.id] || { status: "NOT_RUN" };
      const gifBtn = o.gif_relpath
        ? `<button class="btn-link" data-gif="${esc(o.gif_relpath)}" data-title="${esc(cand.id)} · ${esc(t.id)} (${esc(o.status)})" type="button">View GIF</button>`
        : `<span class="muted">—</span>`;
      const failed = (o.failed_bounds || []).length ? `<div class="muted">Failed: ${esc(o.failed_bounds.join("; "))}</div>` : "";
      const wall = typeof o.wall_seconds === "number" ? `${o.wall_seconds.toFixed(1)}s` : "—";
      const term = o.status !== "NOT_RUN" ? `${o.terminal_passing ?? 0}/${o.required_terminal_checks ?? t.minimum_stable_checks}` : "—";
      return `<tr>
        <td><code>${esc(t.id)}</code><div class="muted">T${t.tier} · ${esc(t.adapter)} · ${esc(t.importance)}</div></td>
        <td>${pill(o.status)}${failed}</td>
        <td>${esc(term)}</td>
        <td>${esc(wall)}</td>
        <td>${gifBtn}</td>
      </tr>`;
    }).join("");

    const factors = (cand.changed_factors || []).map((f) => `<span class="chip">${esc(f)}</span>`).join("");
    box.innerHTML = `
      <div class="detail-head">
        <div>
          <h3><code>${esc(cand.id)}</code> · ${esc(cand.technique)} ${pill(cand.status)}</h3>
          <div class="muted">Preset: <code>${esc(cand.recipe_preset)}</code>${cand.parent ? ` · Parent: <code>${esc(cand.parent)}</code>` : ""} · Fingerprint: <code>${esc((cand.candidate_fingerprint || "").slice(0, 12))}</code></div>
        </div>
      </div>
      ${factors ? `<div class="chip-list" style="margin-bottom:10px">${factors}</div>` : ""}
      ${cand.executable ? `<div class="table-wrap"><table>
        <thead><tr><th>Task</th><th>Verdict</th><th>Terminal</th><th>Wall</th><th>Training GIF</th></tr></thead>
        <tbody>${rows}</tbody>
      </table></div>` : `<p class="muted">Historical read-only declaration (pre-strict-online replay policy).</p>`}
    `;

    box.querySelectorAll("button[data-gif]").forEach((btn) => {
      btn.addEventListener("click", () => openGifModal(btn.dataset.title, btn.dataset.gif));
    });
  }

  function renderCapabilityMatrix() {
    const d = state.data;
    const caps = d.capabilities || [];
    const matrix = d.capability_matrix || {};
    const fams = matrix.families || [];
    const cells = matrix.cells || {};
    const q = state.capSearch.trim().toLowerCase();

    const filtered = caps.filter((c) => !q || `${c.id} ${c.title} ${c.domain_scope}`.toLowerCase().includes(q));
    if (!filtered.length) {
      $("cap-matrix-wrap").innerHTML = `<div class="card muted">No capabilities declared in this snapshot yet. Merge the Theory ↔ Capability graph to populate this matrix.</div>`;
      $("cap-detail").classList.add("hidden");
      return;
    }

    const head = `<tr><th>Capability</th><th>Scope</th>${fams.map((f) => `<th>${esc(f)}</th>`).join("")}</tr>`;
    const body = filtered.map((c) => {
      const row = cells[c.id] || {};
      const cols = fams.map((f) => {
        const cell = row[f] || { status: "no_probe" };
        const st = String(cell.status || "no_probe").toUpperCase();
        return `<td class="matrix-cell" data-cap="${esc(c.id)}" data-fam="${esc(f)}">${pill(st, statusClass(st))}</td>`;
      }).join("");
      return `<tr>
        <td><strong>${esc(c.title || c.id)}</strong><div class="muted"><code>${esc(c.id)}</code></div></td>
        <td><span class="chip">${esc(c.domain_scope || "—")}</span></td>
        ${cols}
      </tr>`;
    }).join("");

    $("cap-matrix-wrap").innerHTML = `<table><thead>${head}</thead><tbody>${body}</tbody></table>`;
    $("cap-matrix-wrap").querySelectorAll("td[data-cap]").forEach((td) => {
      td.addEventListener("click", () => {
        state.selectedCap = { capId: td.dataset.cap, family: td.dataset.fam };
        renderCapabilityDetail();
      });
    });
    renderCapabilityDetail();
  }

  function renderCapabilityDetail() {
    const box = $("cap-detail");
    if (!state.selectedCap) {
      box.classList.add("hidden");
      return;
    }
    const { capId, family } = state.selectedCap;
    const cap = (state.data.capabilities || []).find((c) => c.id === capId);
    const cell = ((state.data.capability_matrix || {}).cells || {})[capId]?.[family] || {};
    const tmap = taskMap();
    const isoTasks = cell.isolated_tasks || [];
    const witnesses = isoTasks.map((tid) => {
      const t = tmap.get(tid);
      const metrics = (t?.isolation_metrics || {})[capId] || [];
      return `<li><code>${esc(tid)}</code> — witnesses: ${metrics.length ? metrics.map((m) => `<code>${esc(m)}</code>`).join(", ") : "<span class='muted'>none</span>"}</li>`;
    }).join("");

    box.classList.remove("hidden");
    box.innerHTML = `
      <div class="detail-head">
        <h3>${esc(cap?.title || capId)} × ${esc(family)} ${pill(String(cell.status || "no_probe").toUpperCase(), statusClass(cell.status))}</h3>
        <code>${esc(capId)}</code>
      </div>
      <p>${esc(cap?.description || "")}</p>
      <div class="cards-grid">
        <div class="card">
          <h4>Isolated Tasks &amp; Gate Witnesses</h4>
          ${witnesses ? `<ul>${witnesses}</ul>` : `<p class="muted">No isolating tasks declared yet.</p>`}
        </div>
        <div class="card">
          <h4>Primary Observables &amp; Bypass Risks</h4>
          <div class="chip-list">${(cap?.primary_observables || []).map((o) => `<span class="chip">${esc(o)}</span>`).join("") || "<span class='muted'>—</span>"}</div>
          ${(cap?.bypass_risks || []).length ? `<ul>${cap.bypass_risks.map((r) => `<li>${esc(r)}</li>`).join("")}</ul>` : ""}
        </div>
      </div>
    `;
  }

  function renderTheory() {
    const d = state.data;
    const audit = d.theory_audit || {};
    const badge = $("theory-audit-badge");
    badge.textContent = audit.available === false ? "Not populated" : audit.ok ? "Audit PASS" : `Audit FAIL (${(audit.errors || []).length})`;
    badge.className = `pill ${audit.available === false ? "" : audit.ok ? "pass" : "fail"}`;

    const gaps = audit.gaps || {};
    const gapCards = [
      ["Unisolated Capabilities", gaps.unisolated_capabilities || []],
      ["Unexercised Capabilities", gaps.unexercised_capabilities || []],
      ["Unexplained Capabilities", gaps.unexplained_capabilities || []],
      ["Untested Theories", gaps.untested_theories || []],
      ["Contested Theories", gaps.contested_theories || []],
    ];
    $("theory-gaps").innerHTML = gapCards.map(([label, items]) => `
      <div class="card">
        <h4>${esc(label)} (${items.length})</h4>
        <div class="chip-list">${items.length ? items.map((x) => `<span class="chip">${esc(x)}</span>`).join("") : `<span class="muted">None</span>`}</div>
      </div>
    `).join("");

    const principles = d.principles || [];
    $("theory-principles").innerHTML = principles.length
      ? `<h3>Cross-Cutting Principles</h3><div class="cards-grid">${principles.map((p) => `
          <div class="card">
            <h4>${esc(p.title || p.id)} <code>${esc(p.id)}</code></h4>
            <p class="muted">${esc(p.statement || p.question || "")}</p>
            <div class="chip-list">${(p.capabilities || []).map((c) => `<span class="chip">${esc(c)}</span>`).join("")}</div>
          </div>`).join("")}</div>`
      : "";

    const theories = d.theories || [];
    const deduced = audit.deduced_theory_tasks || {};
    $("theory-list").innerHTML = theories.length
      ? `<h3>Theories &amp; Falsifiers</h3><div class="cards-grid">${theories.map((t) => {
          const tasks = deduced[t.id] || [];
          return `<div class="card">
            <h4>${esc(t.title || t.id)} ${pill(t.status || "active")}</h4>
            <p>${esc(t.statement || "")}</p>
            ${t.falsifier ? `<p class="muted"><strong>Falsifier:</strong> ${esc(t.falsifier)}</p>` : ""}
            <div class="muted" style="margin-top:6px">Capabilities (${(t.capabilities || []).length}):</div>
            <div class="chip-list">${(t.capabilities || []).map((c) => `<span class="chip">${esc(c)}</span>`).join("")}</div>
            <div class="muted" style="margin-top:6px">Deduced Tasks (${tasks.length}):</div>
            <div class="chip-list">${tasks.map((tid) => `<span class="chip">${esc(tid)}</span>`).join("") || `<span class="muted">None</span>`}</div>
          </div>`;
        }).join("")}</div>`
      : `<div class="card muted">No theories registered in this snapshot yet.</div>`;
  }

  function renderStudiesAndMedia() {
    const studies = state.data.studies || [];
    $("studies-list").innerHTML = studies.length
      ? `<div class="cards-grid">${studies.map((s) => `
          <div class="card">
            <h4>${esc(s.title || s.id)} ${pill(s.status || "planned")}</h4>
            <div class="muted"><code>${esc(s.id)}</code> · loop: <code>${esc(s.loop_type || "—")}</code> · candidate: <code>${esc(s.candidate || "—")}</code> vs <code>${esc(s.control || "—")}</code></div>
            <p><strong>Hypothesis:</strong> ${esc(s.hypothesis || "")}</p>
            <p class="muted"><strong>Prediction:</strong> ${esc(s.prediction || "")}</p>
            <p class="muted"><strong>Falsifier:</strong> ${esc(s.falsifier || "")}</p>
            ${(s.readout?.conclusion || s.conclusion) ? `<p><strong>Conclusion:</strong> ${esc(s.readout?.conclusion || s.conclusion)}</p>` : ""}
            ${(s.readout?.next_action || s.next_action) ? `<p class="muted"><strong>Next:</strong> ${esc(s.readout?.next_action || s.next_action)}</p>` : ""}
          </div>`).join("")}</div>`
      : `<div class="card muted">No frozen study cards recorded yet.</div>`;

    const media = state.data.media || [];
    const famSel = $("media-family");
    const taskSel = $("media-task");
    if (famSel.options.length <= 1) {
      const fams = [...new Set(media.map((m) => m.family_id))].sort();
      for (const f of fams) famSel.add(new Option(f, f));
    }
    if (taskSel.options.length <= 1) {
      const tids = [...new Set(media.map((m) => m.task_id))].sort();
      for (const t of tids) taskSel.add(new Option(t, t));
    }

    const visible = media.filter((m) => {
      if (state.mediaFamily !== "all" && m.family_id !== state.mediaFamily) return false;
      if (state.mediaTask !== "all" && m.task_id !== state.mediaTask) return false;
      if (state.mediaVerdict !== "all" && String(m.verdict || "").toUpperCase() !== state.mediaVerdict) return false;
      return true;
    }).slice(0, 60);

    $("media-grid").innerHTML = visible.length
      ? visible.map((m) => {
          const url = resolveUrl(m.gif_relpath);
          const title = `${m.candidate_id} · ${m.task_id} (${m.verdict || "—"})`;
          return `<div class="media-card" data-gif="${esc(m.gif_relpath)}" data-title="${esc(title)}">
            <img src="${esc(url)}" alt="${esc(title)}" loading="lazy">
            <div class="media-meta">
              <div><strong>${esc(m.task_id)}</strong> ${pill(m.verdict || "—")}</div>
              <div class="muted"><code>${esc(m.candidate_id)}</code></div>
            </div>
          </div>`;
        }).join("")
      : `<div class="card muted">No training GIFs match the active filter.</div>`;

    $("media-grid").querySelectorAll(".media-card").forEach((card) => {
      card.addEventListener("click", () => openGifModal(card.dataset.title, card.dataset.gif));
    });
  }

  function renderCaveats() {
    const caveats = state.data.caveats || [];
    $("caveats-box").innerHTML = `<h3>Protocol &amp; Scientific Caveats</h3><ul>${caveats.map((c) => `<li>${esc(c)}</li>`).join("")}</ul>`;
  }

  function openGifModal(title, gifRelpath) {
    const url = resolveUrl(gifRelpath);
    $("gif-modal-title").textContent = title;
    $("gif-modal-body").innerHTML = `
      <img src="${esc(url)}" alt="${esc(title)}">
      <div class="muted" style="margin-top:8px">
        Source: <a href="${esc(url)}" target="_blank" rel="noopener noreferrer"><code>${esc(gifRelpath)}</code> ↗</a>
      </div>`;
    $("gif-modal").classList.remove("hidden");
  }

  function switchTab(tab) {
    state.tab = tab;
    document.querySelectorAll(".tab").forEach((el) => el.classList.toggle("active", el.dataset.tab === tab));
    ["leaderboard", "capabilities", "theory", "studies"].forEach((name) => {
      $(`tab-${name}`).classList.toggle("hidden", name !== tab);
    });
  }

  function bindEvents() {
    document.querySelectorAll(".tab").forEach((el) => {
      el.addEventListener("click", () => switchTab(el.dataset.tab));
    });
    $("lb-mode-group").querySelectorAll(".seg").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.lbMode = btn.dataset.mode;
        $("lb-mode-group").querySelectorAll(".seg").forEach((b) => b.classList.toggle("active", b === btn));
        state.selectedCandidateId = null;
        renderLeaderboard();
      });
    });
    $("filter-tier").addEventListener("change", (e) => { state.tierFilter = e.target.value; renderLeaderboard(); });
    $("filter-adapter").addEventListener("change", (e) => { state.adapterFilter = e.target.value; renderLeaderboard(); });
    $("lb-search").addEventListener("input", (e) => { state.lbSearch = e.target.value; renderLeaderboard(); });
    $("cap-search").addEventListener("input", (e) => { state.capSearch = e.target.value; renderCapabilityMatrix(); });
    $("media-family").addEventListener("change", (e) => { state.mediaFamily = e.target.value; renderStudiesAndMedia(); });
    $("media-task").addEventListener("change", (e) => { state.mediaTask = e.target.value; renderStudiesAndMedia(); });
    $("media-verdict").addEventListener("change", (e) => { state.mediaVerdict = e.target.value; renderStudiesAndMedia(); });
    $("gif-modal-close").addEventListener("click", () => $("gif-modal").classList.add("hidden"));
    $("gif-modal").addEventListener("click", (e) => { if (e.target.id === "gif-modal") $("gif-modal").classList.add("hidden"); });
    $("theme-toggle").addEventListener("click", () => {
      const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      document.documentElement.dataset.theme = next;
      $("theme-toggle").textContent = next === "dark" ? "☀️" : "🌙";
    });
  }

  async function init() {
    bindEvents();
    switchTab(["leaderboard", "capabilities", "theory", "studies"].includes(CFG.initialTab) ? CFG.initialTab : "leaderboard");
    const url = resolveUrl(CFG.dataPath);
    try {
      const resp = await fetch(url, { cache: "no-cache" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${url}`);
      state.data = await resp.json();
      renderProvenance();
      renderKPIs();
      renderLeaderboard();
      renderCapabilityMatrix();
      renderTheory();
      renderStudiesAndMedia();
      renderCaveats();
    } catch (err) {
      const banner = $("error-banner");
      banner.classList.remove("hidden");
      banner.innerHTML = `Failed to load <code>${esc(url)}</code>: ${esc(err.message)}. `
        + `Check <a href="https://huggingface.co/datasets/${esc(CFG.dataset)}" target="_blank" rel="noopener noreferrer">${esc(CFG.dataset)}</a> `
        + `or preview locally with <code>?local=1&amp;data_path=data/leaderboard.json</code>.`;
    }
  }

  init();
})();
