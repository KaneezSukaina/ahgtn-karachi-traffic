const STATE = {
  focusNode: 3,
  focusHorizon: 1,
  showAdaptive: true,
  lastPred: null,
  results: null,
  timeline: null,
};

const CLS_COLORS = ["#10b981", "#f59e0b", "#ef4444"];
const CLS_NAMES = ["Free Flow", "Moderate", "Severe"];

const PRESETS = {
  peak:     { hour: 18.0, demand: 1.20, rain: 0.00, inc: 0.00, incNode: 3, moto: 0.43 },
  incident: { hour: 17.5, demand: 1.15, rain: 0.00, inc: 0.92, incNode: 3, moto: 0.40 },
  rain:     { hour: 16.5, demand: 1.10, rain: 0.88, inc: 0.25, incNode: 2, moto: 0.31 },
  morning:  { hour: 8.5,  demand: 1.12, rain: 0.00, inc: 0.00, incNode: 5, moto: 0.44 },
  night:    { hour: 2.5,  demand: 0.35, rain: 0.00, inc: 0.00, incNode: 0, moto: 0.30 },
};

function fmtHour(h) {
  const hh = Math.floor(h);
  const mm = Math.round((h - hh) * 60);
  return `${String(hh).padStart(2, "0")}:${String(mm).padStart(2, "0")}`;
}

function getPayload() {
  return {
    hour: parseFloat(document.getElementById("ctrl-hour").value),
    demand_scale: parseFloat(document.getElementById("ctrl-demand").value),
    rain_intensity: parseFloat(document.getElementById("ctrl-rain").value),
    incident_severity: parseFloat(document.getElementById("ctrl-inc").value),
    incident_node: parseInt(document.getElementById("ctrl-inc-node").value, 10),
    motorcycle_share: parseFloat(document.getElementById("ctrl-moto").value),
    focus_node: STATE.focusNode,
    focus_horizon: STATE.focusHorizon,
  };
}

function syncLabels() {
  document.getElementById("val-hour").textContent = fmtHour(parseFloat(document.getElementById("ctrl-hour").value));
  document.getElementById("val-demand").textContent = `${parseFloat(document.getElementById("ctrl-demand").value).toFixed(2)}×`;
  document.getElementById("val-rain").textContent = parseFloat(document.getElementById("ctrl-rain").value).toFixed(2);
  document.getElementById("val-inc").textContent = parseFloat(document.getElementById("ctrl-inc").value).toFixed(2);
  document.getElementById("val-moto").textContent = `${Math.round(parseFloat(document.getElementById("ctrl-moto").value) * 100)}%`;
}

async function runPredict() {
  syncLabels();
  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(getPayload()),
  });
  const data = await res.json();
  if (data.error) return;
  STATE.lastPred = data;
  renderCorridorSVG(data);
  renderFocusDetails(data);
}

function renderCorridorSVG(data) {
  const svg = document.getElementById("corridor-svg");
  const nodes = data.nodes;
  const phys = data.physical_adj;
  const adp = data.adaptive_adj;
  const hz = STATE.focusHorizon;

  let html = `<defs>
    <filter id="glow"><feGaussianBlur stdDeviation="4" result="coloredBlur"/><feMerge>
      <feMergeNode in="coloredBlur"/><feMergeNode in="SourceGraphic"/>
    </feMerge></filter>
  </defs>`;

  // Corridor backbone guide
  const pathD = nodes.map((n, i) => `${i === 0 ? "M" : "L"}${n.x},${n.y}`).join(" ");
  html += `<path d="${pathD}" fill="none" stroke="#1e293b" stroke-width="26" stroke-linecap="round" stroke-linejoin="round"/>`;

  // Physical directed links
  for (let i = 0; i < nodes.length - 1; i++) {
    const a = nodes[i], b = nodes[i + 1];
    html += `<line x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}" stroke="#64748b" stroke-width="4" stroke-opacity="0.8"/>`;
  }

  // Learned adaptive non-local edges
  if (STATE.showAdaptive) {
    for (let i = 0; i < nodes.length; i++) {
      for (let j = 0; j < nodes.length; j++) {
        if (i === j || Math.abs(i - j) === 1) continue;
        const w = adp[i][j];
        if (w < 0.14) continue;
        const a = nodes[j], b = nodes[i];
        const mx = (a.x + b.x) / 2;
        const my = Math.min(a.y, b.y) - 38 - 18 * Math.abs(i - j);
        html += `<path d="M${a.x},${a.y} Q${mx},${my} ${b.x},${b.y}" fill="none"
          stroke="#a78bfa" stroke-width="${(1.5 + w * 4.5).toFixed(1)}" stroke-dasharray="6,5" stroke-opacity="${Math.min(0.85, w * 2.4).toFixed(2)}"/>`;
      }
    }
  }

  // Nodes
  nodes.forEach((n) => {
    const hObj = n.horizons[hz];
    const color = CLS_COLORS[hObj.predicted_class];
    const isFocus = n.index === STATE.focusNode;
    const r = isFocus ? 28 : 22;
    html += `<g class="svg-node" data-idx="${n.index}" style="cursor:pointer">
      ${isFocus ? `<circle cx="${n.x}" cy="${n.y}" r="${r + 8}" fill="none" stroke="#14b8a6" stroke-width="2.5" stroke-dasharray="5,4"/>` : ""}
      <circle cx="${n.x}" cy="${n.y}" r="${r}" fill="${color}" fill-opacity="0.22" stroke="${color}" stroke-width="3" ${isFocus ? 'filter="url(#glow)"' : ""}/>
      <text x="${n.x}" y="${n.y - 2}" text-anchor="middle" fill="#f8fafc" font-size="12" font-weight="700">${Math.round(hObj.predicted_flow)}</text>
      <text x="${n.x}" y="${n.y + 11}" text-anchor="middle" fill="#cbd5e1" font-size="8.5">v/5m</text>
      <text x="${n.x}" y="${n.y + r + 16}" text-anchor="middle" fill="#e2e8f0" font-size="11" font-weight="600">${n.id}</text>
      <text x="${n.x}" y="${n.y + r + 29}" text-anchor="middle" fill="#94a3b8" font-size="9.5">${n.name}</text>
    </g>`;
  });

  svg.innerHTML = html;
  svg.querySelectorAll(".svg-node").forEach((el) => {
    el.addEventListener("click", () => {
      STATE.focusNode = parseInt(el.dataset.idx, 10);
      runPredict();
    });
  });
}

function renderFocusDetails(data) {
  const n = data.nodes[STATE.focusNode];
  const hObj = n.horizons[STATE.focusHorizon];
  document.getElementById("focus-title").textContent = `${n.id} · ${n.name}`;
  const pill = document.getElementById("focus-pill");
  pill.textContent = `${hObj.label} (+${hObj.horizon_minutes}m)`;
  pill.className = `status-pill pill-${hObj.predicted_class}`;

  const kpis = n.horizons.map((h) => `
    <div class="kpi">
      <div class="k-label">+${h.horizon_minutes} min Forecast</div>
      <div class="k-val" style="color:${CLS_COLORS[h.predicted_class]}">${Math.round(h.predicted_flow)}</div>
      <div class="k-sub">${h.label} (${Math.round(h.probs[h.predicted_class] * 100)}%)</div>
    </div>`).join("");
  document.getElementById("focus-kpis").innerHTML = kpis;

  // Vehicle class mix bars
  const mix = data.focus_class_mix;
  const mixEntries = [
    ["Motorcycles", mix.motorcycle, "#38bdf8"],
    ["Cars", mix.car, "#14b8a6"],
    ["Rickshaws", mix.rickshaw, "#f59e0b"],
    ["Buses / Minibus", mix.bus_minibus, "#a78bfa"],
    ["Trucks", mix.truck, "#ef4444"],
  ];
  const maxMix = Math.max(1, ...mixEntries.map((e) => e[1]));
  document.getElementById("class-mix-bars").innerHTML = mixEntries.map(([lbl, val, col]) => `
    <div class="bar-item">
      <span>${lbl}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${(100 * val / maxMix).toFixed(1)}%;background:${col}"></div></div>
      <span class="bar-val">${val.toFixed(0)}</span>
    </div>`).join("");

  // Local SHAP explanation
  const ex = data.explanation;
  document.getElementById("xai-summary").textContent = ex.summary;
  const maxAttr = Math.max(1, ...ex.attributions.map((a) => a.abs_contribution));
  document.getElementById("xai-local-bars").innerHTML = ex.attributions.slice(0, 6).map((a) => {
    const col = a.contribution_vpm5 >= 0 ? "#f59e0b" : "#38bdf8";
    return `<div class="bar-item">
      <span>${a.label}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${(100 * a.abs_contribution / maxAttr).toFixed(1)}%;background:${col}"></div></div>
      <span class="bar-val">${a.contribution_vpm5 >= 0 ? "+" : ""}${a.contribution_vpm5.toFixed(1)}</span>
    </div>`;
  }).join("");
}

function renderBenchmarks(res) {
  const mBody = document.querySelector("#models-table tbody");
  const modelEntries = Object.entries(res.models);
  mBody.innerHTML = modelEntries.map(([name, m]) => {
    const rg = m.overall.regression, cl = m.overall.classification;
    const isBest = name.includes("AHGTN");
    return `<tr class="${isBest ? "highlight" : ""}">
      <td>${name}</td>
      <td>${rg.mae.toFixed(2)}</td>
      <td>${rg.rmse.toFixed(2)}</td>
      <td>${rg.wape_pct.toFixed(2)}</td>
      <td>${rg.r2.toFixed(4)}</td>
      <td>${(cl.macro_pr_auc ?? 0).toFixed(3)}</td>
      <td>${cl.macro_f1.toFixed(3)}</td>
      <td>${m.latency_ms_64win.toFixed(1)} ms</td>
    </tr>`;
  }).join("");

  if (res.multi_seed) {
    const ms = res.multi_seed;
    document.getElementById("multiseed-banner").innerHTML =
      `<strong>3-Seed AHGTN Stability (seeds 42, 101, 202):</strong> ` +
      `MAE ${ms.mae_mean.toFixed(2)} ± ${ms.mae_std.toFixed(2)} · ` +
      `R² ${ms.r2_mean.toFixed(4)} ± ${ms.r2_std.toFixed(4)} · ` +
      `Macro-F1 ${ms.f1_mean.toFixed(3)} ± ${ms.f1_std.toFixed(3)} · ` +
      `PR-AUC ${ms.pr_auc_mean.toFixed(3)} ± ${ms.pr_auc_std.toFixed(3)}`;
  }

  if (res.rare_case_stress_test && res.rare_case_stress_test.models) {
    const rc = res.rare_case_stress_test;
    document.getElementById("rare-pct").textContent = `${rc.pct_of_test.toFixed(1)}% · ${rc.num_disrupted_points} points`;
    document.querySelector("#rare-table tbody").innerHTML = Object.entries(rc.models).map(([nm, obj]) => `
      <tr class="${nm.includes("AHGTN") ? "highlight" : ""}">
        <td>${nm}</td>
        <td>${obj.regression.mae.toFixed(2)}</td>
        <td>${obj.regression.rmse.toFixed(2)}</td>
        <td>${obj.regression.r2.toFixed(4)}</td>
        <td>${obj.classification.macro_f1.toFixed(3)}</td>
      </tr>`).join("");
  }

  if (res.dropout_robustness) {
    renderDropoutChart(res.dropout_robustness);
  }

  const aBody = document.querySelector("#ablation-table tbody");
  const full = res.models["AHGTN (Proposed)"].overall;
  const abRows = [["AHGTN (Full)", full], ...Object.entries(res.ablations).map(([k, v]) => [k, v.overall])];
  aBody.innerHTML = abRows.map(([name, ov], i) => `
    <tr class="${i === 0 ? "highlight" : ""}">
      <td>${name}</td>
      <td>${ov.regression.mae.toFixed(2)}</td>
      <td>${ov.regression.rmse.toFixed(2)}</td>
      <td>${ov.regression.r2.toFixed(4)}</td>
      <td>${ov.classification.macro_f1.toFixed(3)}</td>
    </tr>`).join("");

  // Camera held out
  const ho = res.camera_held_out;
  document.getElementById("ho-cam").textContent = `${ho.camera_id} · ${ho.camera_name}`;
  const hoCards = [
    ["AHGTN (Observed)", ho.ahgtn_normal, "#10b981"],
    ["AHGTN (Camera Masked)", ho.ahgtn_held_out_masked, "#38bdf8"],
    ["Hist. Avg Fallback", ho.ha_reference, "#94a3b8"],
  ];
  document.getElementById("ho-cards").innerHTML = hoCards.map(([lbl, ov, col]) => `
    <div class="kpi">
      <div class="k-label">${lbl}</div>
      <div class="k-val" style="color:${col}">MAE ${ov.regression.mae.toFixed(1)}</div>
      <div class="k-sub">R² ${ov.regression.r2.toFixed(3)} · Macro-F1 ${ov.classification.macro_f1.toFixed(3)}</div>
    </div>`).join("");
}

function renderDropoutChart(dr) {
  const canvas = document.getElementById("dropout-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  const pad = { l: 44, r: 16, t: 18, b: 30 };
  ctx.clearRect(0, 0, W, H);
  const allVals = Object.values(dr.models).flat();
  const minY = Math.min(...allVals) * 0.92;
  const maxY = Math.max(...allVals) * 1.08;
  const xPos = (i) => pad.l + (i / (dr.rates_pct.length - 1)) * (W - pad.l - pad.r);
  const yPos = (v) => H - pad.b - ((v - minY) / Math.max(0.1, maxY - minY)) * (H - pad.t - pad.b);

  ctx.strokeStyle = "#1e293b"; ctx.fillStyle = "#94a3b8"; ctx.font = "11px sans-serif";
  for (let g = 0; g <= 4; g++) {
    const v = minY + ((maxY - minY) * g) / 4;
    ctx.beginPath(); ctx.moveTo(pad.l, yPos(v)); ctx.lineTo(W - pad.r, yPos(v)); ctx.stroke();
    ctx.fillText(v.toFixed(1), 6, yPos(v) + 4);
  }
  dr.rates_pct.forEach((r, i) => ctx.fillText(`${r}%`, xPos(i) - 8, H - 10));

  const styles = [
    ["Ridge ML", "#94a3b8"],
    ["TCN-GRU", "#38bdf8"],
    ["Fixed-Graph GNN", "#a78bfa"],
    ["AHGTN", "#14b8a6"],
  ];
  styles.forEach(([nm, col], idx) => {
    const arr = dr.models[nm];
    if (!arr) return;
    ctx.strokeStyle = col; ctx.lineWidth = nm === "AHGTN" ? 2.6 : 1.7;
    ctx.beginPath();
    arr.forEach((v, i) => (i === 0 ? ctx.moveTo(xPos(i), yPos(v)) : ctx.lineTo(xPos(i), yPos(v))));
    ctx.stroke();
    ctx.fillStyle = col;
    ctx.fillText(nm, pad.l + 8 + idx * 112, 13);
  });
}

function renderTimeline(tl) {
  document.getElementById("tl-cam-name").textContent = `${tl.camera_id} · ${tl.camera_name}`;
  const canvas = document.getElementById("timeline-canvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  const pad = { l: 52, r: 22, t: 20, b: 36 };
  ctx.clearRect(0, 0, W, H);

  const n = tl.true_flow_5m.length;
  const maxY = Math.max(...tl.true_flow_5m, ...tl.pred_flow_5m, ...tl.ha_flow_5m) * 1.12;
  const xPos = (i) => pad.l + (i / (n - 1)) * (W - pad.l - pad.r);
  const yPos = (v) => H - pad.b - (v / maxY) * (H - pad.t - pad.b);

  // Shade incident windows
  for (let i = 0; i < n; i++) {
    if (tl.incident_flag[i] > 0.2) {
      ctx.fillStyle = "rgba(239,68,68,0.18)";
      ctx.fillRect(xPos(i), pad.t, (W - pad.l - pad.r) / n + 1, H - pad.t - pad.b);
    }
  }

  // Horizontal grid
  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#94a3b8";
  ctx.font = "11px sans-serif";
  for (let g = 0; g <= 4; g++) {
    const val = (maxY * g) / 4;
    const y = yPos(val);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillText(Math.round(val), 12, y + 4);
  }

  const drawSeries = (arr, color, lw, dash = []) => {
    ctx.save();
    ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.setLineDash(dash);
    ctx.beginPath();
    arr.forEach((v, i) => {
      if (i === 0) ctx.moveTo(xPos(i), yPos(v));
      else ctx.lineTo(xPos(i), yPos(v));
    });
    ctx.stroke();
    ctx.restore();
  };

  drawSeries(tl.ha_flow_5m, "#64748b", 1.6, [5, 5]);
  drawSeries(tl.pred_flow_15m, "#38bdf8", 1.9);
  drawSeries(tl.pred_flow_5m, "#14b8a6", 2.2);
  drawSeries(tl.true_flow_5m, "#e2e8f0", 1.8);

  // X-axis labels
  ctx.fillStyle = "#94a3b8";
  for (let i = 0; i < n; i += 36) {
    const mins = tl.timestamps_min[i] % 1440;
    const hh = String(Math.floor(mins / 60)).padStart(2, "0");
    const mm = String(mins % 60).padStart(2, "0");
    ctx.fillText(`${hh}:${mm}`, xPos(i) - 14, H - 12);
  }
}

function renderGlobalXAI(res) {
  const ranked = res.explainability.global.ranked_features.slice(0, 10);
  const maxImp = Math.max(0.001, ...ranked.map((r) => r.share_pct));
  document.getElementById("global-xai-bars").innerHTML = ranked.map((r) => `
    <div class="bar-item">
      <span>${r.label}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${(100 * r.share_pct / maxImp).toFixed(1)}%;background:#14b8a6"></div></div>
      <span class="bar-val">${r.share_pct.toFixed(1)}%</span>
    </div>`).join("");

  // Faithfulness curve
  const fc = res.explainability.faithfulness;
  const canvas = document.getElementById("faith-canvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  const pad = { l: 48, r: 20, t: 20, b: 36 };
  ctx.clearRect(0, 0, W, H);
  const maxY = Math.max(...fc.top_k_mae_norm, ...fc.random_k_mae_norm) * 1.1;
  const minY = Math.min(...fc.top_k_mae_norm, ...fc.random_k_mae_norm) * 0.9;
  const xPos = (i) => pad.l + (i / (fc.k_removed.length - 1)) * (W - pad.l - pad.r);
  const yPos = (v) => H - pad.b - ((v - minY) / Math.max(0.01, maxY - minY)) * (H - pad.t - pad.b);

  ctx.strokeStyle = "#1e293b";
  ctx.fillStyle = "#94a3b8"; ctx.font = "11px sans-serif";
  for (let g = 0; g <= 4; g++) {
    const v = minY + ((maxY - minY) * g) / 4;
    ctx.beginPath(); ctx.moveTo(pad.l, yPos(v)); ctx.lineTo(W - pad.r, yPos(v)); ctx.stroke();
    ctx.fillText(v.toFixed(2), 8, yPos(v) + 4);
  }
  fc.k_removed.forEach((k, i) => ctx.fillText(`k=${k}`, xPos(i) - 10, H - 12));

  const plotLine = (arr, color) => {
    ctx.strokeStyle = color; ctx.lineWidth = 2.6;
    ctx.beginPath();
    arr.forEach((v, i) => (i === 0 ? ctx.moveTo(xPos(i), yPos(v)) : ctx.lineTo(xPos(i), yPos(v))));
    ctx.stroke();
    arr.forEach((v, i) => {
      ctx.fillStyle = color; ctx.beginPath(); ctx.arc(xPos(i), yPos(v), 3.6, 0, Math.PI * 2); ctx.fill();
    });
  };
  plotLine(fc.top_k_mae_norm, "#ef4444");
  plotLine(fc.random_k_mae_norm, "#38bdf8");

  ctx.fillStyle = "#ef4444"; ctx.fillText("Top-k Removed", W - 120, 32);
  ctx.fillStyle = "#38bdf8"; ctx.fillText("Random-k Removed", W - 120, 48);

  // Heatmaps
  const buildHM = (title, mat, rgb) => {
    const maxV = Math.max(0.01, ...mat.flat());
    const cells = mat.flat().map((v) => {
      const a = 0.12 + 0.85 * (v / maxV);
      return `<div class="hm-cell" style="background:rgba(${rgb},${a.toFixed(2)})">${v.toFixed(2)}</div>`;
    }).join("");
    return `<div class="matrix-box"><h4>${title}</h4><div class="heatmap">${cells}</div></div>`;
  };
  document.getElementById("matrix-grid").innerHTML =
    buildHM("Physical Adjacency", res.graphs.physical_adj, "20,184,166") +
    buildHM("Learned Adaptive Adjacency", res.graphs.adaptive_adj, "167,139,250");
}

function wireEvents() {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
      if (btn.dataset.tab === "timeline" && STATE.timeline) renderTimeline(STATE.timeline);
      if (btn.dataset.tab === "xai" && STATE.results) renderGlobalXAI(STATE.results);
    });
  });

  document.querySelectorAll("#horizon-switch button").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#horizon-switch button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      STATE.focusHorizon = parseInt(btn.dataset.hz, 10);
      runPredict();
    });
  });

  document.getElementById("toggle-adaptive").addEventListener("change", (e) => {
    STATE.showAdaptive = e.target.checked;
    if (STATE.lastPred) renderCorridorSVG(STATE.lastPred);
  });

  ["ctrl-hour", "ctrl-demand", "ctrl-rain", "ctrl-inc", "ctrl-inc-node", "ctrl-moto"].forEach((id) => {
    document.getElementById(id).addEventListener("input", () => runPredict());
  });

  document.querySelectorAll(".preset").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = PRESETS[btn.dataset.preset];
      document.getElementById("ctrl-hour").value = p.hour;
      document.getElementById("ctrl-demand").value = p.demand;
      document.getElementById("ctrl-rain").value = p.rain;
      document.getElementById("ctrl-inc").value = p.inc;
      document.getElementById("ctrl-inc-node").value = p.incNode;
      document.getElementById("ctrl-moto").value = p.moto;
      runPredict();
    });
  });
}

async function init() {
  wireEvents();
  const [resR, tlR] = await Promise.all([fetch("/api/results"), fetch("/api/timeline")]);
  STATE.results = await resR.json();
  STATE.timeline = await tlR.json();
  renderBenchmarks(STATE.results);
  renderTimeline(STATE.timeline);
  renderGlobalXAI(STATE.results);
  await runPredict();
}

init();
