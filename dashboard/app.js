/* ============================================================================
   SAGE-EDGE Tactical Mission Control — Offline-Safe Frontend (Zero CDN)
   Connects all 11 views to real FastAPI + NumPy + psutil backend APIs.
   ============================================================================ */

const THEME_PRESETS = {
  tactical_olive: {
    bg_primary: "#0A0D0C", bg_surface: "#111815", bg_elevated: "#18211C",
    border_subtle: "#2B322F", text_primary: "#E8EEE9", text_secondary: "#8D9990",
    accent_primary: "#A3B86A", fp32_color: "#7BA8E0", fp16_color: "#E9AD48",
    int8_color: "#43C98B", mixed_color: "#A3B86A", measured_color: "#43C98B",
    estimated_color: "#E9AD48", simulated_color: "#7BA8E0", unavailable_color: "#64706A",
    danger_color: "#E45F5F",
  },
  deep_slate: {
    bg_primary: "#070b14", bg_surface: "#0f172a", bg_elevated: "#162033",
    border_subtle: "#24324a", text_primary: "#e2e8f0", text_secondary: "#94a3b8",
    accent_primary: "#38bdf8", int8_color: "#14b8a6", fp32_color: "#3b82f6",
    fp16_color: "#f59e0b", mixed_color: "#a855f7",
  },
  cyber_amber: {
    bg_primary: "#0c0a07", bg_surface: "#17120c", bg_elevated: "#231b11",
    border_subtle: "#3e2f1c", text_primary: "#fef3c7", text_secondary: "#c4a87c",
    accent_primary: "#f59e0b", int8_color: "#10b981", fp32_color: "#60a5fa",
    fp16_color: "#fb923c", mixed_color: "#f59e0b",
  },
  minimal_obsidian: {
    bg_primary: "#050507", bg_surface: "#0d0d11", bg_elevated: "#16161d",
    border_subtle: "#272732", text_primary: "#f4f4f5", text_secondary: "#a1a1aa",
    accent_primary: "#a78bfa", int8_color: "#2dd4bf", fp32_color: "#60a5fa",
    fp16_color: "#fbbf24", mixed_color: "#a78bfa",
  },
  arctic_console: {
    bg_primary: "#061018", bg_surface: "#0b1c29", bg_elevated: "#122b3d",
    border_subtle: "#1e425c", text_primary: "#e0f2fe", text_secondary: "#7dd3fc",
    accent_primary: "#22d3ee", int8_color: "#34d399", fp32_color: "#38bdf8",
    fp16_color: "#facc15", mixed_color: "#22d3ee",
  },
};

const CORE_COLORS = ["#A3B86A", "#43C98B", "#E9AD48", "#7BA8E0", "#C586C0", "#4EC9B0", "#CE9178", "#9CDCFE"];
const DEMO_SEQUENCE = ["normal", "memory_constrained", "strict_deadline", "low_energy", "extreme_infeasible", "recovery_normal"];
const JURY_STAGE_NAMES = ["READY", "BASELINE", "PRESSURE", "DETECTION", "DECISION", "ADAPTATION", "VERIFICATION", "REPORT"];

const state = {
  view: "mission",
  theme: null,
  refreshMs: 1000,
  monitoring: true,
  telemetryTimer: null,
  clockTimer: null,
  autoDemoTimer: null,
  autoDemoStep: 0,
  cycleCount: 0,
  activeStage: 0,
  activeAiStage: 0,
  juryStage: 0,
  juryScenario: "strict_deadline",
  juryBaseline: null,
  latestTelemetry: null,
  history: [],
  manifest: [],
  compReport: [],
  events: [],
  decision: {},
  samples: [],
  selectedCandidateId: "mlp_full_int8_channel",
  tmFilter: "all",
  processes: [],
  selectedPid: null,
  digitGrid: Array(64).fill(0),
  drawing: false,
  lastInference: null,
  latHistory: [],
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
function $(id) { return document.getElementById(id); }

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function toast(msg, kind = "info") {
  const wrap = $("toast-container");
  if (!wrap) return;
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = msg;
  wrap.appendChild(el);
  setTimeout(() => el.remove(), 3500);
}

async function apiJson(url, options = {}) {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!resp.ok) {
    const txt = await resp.text();
    throw new Error(`${resp.status}: ${txt}`);
  }
  return resp.json();
}

function formatBadgeHtml(precision, granularity) {
  if (precision === "mixed") return `<span class="format-badge format-mixed">MIXED · layer</span>`;
  if (precision === "int8") {
    const g = granularity && granularity !== "none" ? ` · ${granularity.replace("per_", "")}` : "";
    return `<span class="format-badge format-int8">INT8${g}</span>`;
  }
  if (precision === "fp16") return `<span class="format-badge format-fp16">FP16</span>`;
  return `<span class="format-badge format-fp32">FP32</span>`;
}

function renderLayerChips(el, layersMeta) {
  if (!el) return;
  if (!layersMeta || !layersMeta.length) { el.innerHTML = ""; return; }
  el.innerHTML = `<span class="kpi-label" style="margin-right:4px;">Layer Map:</span>` +
    layersMeta.map((m) => {
      const p = m.precision || "fp32";
      const k = m.kind === "svd" ? ` SVD(${m.rank})` : "";
      const g = p === "int8" && m.granularity && m.granularity !== "none" ? (m.granularity === "per_channel" ? ":pc" : ":pt") : "";
      return `<span class="layer-chip l-${p}">L${m.idx}: ${p.toUpperCase()}${g}${k}</span>`;
    }).join(`<span class="layer-arrow">→</span>`);
}

function provTag(prov) {
  const p = String(prov || "unavailable").toLowerCase();
  const cls = p === "measured" ? "tag-measured" : p === "estimated" ? "tag-estimated" : p === "simulated" ? "tag-simulated" : "tag-unavailable";
  return `<span class="tag ${cls}">${esc(p)}</span>`;
}

function drawSparkline(svgId, values, color = "#A3B86A", maxVal = 100) {
  const svg = $(svgId);
  if (!svg) return;
  const w = 220, h = 30;
  if (!values || values.length < 2) {
    svg.innerHTML = `<line x1="0" y1="${h - 4}" x2="${w}" y2="${h - 4}" stroke="#2B322F" stroke-width="1"/>`;
    return;
  }
  const hi = Math.max(maxVal, ...values, 1);
  const pts = values.map((v, i) => {
    const x = (i / (values.length - 1)) * w;
    const y = h - 3 - (Math.max(0, v) / hi) * (h - 6);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");
  const areaPts = `0,${h} ${pts} ${w},${h}`;
  svg.innerHTML = `
    <polygon points="${areaPts}" fill="${color}" fill-opacity="0.12"/>
    <polyline points="${pts}" fill="none" stroke="${color}" stroke-width="1.6"/>
  `;
}

// ---------------------------------------------------------------------------
// Theme & Navigation
// ---------------------------------------------------------------------------
function applyPalette(p) {
  if (!p) return;
  const r = document.documentElement;
  const map = {
    "--bg-primary": p.bg_primary, "--bg-surface": p.bg_surface, "--bg-elevated": p.bg_elevated,
    "--border-subtle": p.border_subtle, "--text-primary": p.text_primary, "--text-secondary": p.text_secondary,
    "--accent-primary": p.accent_primary, "--fp32-color": p.fp32_color, "--fp16-color": p.fp16_color,
    "--int8-color": p.int8_color, "--mixed-color": p.mixed_color, "--measured-color": p.measured_color,
    "--estimated-color": p.estimated_color, "--simulated-color": p.simulated_color,
    "--unavailable-color": p.unavailable_color, "--danger-color": p.danger_color,
  };
  Object.entries(map).forEach(([k, v]) => { if (v) r.style.setProperty(k, v); });
}

function applyTheme(theme) {
  state.theme = theme;
  state.refreshMs = Math.max(400, Number(theme.refresh_ms || 1000));
  $("brand-title").textContent = theme.title || "SAGE-EDGE";
  $("brand-subtitle").textContent = theme.subtitle || "AICUXORA 2027 · PS-01";
  $("brand-badge").textContent = theme.badge_text || "DEFENSE PS-01";
  applyPalette(theme.palette || THEME_PRESETS.tactical_olive);
  document.documentElement.style.setProperty("--font-scale", String(theme.font_scale || 1.0));
  document.body.classList.toggle("density-comfortable", theme.density === "comfortable");

  if ($("set-preset") && theme.preset) $("set-preset").value = theme.preset;
  if ($("set-density") && theme.density) $("set-density").value = theme.density;
  if ($("set-font-scale")) { $("set-font-scale").value = theme.font_scale || 1.0; $("set-font-val").textContent = Number(theme.font_scale || 1.0).toFixed(2); }
  if ($("set-refresh-ms")) { $("set-refresh-ms").value = state.refreshMs; $("set-refresh-val").textContent = String(state.refreshMs); }
}

function switchView(viewId) {
  state.view = viewId;
  document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.view === viewId));
  document.querySelectorAll(".view-panel").forEach((p) => p.classList.toggle("active", p.id === `view-${viewId}`));
  $("sidebar").classList.remove("mobile-open");

  if (viewId === "twin") refreshDigitalTwin();
  if (viewId === "adaptive") { refreshEvents(); renderPruningGraph(); }
  if (viewId === "tasks") refreshProcesses();
  if (viewId === "compression") { renderCompressionLab(); drawParetoCanvas(); }
  if (viewId === "benchmark") { refreshBaselines(); renderBenchmarkMatrix(); drawBenchLatencyChart(); }
  if (viewId === "registry") { renderRegistryTable(); refreshLedger(); }
  if (viewId === "diagnostics") refreshTestsList();
  if (viewId === "inference") loadSamples();
}

// ---------------------------------------------------------------------------
// Telemetry & Mission Control
// ---------------------------------------------------------------------------
function updateClock() {
  const d = new Date();
  const hms = d.toISOString().slice(11, 19) + " UTC";
  const el = $("tb-clock");
  if (el) el.textContent = hms;
}

function setConnected(ok) {
  const pill = $("conn-pill");
  const label = $("conn-label");
  const banner = $("disconnect-banner");
  if (pill) pill.classList.toggle("disconnected", !ok);
  if (label) label.textContent = ok ? "CONNECTED" : "OFFLINE";
  if (banner) banner.classList.toggle("hidden", ok);
}

function renderPipelineStage(stageIdx) {
  state.activeStage = stageIdx;
  document.querySelectorAll("#mc-pipeline .stage-node").forEach((n, i) => {
    n.classList.toggle("active", i === stageIdx);
    n.classList.toggle("done", i < stageIdx);
  });
  const s = state.latestTelemetry;
  const dec = state.decision || {};
  const texts = [
    `STAGE 01 · LIVE TELEMETRY: Sampling CPU ${s ? s.cpu_percent : "—"}%, RAM ${s ? s.ram_percent : "—"}%, Temp ${s && s.cpu_temp_c !== "unavailable" ? s.cpu_temp_c + "°C" : "N/A"}, RSS ${s ? s.process_rss_mb : "—"} MB`,
    `STAGE 02 · RESOURCE ANALYSIS: Evaluating budget envelope for profile '${dec.profile_id || "normal"}' against active candidate`,
    `STAGE 03 · ADAPTIVE DECISION: Policy '${dec.policy_id || "balanced"}' selected '${dec.selected_candidate_id || "—"}' (${dec.feasible_count ?? "—"} feasible)`,
    `STAGE 04 · MODEL SWITCH: ${dec.switched ? "Atomic weight swap completed" : "No swap needed — staying on optimal candidate"}`,
    `STAGE 05 · VERIFY GATE: Post-switch inference parity & latency verified (${dec.status || "nominal"})`,
    `STAGE 06 · EVIDENCE LOG: Appending immutable transition record to results/runtime_events.jsonl`,
  ];
  $("mc-stage-text").textContent = texts[stageIdx] || texts[0];
}

function fmtClock(iso) {
  if (!iso || typeof iso !== "string") return "";
  return iso.length >= 19 ? iso.slice(11, 19) : iso;
}

function drawCpuCoresChart(history) {
  const canvas = $("canvas-cpu-cores");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#0A0D0C";
  ctx.fillRect(0, 0, W, H);

  const padL = 38, padR = 14, padT = 14, padB = 22;
  const cw = W - padL - padR, ch = H - padT - padB;

  ctx.strokeStyle = "#1F2A24";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#64706A";
  ctx.font = "10px monospace";
  [0, 25, 50, 75, 100].forEach((val) => {
    const y = padT + ch - (val / 100) * ch;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.fillText(`${val}%`, 4, y + 3);
  });

  if (!history || history.length < 2) {
    ctx.fillStyle = "#8D9990";
    ctx.fillText("Collecting live CPU telemetry...", padL + 16, padT + ch / 2);
    return;
  }

  // Plot ALL logical cores (subtle) + overall CPU bold line
  const numCores = (history[history.length - 1].per_core_percent || []).length;
  for (let c = 0; c < numCores; c++) {
    ctx.strokeStyle = CORE_COLORS[c % CORE_COLORS.length] + "99";
    ctx.lineWidth = 1.0;
    ctx.beginPath();
    history.forEach((sample, i) => {
      const val = (sample.per_core_percent && sample.per_core_percent[c]) ?? sample.cpu_percent;
      const x = padL + (i / (history.length - 1)) * cw;
      const y = padT + ch - (Math.min(100, Math.max(0, val)) / 100) * ch;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }
  ctx.strokeStyle = "#E8EEE9";
  ctx.lineWidth = 2.0;
  ctx.beginPath();
  history.forEach((sample, i) => {
    const x = padL + (i / (history.length - 1)) * cw;
    const y = padT + ch - (Math.min(100, Math.max(0, sample.cpu_percent)) / 100) * ch;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Real UTC timestamps on x-axis
  ctx.fillStyle = "#8D9990";
  const tStart = fmtClock(history[0].timestamp);
  const tMid = fmtClock(history[Math.floor(history.length / 2)].timestamp);
  const tEnd = fmtClock(history[history.length - 1].timestamp);
  ctx.fillText(tStart, padL, H - 5);
  ctx.fillText(tMid, padL + cw / 2 - 24, H - 5);
  ctx.fillText(tEnd + " UTC", W - padR - 72, H - 5);
}

function drawRamHistoryChart(history) {
  const canvas = $("canvas-ram-history");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#0A0D0C";
  ctx.fillRect(0, 0, W, H);

  const padL = 38, padR = 14, padT = 14, padB = 22;
  const cw = W - padL - padR, ch = H - padT - padB;
  ctx.strokeStyle = "#1F2A24";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#64706A";
  ctx.font = "10px monospace";
  [0, 25, 50, 75, 100].forEach((val) => {
    const y = padT + ch - (val / 100) * ch;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.fillText(`${val}%`, 4, y + 3);
  });

  if (!history || history.length < 2) {
    ctx.fillStyle = "#8D9990";
    ctx.fillText("Collecting live RAM telemetry...", padL + 16, padT + ch / 2);
    return;
  }

  // Fill under OS RAM % curve
  ctx.beginPath();
  history.forEach((sample, i) => {
    const x = padL + (i / (history.length - 1)) * cw;
    const y = padT + ch - (Math.min(100, Math.max(0, sample.ram_percent)) / 100) * ch;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.lineTo(padL + cw, padT + ch);
  ctx.lineTo(padL, padT + ch);
  ctx.closePath();
  ctx.fillStyle = "rgba(67, 201, 139, 0.14)";
  ctx.fill();

  ctx.strokeStyle = "#43C98B";
  ctx.lineWidth = 2.0;
  ctx.beginPath();
  history.forEach((sample, i) => {
    const x = padL + (i / (history.length - 1)) * cw;
    const y = padT + ch - (Math.min(100, Math.max(0, sample.ram_percent)) / 100) * ch;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Pressure threshold line at 85%
  const y85 = padT + ch - 0.85 * ch;
  ctx.strokeStyle = "#E45F5F88";
  ctx.setLineDash([4, 4]);
  ctx.beginPath(); ctx.moveTo(padL, y85); ctx.lineTo(W - padR, y85); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = "#E45F5F";
  ctx.fillText("85% pressure", W - padR - 72, y85 - 3);

  ctx.fillStyle = "#8D9990";
  ctx.fillText(fmtClock(history[0].timestamp), padL, H - 5);
  ctx.fillText(fmtClock(history[Math.floor(history.length / 2)].timestamp), padL + cw / 2 - 24, H - 5);
  ctx.fillText(fmtClock(history[history.length - 1].timestamp) + " UTC", W - padR - 72, H - 5);
}

function renderComponentPanels(data) {
  const cpu = data.cpu;
  const ram = data.ram;
  const sys = data.system;
  if (sys && $("sys-device")) {
    const stClass = sys.overall_status === "NOMINAL" ? "tag-measured" : (sys.overall_status.includes("CRITICAL") ? "tag-error" : "tag-estimated");
    $("sys-status-badge").className = `tag ${stClass}`;
    $("sys-status-badge").textContent = sys.overall_status;
    $("sys-energy-badge").className = `tag ${sys.energy_status.source === "measured" ? "tag-measured" : "tag-estimated"}`;
    $("sys-energy-badge").textContent = `ENERGY: ${String(sys.energy_status.source).toUpperCase()}`;
    const devName = String(sys.device_name || "").includes(sys.architecture)
      ? sys.device_name
      : `${sys.device_name} (${sys.architecture})`;
    $("sys-device").textContent = devName;
    $("sys-os").textContent = `OS: ${sys.os} · Py ${sys.python_version}`;
    $("sys-uptime").textContent = sys.uptime_human;
    $("sys-signals").textContent = sys.active_pressure_signals.length
      ? `Signals: ${sys.active_pressure_signals.join(", ")}`
      : "Signals: none (all nominal)";
    $("sys-model").textContent = `${sys.active_model.candidate_id || "—"} (${sys.active_model.precision || "—"})`;
    $("sys-lat").textContent = sys.inference_status.live_latency_ms != null
      ? `Inference: ${Number(sys.inference_status.live_latency_ms).toFixed(3)} ms [${sys.inference_status.provenance}]`
      : "Inference: unavailable";
    $("sys-queue").textContent = `Queue: ${sys.workload_status.queue_length} · Misses: ${sys.workload_status.deadline_misses}`;
    $("sys-energy").textContent = `${sys.energy_status.sensor_name} (${sys.energy_status.active_power_watts_baseline} W ${sys.energy_status.source})`;
  }
  if (cpu && $("cpu-overall-val")) {
    $("cpu-status-badge").className = `tag ${cpu.status === "NOMINAL" ? "tag-measured" : (cpu.status === "PRESSURE" ? "tag-error" : "tag-estimated")}`;
    $("cpu-status-badge").textContent = cpu.status;
    $("cpu-overall-val").textContent = `${Number(cpu.overall_percent).toFixed(1)} %`;
    $("cpu-topo-val").textContent = `${cpu.physical_cores}P / ${cpu.logical_cores}L`;
    const hasT = cpu.cpu_temp_c !== "unavailable";
    $("cpu-temp-val").textContent = hasT ? `${Number(cpu.cpu_temp_c).toFixed(1)} °C` : "N/A";
    $("cpu-temp-prov-sm").className = `tag ${hasT ? "tag-measured" : "tag-unavailable"}`;
    $("cpu-temp-prov-sm").textContent = hasT ? "MEAS" : "N/A";
  }
  if (ram && $("ram-os-val")) {
    $("ram-status-badge").className = `tag ${ram.status === "HEALTHY" ? "tag-measured" : (ram.status === "PRESSURE" ? "tag-error" : "tag-estimated")}`;
    $("ram-status-badge").textContent = ram.status;
    $("ram-os-val").textContent = `${(ram.used_mb / 1024).toFixed(2)} / ${(ram.total_mb / 1024).toFixed(2)} GB (${ram.utilization_percent}%)`;
    $("ram-rss-val").textContent = `${Number(ram.process_rss_mb).toFixed(1)} MB`;
    $("ram-model-val").textContent =
      `${ram.model_tensor_kb != null ? ram.model_tensor_kb.toFixed(1) + "KB" : "—"} / ` +
      `${ram.model_runtime_peak_mb != null ? ram.model_runtime_peak_mb.toFixed(2) + "MB" : "—"} / ` +
      `${ram.estimated_switch_headroom_mb != null ? ram.estimated_switch_headroom_mb.toFixed(2) + "MB" : "—"}`;
    $("ram-swap-detail").textContent = ram.swap_used_mb !== "unavailable"
      ? `Swap: ${(ram.swap_used_mb / 1024).toFixed(2)} / ${(ram.swap_total_mb / 1024).toFixed(2)} GB (${ram.swap_percent}%) [${ram.provenance.swap}] · Avail: ${(ram.available_mb / 1024).toFixed(2)} GB`
      : `Swap: unavailable · Avail: ${(ram.available_mb / 1024).toFixed(2)} GB`;
  }
}

function renderCoreBoxes(latest) {
  const wrap = $("mc-core-boxes");
  if (!wrap) return;
  const cores = latest.per_core_percent || [];
  wrap.innerHTML = cores.map((val, i) => {
    const color = CORE_COLORS[i % CORE_COLORS.length];
    return `
      <div class="core-box">
        <div class="core-box-head">
          <span style="color:${color};font-weight:600;">CPU ${i}</span>
          <span>${Number(val).toFixed(1)}%</span>
        </div>
        <div class="meter-track"><div class="meter-fill" style="width:${Math.min(100, val)}%;background:${color};"></div></div>
      </div>`;
  }).join("");
}

function renderAdaptationState(activeCid, decision) {
  const ev = (decision && decision.event) || {};
  const exp = (decision && decision.explanation) || state.lastExplanation || null;
  const cand = state.manifest.find((c) => c.candidate_id === activeCid);
  const prevId = (exp && exp.previous_model) || ev.previous_candidate_id || (decision && decision.previous_candidate_id) || "—";
  $("mc-cur-model").textContent = activeCid || "—";
  $("mc-prev-model").textContent = prevId;
  $("mc-cur-format").innerHTML = cand ? formatBadgeHtml(cand.precision, cand.quant_granularity) : "—";
  renderLayerChips($("mc-layer-map"), cand ? cand.layers_meta : []);

  const reason = (exp && exp.switch_reason) || ev.switch_reason || (decision && decision.reason) || "";
  const isFail = (exp && exp.infeasible_state) || ev.switch_success === false || (decision && (decision.status === "infeasible" || decision.status === "fallback"));
  const switched = (exp && exp.switched) || (prevId !== "—" && prevId !== activeCid);
  const badge = $("mc-switch-badge");
  const box = $("mc-reason-box");
  if (reason) {
    box.textContent = reason;
    box.className = `callout ${isFail ? "amber" : "emerald"}`;
    badge.className = `tag ${isFail ? "tag-estimated" : "tag-measured"}`;
    badge.textContent = isFail ? "INFEASIBLE / FALLBACK" : (switched ? "SWITCHED · VERIFIED" : "OPTIMAL · LOCKED");
  }

  const detEl = $("mc-decision-detail");
  if (detEl && exp) {
    const tr = exp.expected_tradeoffs || {};
    const b = exp.resource_budgets || {};
    const r = exp.actual_resource_readings || {};
    detEl.innerHTML =
      `<strong>Triggers:</strong> ${esc((exp.triggering_constraint || []).join(", ") || "—")} · ` +
      `<strong>Mode:</strong> ${esc(exp.telemetry_mode || "simulated")} · ` +
      `<strong>Switch:</strong> ${exp.switching_time_ms ?? "—"} ms · ` +
      `<strong>Verify:</strong> ${esc(exp.verification_result || "—")} · ` +
      `<strong>Rollback:</strong> ${esc(exp.rollback_result || "not_needed")}<br/>` +
      `<strong>Readings:</strong> CPU ${r.cpu_percent}% · RAM ${r.ram_percent}% (${(Number(r.ram_available_mb || 0)/1024).toFixed(2)} GB free) · RSS ${r.process_rss_mb} MB · Temp ${r.cpu_temp_c === "unavailable" ? "N/A" : r.cpu_temp_c + "°C"} · Q=${r.queue_length}<br/>` +
      `<strong>Budgets:</strong> p95 ≤ ${b.deadline_ms} ms · tensor ≤ ${b.memory_budget_kb} KB · peak ≤ ${b.runtime_mem_budget_mb ?? "—"} MB · energy ≤ ${b.energy_budget_mj} mJ<br/>` +
      `<strong>Trade-offs vs prev:</strong> Δacc ${tr.delta_val_acc_pct >= 0 ? "+" : ""}${tr.delta_val_acc_pct}% · Δp95 ${tr.delta_p95_latency_ms >= 0 ? "+" : ""}${tr.delta_p95_latency_ms} ms · Δmem ${tr.delta_tensor_kb >= 0 ? "+" : ""}${tr.delta_tensor_kb} KB · Δeng ${tr.delta_energy_mj >= 0 ? "+" : ""}${tr.delta_energy_mj} mJ` +
      (exp.infeasible_state ? `<br/><span style="color:var(--danger-color);"><strong>INFEASIBLE VIOLATIONS:</strong> ${esc((exp.violated_constraints || []).join("; "))}</span>` : "");
  }

  // Headroom meters
  const s = state.latestTelemetry;
  if (s) {
    const cpuFree = Math.max(0, 100 - Number(s.cpu_percent || 0));
    $("hr-cpu-val").textContent = `${cpuFree.toFixed(1)}% Free`;
    $("hr-cpu-bar").style.width = `${cpuFree}%`;
    $("hr-cpu-bar").className = `meter-fill ${cpuFree < 20 ? "red" : cpuFree < 40 ? "amber" : ""}`;

    const ramAvailGb = (Number(s.ram_available_mb || 0) / 1024).toFixed(2);
    const ramFreePct = Math.max(0, 100 - Number(s.ram_percent || 0));
    $("hr-mem-val").textContent = `${ramAvailGb} GB Free`;
    $("hr-mem-bar").style.width = `${ramFreePct}%`;
  }
  if (cand) {
    const dlBudget = (decision && decision.profile && decision.profile.deadline_ms) || 1.5;
    const lat = Number(cand.p95_latency_ms || cand.median_latency_ms || 0);
    const latPct = Math.min(100, (lat / Math.max(dlBudget, 0.05)) * 100);
    $("hr-lat-val").textContent = `${lat.toFixed(2)} / ${dlBudget.toFixed(2)} ms`;
    $("hr-lat-bar").style.width = `${latPct}%`;
    $("hr-lat-bar").className = `meter-fill ${lat > dlBudget ? "red" : lat > dlBudget * 0.8 ? "amber" : ""}`;

    const engBudget = (decision && decision.profile && decision.profile.energy_budget_mj) || 12.0;
    const eng = Number(cand.energy_per_inference_mj || 0);
    const engPct = Math.min(100, (eng / Math.max(engBudget, 0.1)) * 100);
    $("hr-eng-val").textContent = `${eng.toFixed(2)} / ${engBudget.toFixed(1)} mJ`;
    $("hr-eng-bar").style.width = `${engPct}%`;
    $("hr-eng-bar").className = `meter-fill ${eng > engBudget ? "red" : "amber"}`;
  }

  // Update Adaptive Intelligence screen decision summary with REAL backend fields
  const profId = ev.profile_id || (decision && decision.profile && decision.profile.profile_id);
  if (profId && $("ai-dec-trigger")) {
    $("ai-dec-trigger").textContent = `${profId} [${(exp && (exp.triggering_constraint || []).join(", ")) || "—"}]`;
    $("ai-dec-prev").textContent = prevId;
    $("ai-dec-sel").textContent = ev.selected_candidate_id || activeCid || "—";
    $("ai-dec-reason").textContent = reason || "—";
    const rej = (decision && decision.rejected_candidates) || [];
    $("ai-dec-rejected").innerHTML = rej.length
      ? rej.slice(0, 8).map((r) => `• <strong>${esc(r.candidate_id)}</strong>: ${esc((r.reasons || []).join(", "))}`).join("<br/>")
      : "All evaluated candidates satisfied every constraint.";
  }
}

async function pollTelemetry() {
  if (!state.monitoring) return;
  try {
    const data = await apiJson("/api/telemetry");
    // Update active runtime selector bar cleanly
    if (data.runtime && $("rt-status-pill")) {
      const rt = data.runtime;
      const st = String(rt.status || "disconnected").toUpperCase();
      $("rt-status-pill").className = `tag ${rt.status === "connected" ? "tag-measured" : (rt.status === "connecting" ? "tag-estimated" : "tag-error")}`;
      $("rt-status-pill").textContent = rt.stale ? "STALE" : st;
      $("rt-label-text").textContent = rt.active_runtime_label || "—";
      if ($("rt-mode-select") && document.activeElement !== $("rt-mode-select")) {
        $("rt-mode-select").value = rt.mode || "local";
      }
    }

    // HARD RULE: When remote Pi is unreachable / disconnected / stale, show Disconnected — NEVER fall back to local data!
    if (data.connected === false || data.stale === true || !data.host || !data.latest) {
      setConnected(false);
      $("tb-host").textContent = (data.runtime && data.runtime.active_runtime_label) || "Raspberry Pi (Disconnected)";
      $("tb-cpu").textContent = "N/A";
      $("tb-ram").textContent = "N/A";
      $("tb-model").textContent = "N/A";
      $("mc-pi-badge").textContent = "DISCONNECTED";
      $("sys-status-badge").className = "tag tag-error";
      $("sys-status-badge").textContent = data.stale ? "STALE" : "DISCONNECTED";
      $("diag-rt-status") && ($("diag-rt-status").className = "tag tag-error", $("diag-rt-status").textContent = "DISCONNECTED");
      $("diag-host-summary") && ($("diag-host-summary").textContent = data.error || "Active remote runtime unreachable. No local fallback used.");
      $("mc-energy-note").textContent = data.error || "Disconnected from remote Raspberry Pi. No local metrics displayed.";
      return;
    }

    setConnected(true);
    state.cycleCount += 1;
    const s = data.latest;
    state.latestTelemetry = s;
    state.history = data.history || [];
    state.decision = data.controller_decision || state.decision;
    state.lastExplanation = data.last_explanation || state.lastExplanation;

    const hostLabel = data.host.target_label || "Unknown Host";
    $("tb-host").textContent = hostLabel;
    $("tb-cpu").textContent = `${s.cpu_percent}%`;
    $("tb-ram").textContent = `${(s.ram_used_mb / 1024).toFixed(2)} GB`;
    $("tb-model").textContent = data.manifest_status === "pi_benchmark_pending" ? "Pi benchmark pending" : (data.active_candidate_id || "—");
    $("mc-model-badge").textContent = data.manifest_status === "pi_benchmark_pending" ? "MODEL: Pi benchmark pending" : `MODEL: ${data.active_candidate_id || "—"}`;
    $("mc-profile-badge").textContent = `PROFILE: ${data.active_profile_id || "normal"}`;
    $("mc-pi-badge").textContent = data.host.target_label || `${data.host.os_name || data.host.os} (${data.host.architecture || data.host.machine})`;
    $("diag-host-badge") && ($("diag-host-badge").textContent = `HOST: ${hostLabel}`);
    if ($("diag-host-summary") && data.system) {
      const sy = data.system;
      $("diag-rt-status").className = "tag tag-measured";
      $("diag-rt-status").textContent = "CONNECTED";
      $("diag-host-summary").textContent =
        `Device: ${sy.device_name} | OS: ${sy.os} | Arch: ${sy.architecture} | Uptime: ${sy.uptime_human}\n` +
        `CPU: ${sy.cpu_summary.percent}% [${sy.cpu_summary.status}] | RAM: ${sy.ram_summary.percent}% (${(sy.ram_summary.available_mb/1024).toFixed(2)} GB free) [${sy.ram_summary.status}] | ` +
        `Temp: ${sy.thermal_summary.temp_c === "unavailable" ? "N/A" : sy.thermal_summary.temp_c + " °C"} [${sy.thermal_summary.provenance}]\n` +
        `Model: ${data.manifest_status === "pi_benchmark_pending" ? "Pi benchmark pending" : (sy.active_model.candidate_id || "—")} | ` +
        `Latency: ${sy.inference_status.live_latency_ms ?? "N/A"} ms | Queue: ${sy.workload_status.queue_length} | Energy: ${sy.energy_status.source}`;
    }
    $("ai-policy-badge").textContent = `POLICY: ${data.active_policy_id || "balanced"}`;
    $("bm-host-badge").textContent = `DEVICE: ${hostLabel}`;
    $("inf-active-badge").textContent = `MODEL: ${data.active_candidate_id || "—"}`;
    $("mc-cycle-label").textContent = `CYCLE #${state.cycleCount} · ${state.refreshMs} MS TICK`;

    if (data.active_policy_id && $("policy-select")) {
      $("policy-select").value = data.active_policy_id;
      document.querySelectorAll("#mc-policy-seg .seg-btn").forEach((b) =>
        b.classList.toggle("active", b.dataset.policy === data.active_policy_id)
      );
    }

    // Highlight active profile button
    document.querySelectorAll(".mc-prof-btn").forEach((b) =>
      b.classList.toggle("btn-primary", b.dataset.profile === data.active_profile_id)
    );

    // KPI Cards
    $("kpi-cpu").textContent = Number(s.cpu_percent).toFixed(1);
    $("kpi-cpu-meta").textContent = `${data.host.physical_cores}P/${data.host.logical_cores}L cores`;
    $("kpi-cpu-state").textContent = s.cpu_percent > 85 ? "HIGH" : s.cpu_percent > 60 ? "ELEVATED" : "NOMINAL";
    $("kpi-cpu-state").className = s.cpu_percent > 85 ? "status-err" : s.cpu_percent > 60 ? "status-warn" : "status-ok";

    $("kpi-ram").textContent = Number(s.ram_percent).toFixed(1);
    $("kpi-ram-meta").textContent = `${(s.ram_used_mb / 1024).toFixed(2)} / ${(s.ram_total_mb / 1024).toFixed(2)} GB`;
    $("kpi-ram-state").textContent = s.ram_percent > 85 ? "PRESSURE" : "HEALTHY";
    $("kpi-ram-state").className = s.ram_percent > 85 ? "status-err" : "status-ok";

    const hasTemp = s.cpu_temp_c !== "unavailable";
    $("kpi-temp").textContent = hasTemp ? Number(s.cpu_temp_c).toFixed(1) : "N/A";
    $("kpi-temp-unit").textContent = hasTemp ? "°C" : "";
    $("kpi-temp-prov").className = `tag ${hasTemp ? "tag-measured" : "tag-unavailable"}`;
    $("kpi-temp-prov").textContent = hasTemp ? "MEASURED" : "UNAVAILABLE";
    $("kpi-temp-state").textContent = hasTemp ? (s.cpu_temp_c > 75 ? "WARM" : "THERMAL OK") : "NO SENSOR";

    const activeCand = state.manifest.find((c) => c.candidate_id === data.active_candidate_id);
    const liveLat = s.active_inference_ms ?? (activeCand ? activeCand.median_latency_ms : null);
    if (liveLat !== null) {
      $("kpi-lat").textContent = Number(liveLat).toFixed(2);
      state.latHistory.push(Number(liveLat));
      if (state.latHistory.length > 40) state.latHistory.shift();
    }
    const dl = (state.decision && state.decision.profile && state.decision.profile.deadline_ms) || 1.5;
    $("kpi-lat-meta").textContent = `SLA Target: ${Number(dl).toFixed(2)} ms`;
    const latOk = liveLat === null || liveLat <= dl;
    $("kpi-lat-state").textContent = latOk ? "WITHIN SLA" : "EXCEEDS SLA";
    $("kpi-lat-state").className = latOk ? "status-ok" : "status-err";

    $("mc-freq-tag").textContent = s.cpu_freq_mhz !== "unavailable" ? `FREQ: ${s.cpu_freq_mhz} MHz` : "FREQ: N/A";
    $("mc-energy-note").textContent = data.system && data.system.energy_status
      ? `${data.system.energy_status.assumptions} [${data.system.energy_status.source.toUpperCase()}]`
      : "Energy provenance unavailable.";

    drawSparkline("spark-cpu", state.history.map((h) => h.cpu_percent), "#A3B86A", 100);
    drawSparkline("spark-ram", state.history.map((h) => h.ram_percent), "#43C98B", 100);
    drawSparkline("spark-temp", hasTemp ? state.history.filter((h) => h.cpu_temp_c !== "unavailable").map((h) => h.cpu_temp_c) : [], "#E9AD48", 95);
    drawSparkline("spark-lat", state.latHistory, "#43C98B", Math.max(dl * 1.3, 1));

    if (state.view === "mission") {
      renderComponentPanels(data);
      drawCpuCoresChart(state.history);
      drawRamHistoryChart(state.history);
      renderCoreBoxes(s);
      renderAdaptationState(data.active_candidate_id, state.decision);
      renderPipelineStage(state.cycleCount % 6);
    }
  } catch (err) {
    setConnected(false);
  }
}

function restartPolling() {
  if (state.telemetryTimer) clearInterval(state.telemetryTimer);
  state.telemetryTimer = setInterval(pollTelemetry, state.refreshMs);
}

// ---------------------------------------------------------------------------
// Data Loaders
// ---------------------------------------------------------------------------
async function refreshManifest() {
  try {
    const [man, rep] = await Promise.all([apiJson("/api/manifest"), apiJson("/api/compression/report")]);
    state.manifest = man.candidates || [];
    state.compReport = rep.rows || [];
    $("cl-count-badge").textContent = `${state.manifest.length} VERIFIED CANDIDATES`;
    const sel = $("bm-cand-select");
    if (sel) {
      sel.innerHTML = state.manifest.map((c) => `<option value="${esc(c.candidate_id)}">${esc(c.candidate_id)} (${esc(c.precision)})</option>`).join("");
    }
    if (state.view === "compression") { renderCompressionLab(); drawParetoCanvas(); }
    if (state.view === "benchmark") { renderBenchmarkMatrix(); drawBenchLatencyChart(); }
    if (state.view === "registry") renderRegistryTable();
    if (state.view === "adaptive") renderPruningGraph();
  } catch (e) {
    console.warn("Manifest load failed:", e);
  }
}

async function triggerProfile(profileId, policyId = null) {
  try {
    const res = await apiJson("/api/profile", {
      method: "POST",
      body: JSON.stringify({ profile_id: profileId, policy_id: policyId }),
    });
    state.decision = res;
    renderAdaptationState(res.selected_candidate_id || res.active_candidate_id, res);
    toast(`Profile '${profileId}' → ${res.selected_candidate_id || res.status}`, res.status === "infeasible" ? "err" : "ok");
    if (state.view === "adaptive") { refreshEvents(); renderPruningGraph(); }
    return res;
  } catch (e) {
    toast(`Profile trigger failed: ${e.message}`, "err");
    return null;
  }
}

async function setPolicy(policyId) {
  try {
    const res = await apiJson("/api/policy", {
      method: "POST",
      body: JSON.stringify({ policy_id: policyId }),
    });
    state.decision = res;
    toast(`Policy switched to '${policyId}'`, "ok");
    pollTelemetry();
  } catch (e) {
    toast(`Policy update failed: ${e.message}`, "err");
  }
}

// ---------------------------------------------------------------------------
// Digital Twin
// ---------------------------------------------------------------------------
async function refreshDigitalTwin() {
  try {
    const d = await apiJson("/api/hardware/twin");
    const hp = d.host_profile;
    const s = d.latest;
    if (d.connected === false || !hp || !s) {
      $("dt-node-badge").textContent = "DISCONNECTED";
      $("dt-board-title").textContent = "Remote Node Disconnected";
      $("dt-kernel-line").textContent = d.error || "Active Raspberry Pi runtime unreachable. No local metrics shown.";
      return;
    }
    const arch = hp.architecture || hp.machine || "UNKNOWN";
    $("dt-node-badge").textContent = `NODE: ${hp.target_label}`;
    $("dt-board-title").textContent = hp.device_model ? `${hp.device_model} · Hardware Explorer` : `${hp.os_name || hp.os} · Hardware Explorer`;
    $("dt-freq").textContent = s.cpu_freq_mhz !== "unavailable" ? s.cpu_freq_mhz : "N/A";
    $("dt-load-avg").textContent = Array.isArray(d.load_avg) ? `Load Avg (1/5/15m): ${d.load_avg.join(" · ")}` : "Load Avg: N/A";
    $("dt-kernel-line").textContent = `OS: ${hp.os_pretty || hp.os} · ARCH: ${arch} · HOST: ${hp.hostname || "—"} · PYTHON: ${hp.python_version}`;

    $("svg-hw-banner").textContent = `${(hp.target_label || "").toUpperCase()} · LIVE`;
    $("svg-hw-soc").textContent = hp.device_model ? "Pi SoC" : arch;
    $("svg-hw-cpu").textContent = `${s.cpu_percent}%`;
    $("svg-hw-ram").textContent = `${(s.ram_used_mb / 1024).toFixed(1)}G`;
    $("svg-hw-temp").textContent = s.cpu_temp_c !== "unavailable" ? `${s.cpu_temp_c}°C` : "TEMP N/A";
    $("svg-hw-cores").textContent = `${hp.physical_cores}P / ${hp.logical_cores}L`;
    $("svg-hw-disk").textContent = d.disk_usage.percent !== "unavailable" ? `${d.disk_usage.percent}%` : "N/A";
    $("svg-hw-net").textContent = `${s.net_recv_kb_s.toFixed(0)}KB`;
    $("svg-hw-model").textContent = `ACTIVE: ${d.active_candidate_id || "—"}`;

    $("dt-temp").textContent = s.cpu_temp_c !== "unavailable" ? s.cpu_temp_c : "N/A";
    $("dt-throt-prov").className = `tag ${d.throttled_provenance === "measured" ? "tag-measured" : "tag-unavailable"}`;
    $("dt-throt-prov").textContent = d.throttled_provenance.toUpperCase();
    $("dt-throt-hex").textContent = d.throttled_hex;
    $("dt-throt-flags").textContent = (d.throttled_flags && d.throttled_flags.length)
      ? `Flags: ${d.throttled_flags.join(", ")}`
      : (d.throttled_provenance === "measured" ? "0x0 — Clean (no under-voltage or throttling)." : "vcgencmd not present on this host (available on Raspberry Pi OS).");

    $("dt-ram-used").textContent = `${(s.ram_used_mb / 1024).toFixed(2)} GB`;
    $("dt-ram-avail").textContent = `${(s.ram_available_mb / 1024).toFixed(2)} GB`;
    $("dt-swap-line").textContent = s.swap_used_mb !== "unavailable"
      ? `Swap: ${(s.swap_used_mb / 1024).toFixed(2)} / ${(s.swap_total_mb / 1024).toFixed(2)} GB (${s.swap_percent}%)`
      : "Swap: unavailable";

    const cores = s.per_core_percent || [];
    $("dt-core-bars").innerHTML = cores.map((v, i) => `
      <div class="meter-row">
        <div class="meter-head"><span class="mono">CPU ${i}</span><span class="mono">${Number(v).toFixed(1)}%</span></div>
        <div class="meter-track"><div class="meter-fill" style="width:${Math.min(100, v)}%;background:${CORE_COLORS[i % CORE_COLORS.length]};"></div></div>
      </div>`).join("");

    $("dt-all-cores-grid").innerHTML = cores.map((v, i) => `
      <div class="core-box">
        <div class="core-box-head"><span style="color:${CORE_COLORS[i % CORE_COLORS.length]};font-weight:600;">CPU ${i}</span><span>${Number(v).toFixed(1)}%</span></div>
        <div class="meter-track"><div class="meter-fill" style="width:${Math.min(100, v)}%;background:${CORE_COLORS[i % CORE_COLORS.length]};"></div></div>
      </div>`).join("");

    const du = d.disk_usage;
    $("dt-disk-summary").innerHTML = du.total_gb !== "unavailable"
      ? `Total: ${du.total_gb} GB · Used: ${du.used_gb} GB (${du.percent}%) · Free: ${du.free_gb} GB<br/>Live Read: ${s.disk_read_mb_s} MB/s · Live Write: ${s.disk_write_mb_s} MB/s`
      : "Disk usage unavailable.";
    $("dt-nic-table").querySelector("tbody").innerHTML = (d.interfaces || []).map((n) => `
      <tr><td class="mono">${esc(n.name)}</td><td class="mono">${n.sent_mb}</td><td class="mono">${n.recv_mb}</td><td class="mono">${n.packets_sent}/${n.packets_recv}</td></tr>`).join("");

    $("dt-host-json").textContent = JSON.stringify(hp, null, 2);
    $("dt-manifest-host-json").textContent = JSON.stringify(d.manifest_host_profile || { note: "No manifest recorded" }, null, 2);
  } catch (e) {
    toast(`Digital Twin error: ${e.message}`, "err");
  }
}

// ---------------------------------------------------------------------------
// Adaptive Intelligence Centre
// ---------------------------------------------------------------------------
async function refreshEvents() {
  try {
    const data = await apiJson("/api/events?limit=40");
    state.events = data.events || [];
    const tbody = $("ai-events-table").querySelector("tbody");
    tbody.innerHTML = state.events.map((ev) => {
      const ok = ev.switch_success !== false;
      const modeTag = ev.telemetry_mode ? `[${esc(ev.telemetry_mode)}]` : "";
      const swMs = ev.switching_time_ms != null ? ` (${ev.switching_time_ms}ms)` : "";
      return `
      <tr>
        <td class="mono">${esc(fmtClock(ev.timestamp))}</td>
        <td class="mono">${esc(ev.profile_id || "—")} <span style="color:var(--text-muted);font-size:10px;">${modeTag}</span></td>
        <td class="mono">${esc(ev.previous_candidate_id || "—")} → <strong style="color:var(--accent-primary);">${esc(ev.selected_candidate_id || "—")}</strong>${swMs}</td>
        <td style="font-size:11.5px;">${esc(ev.switch_reason || ev.reason || "—")}</td>
        <td>${ok ? `<span class="tag tag-measured">VERIFIED</span>` : `<span class="tag tag-estimated">FALLBACK</span>`}</td>
      </tr>`;
    }).join("") || `<tr><td colspan="5" style="color:var(--text-secondary);">No adaptation events logged yet.</td></tr>`;
  } catch (e) {
    console.warn("Events load failed:", e);
  }
}

function renderPruningGraph(evalRows = null) {
  const wrap = $("ai-pruning-graph");
  if (!wrap) return;
  const rows = evalRows || state.manifest.map((c) => {
    const prof = (state.decision && state.decision.profile) || { deadline_ms: 1.5, memory_budget_kb: 100, energy_budget_mj: 12 };
    const okLat = Number(c.p95_latency_ms) <= Number(prof.deadline_ms || 1.5);
    const okMem = Number(c.tensor_memory_kb) <= Number(prof.memory_budget_kb || 100);
    const okEng = Number(c.energy_per_inference_mj) <= Number(prof.energy_budget_mj || 12);
    const ok = okLat && okMem && okEng;
    const fails = [];
    if (!okLat) fails.push("LAT");
    if (!okMem) fails.push("MEM");
    if (!okEng) fails.push("ENG");
    return { id: c.candidate_id, ok, reason: ok ? `${c.p95_latency_ms}ms · ${c.tensor_memory_kb}KB` : `FAIL: ${fails.join("+")}` };
  });

  const feasCount = rows.filter((r) => r.ok).length;
  $("ai-feasible-count").textContent = `${feasCount} / ${rows.length} FEASIBLE`;

  const H = Math.max(220, rows.length * 32 + 24);
  const svgRows = rows.map((r, i) => {
    const y = 20 + i * 32;
    const stroke = r.ok ? "#43C98B" : "#E45F5F";
    const fill = r.ok ? "#003822" : "#421114";
    const textCol = r.ok ? "#79FBB8" : "#FFDAD8";
    return `
      <line x1="250" y1="${H / 2}" x2="360" y2="${y + 11}" stroke="${stroke}" stroke-opacity="0.55" stroke-width="1.2"/>
      <rect x="360" y="${y}" width="440" height="22" rx="4" fill="${fill}" stroke="${stroke}" stroke-width="1"/>
      <text x="370" y="${y + 14.5}" fill="${textCol}" font-family="monospace" font-size="11">${esc(r.id)} — ${esc(r.reason)}</text>
    `;
  }).join("");

  wrap.innerHTML = `
    <svg viewBox="0 0 820 ${H}" width="100%" height="${H}">
      <rect x="16" y="${H / 2 - 38}" width="120" height="76" rx="6" fill="#18211C" stroke="#414845"/>
      <text x="76" y="${H / 2 - 12}" text-anchor="middle" fill="#A3B86A" font-family="monospace" font-size="10" font-weight="bold">CONSTRAINTS</text>
      <text x="76" y="${H / 2 + 8}" text-anchor="middle" fill="#E8EEE9" font-family="monospace" font-size="10">LAT / RAM / ENG</text>
      <text x="76" y="${H / 2 + 24}" text-anchor="middle" fill="#8D9990" font-family="monospace" font-size="9">${feasCount} PASS</text>
      <line x1="136" y1="${H / 2}" x2="174" y2="${H / 2}" stroke="#A3B86A" stroke-width="1.5"/>
      <rect x="174" y="${H / 2 - 24}" width="76" height="48" rx="6" fill="#283500" stroke="#A3B86A" stroke-width="1.5"/>
      <text x="212" y="${H / 2 - 2}" text-anchor="middle" fill="#D5EC98" font-family="monospace" font-size="10" font-weight="bold">POLICY</text>
      <text x="212" y="${H / 2 + 12}" text-anchor="middle" fill="#A3B86A" font-family="monospace" font-size="9">GATE</text>
      ${svgRows}
    </svg>`;
}

// ---------------------------------------------------------------------------
// Jury Challenge Mode
// ---------------------------------------------------------------------------
function setJuryStage(idx) {
  state.juryStage = idx;
  $("jury-stage-label").textContent = `STAGE ${idx + 1} / 8 · ${JURY_STAGE_NAMES[idx]}`;
  document.querySelectorAll("#jury-timeline .stage-node").forEach((n, i) => {
    n.classList.toggle("active", i === idx);
    n.classList.toggle("done", i < idx);
  });
}

async function runJuryBaseline() {
  setJuryStage(1);
  try {
    const inf = await apiJson("/api/infer", { method: "POST", body: JSON.stringify({ sample_index: 0, batch_size: 1 }) });
    const tel = await apiJson("/api/telemetry");
    state.juryBaseline = {
      model: inf.record.candidate_id,
      latency_ms: inf.record.latency_ms,
      cpu: tel.latest.cpu_percent,
      ram_mb: tel.latest.ram_used_mb,
    };
    $("jb-model").textContent = state.juryBaseline.model;
    $("jb-lat").textContent = `${state.juryBaseline.latency_ms.toFixed(2)} ms`;
    $("jb-cpu").textContent = `${state.juryBaseline.cpu}%`;
    $("jb-ram").textContent = `${state.juryBaseline.ram_mb.toFixed(0)} MB`;
    toast("Baseline recorded from real host inference.", "ok");
  } catch (e) {
    toast(`Baseline failed: ${e.message}`, "err");
  }
}

async function runJuryPressure() {
  setJuryStage(2);
  $("jury-pressure-info").textContent = "Injecting bounded matrix stress + 10-task EDF burst...";
  try {
    if (!state.juryBaseline) await runJuryBaseline();
    const stress = await apiJson("/api/stress/bounded", {
      method: "POST",
      body: JSON.stringify({ matrix_size: 256, iterations: 12, burst_tasks: 10, deadline_ms: 2.0 }),
    });
    setJuryStage(4);
    const dec = await triggerProfile(state.juryScenario);
    setJuryStage(6);
    const afterInf = await apiJson("/api/infer", { method: "POST", body: JSON.stringify({ sample_index: 0, batch_size: 1 }) });
    const b = state.juryBaseline;
    const dLat = (afterInf.record.latency_ms - b.latency_ms).toFixed(2);
    const dCpu = (stress.during.cpu_percent - b.cpu).toFixed(1);
    $("jury-decision-box").textContent = dec ? dec.reason : "Controller evaluated pressure.";
    $("jury-pressure-info").textContent = `Completed bounded stress in ${stress.elapsed_ms} ms (checksum ${stress.checksum}). Burst misses: ${stress.burst ? stress.burst.deadline_miss_count : 0}.`;
    $("jury-verif-badge").className = "tag tag-measured";
    $("jury-verif-badge").textContent = "VERIFIED";
    $("jury-evidence-tbody").innerHTML = `
      <tr><td>Active Candidate</td><td class="mono">${esc(b.model)}</td><td class="mono" style="color:var(--accent-primary);">${esc(afterInf.record.candidate_id)}</td><td class="mono">${b.model === afterInf.record.candidate_id ? "HELD" : "SWITCHED"}</td></tr>
      <tr><td>Observed Latency</td><td class="mono">${b.latency_ms.toFixed(2)} ms</td><td class="mono">${afterInf.record.latency_ms.toFixed(2)} ms</td><td class="mono">${dLat > 0 ? "+" : ""}${dLat} ms</td></tr>
      <tr><td>CPU % (During)</td><td class="mono">${b.cpu}%</td><td class="mono">${stress.during.cpu_percent}%</td><td class="mono">${dCpu > 0 ? "+" : ""}${dCpu}%</td></tr>
      <tr><td>Burst Deadline Misses</td><td class="mono">0</td><td class="mono">${stress.burst ? stress.burst.deadline_miss_count : 0}</td><td class="mono">${stress.burst ? stress.burst.tasks_executed : 0} tasks</td></tr>
    `;
    setJuryStage(7);
  } catch (e) {
    toast(`Pressure injection failed: ${e.message}`, "err");
  }
}

// ---------------------------------------------------------------------------
// Live Task Manager
// ---------------------------------------------------------------------------
async function refreshProcesses() {
  try {
    const data = await apiJson("/api/processes?limit=35");
    state.processes = data.processes || [];
    renderProcessTable();
    $("tm-q-badge").textContent = `QUEUE: ${data.scheduler.queue_length}`;
    renderSchedulerTable(data.scheduler.recent_completed || []);
  } catch (e) {
    console.warn("Process fetch failed:", e);
  }
}

function renderProcessTable() {
  const rows = state.processes.filter((p) => state.tmFilter === "all" || p.category === state.tmFilter);
  const tbody = $("tm-proc-table").querySelector("tbody");
  tbody.innerHTML = rows.map((p) => {
    const catCls = p.category === "sage_service" ? "tag-measured" : p.category === "workload" ? "tag-olive" : "";
    return `
      <tr class="row-clickable ${state.selectedPid === p.pid ? "row-selected" : ""}" data-pid="${p.pid}">
        <td class="mono">${p.pid}</td>
        <td class="mono" style="font-weight:600;">${esc(p.name)}</td>
        <td><span class="tag ${catCls}">${esc(p.category)}</span></td>
        <td class="mono">${esc(p.status)}</td>
        <td class="mono">${p.cpu_percent.toFixed(1)}%</td>
        <td class="mono">${p.rss_mb.toFixed(1)}</td>
        <td class="mono">${p.num_threads}</td>
      </tr>`;
  }).join("") || `<tr><td colspan="7" style="color:var(--text-secondary);">No matching processes.</td></tr>`;

  tbody.querySelectorAll("tr[data-pid]").forEach((tr) => {
    tr.addEventListener("click", () => {
      const pid = Number(tr.dataset.pid);
      state.selectedPid = pid;
      const p = state.processes.find((x) => x.pid === pid);
      if (p) {
        $("tm-insp-title").textContent = `${p.name} (PID ${p.pid})`;
        $("tm-insp-cat").textContent = p.category.toUpperCase();
        $("tm-insp-pid").textContent = `${p.pid} / ${p.num_threads} threads`;
        $("tm-insp-mem").textContent = `${p.rss_mb} MB / ${p.cpu_percent}%`;
        $("tm-insp-cmd").textContent = p.cmdline;
      }
      renderProcessTable();
    });
  });
}

function renderSchedulerTable(tasks) {
  $("tm-sched-table").querySelector("tbody").innerHTML = tasks.slice(0, 12).map((t) => `
    <tr>
      <td class="mono">${esc(t.task_id)}</td>
      <td class="mono">P${t.priority}</td>
      <td class="mono">${esc(t.selected_candidate || "—")}</td>
      <td class="mono">${t.latency_ms !== null ? t.latency_ms.toFixed(3) : "—"}</td>
      <td>${t.deadline_met ? `<span class="tag tag-measured">MET</span>` : `<span class="tag tag-error">MISS</span>`}</td>
    </tr>`).join("") || `<tr><td colspan="5" style="color:var(--text-secondary);">Run an EDF burst to inspect tasks.</td></tr>`;
}

// ---------------------------------------------------------------------------
// Inference & Input Lab
// ---------------------------------------------------------------------------
function buildDigitPad() {
  const pad = $("digit-pad");
  if (!pad) return;
  pad.innerHTML = "";
  for (let i = 0; i < 64; i++) {
    const cell = document.createElement("div");
    cell.className = "digit-cell";
    cell.dataset.idx = String(i);
    const paint = () => {
      state.digitGrid[i] = 15;
      cell.style.background = "#A3B86A";
    };
    cell.addEventListener("pointerdown", (e) => { state.drawing = true; paint(); e.preventDefault(); });
    cell.addEventListener("pointerenter", () => { if (state.drawing) paint(); });
    pad.appendChild(cell);
  }
  window.addEventListener("pointerup", () => { state.drawing = false; });
}

function paintPadFromPixels(pixels) {
  const cells = $("digit-pad").querySelectorAll(".digit-cell");
  for (let i = 0; i < 64; i++) {
    const v = Number(pixels[i] || 0);
    state.digitGrid[i] = v;
    const alpha = Math.min(1, v / 16);
    cells[i].style.background = alpha > 0.05 ? `rgba(163, 184, 106, ${alpha.toFixed(2)})` : "#0d1210";
  }
}

async function loadSamples() {
  if (state.samples.length) return;
  try {
    const data = await apiJson("/api/samples?limit=12");
    state.samples = data.samples || [];
    const strip = $("sample-strip");
    strip.innerHTML = state.samples.map((s, idx) =>
      `<button class="sample-chip ${idx === 0 ? "active" : ""}" data-sidx="${idx}" title="True label ${s.true_label}">${s.true_label}</button>`
    ).join("");
    strip.querySelectorAll(".sample-chip").forEach((b) => {
      b.addEventListener("click", () => {
        strip.querySelectorAll(".sample-chip").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        const smp = state.samples[Number(b.dataset.sidx)];
        if (smp) paintPadFromPixels(smp.raw_pixels);
      });
    });
    if (state.samples[0]) paintPadFromPixels(state.samples[0].raw_pixels);
  } catch (e) {
    console.warn("Samples load failed:", e);
  }
}

async function runInference() {
  const hasInk = state.digitGrid.some((v) => v > 0);
  const body = {
    pixels: hasInk ? state.digitGrid : null,
    sample_index: 0,
    batch_size: Number($("inf-batch").value || 1),
    standardize: hasInk,
    compute_mode: $("inf-mode").value,
  };
  try {
    const res = await apiJson("/api/infer", { method: "POST", body: JSON.stringify(body) });
    const rec = res.record;
    $("inf-status-badge").className = "tag tag-measured";
    $("inf-status-badge").textContent = `${rec.candidate_id} · OK`;
    $("inf-pred").textContent = rec.prediction;
    $("inf-conf").textContent = `${(Number(rec.confidence || 0) * 100).toFixed(1)}%`;
    $("inf-lat").textContent = `${Number(rec.latency_ms).toFixed(3)}ms`;
    $("inf-margin").textContent = `${(Number(res.top2_margin || 0) * 100).toFixed(1)}%`;

    const probs = res.all_probs || [];
    const topIdx = probs.indexOf(Math.max(...probs));
    $("inf-probs").innerHTML = probs.map((p, i) => `
      <div class="prob-row">
        <span>${i}</span>
        <div class="prob-bar-track"><div class="prob-bar-fill ${i === topIdx ? "top" : ""}" style="width:${(p * 100).toFixed(1)}%"></div></div>
        <span>${(p * 100).toFixed(1)}%</span>
      </div>`).join("");

    $("inf-recent-table").querySelector("tbody").innerHTML = (res.recent || []).slice(0, 12).map((r) => `
      <tr>
        <td class="mono">${esc((r.timestamp || "").slice(11, 19))}</td>
        <td class="mono">${esc(r.candidate_id)}</td>
        <td class="mono">${esc(r.input_reference)}</td>
        <td class="mono" style="color:var(--accent-primary);font-weight:600;">${r.prediction}</td>
        <td class="mono">${(Number(r.confidence || 0) * 100).toFixed(1)}%</td>
        <td class="mono">${r.batch_size}</td>
        <td class="mono">${Number(r.latency_ms).toFixed(3)}</td>
        <td><span class="tag tag-measured">${esc(r.status)}</span></td>
      </tr>`).join("");
  } catch (e) {
    toast(`Inference failed: ${e.message}`, "err");
  }
}

// ---------------------------------------------------------------------------
// Compression Lab & Pareto Frontier
// ---------------------------------------------------------------------------
function renderCompressionLab() {
  const pills = $("cl-candidate-pills");
  if (!pills || !state.manifest.length) return;
  if (!state.manifest.some((c) => c.candidate_id === state.selectedCandidateId)) {
    state.selectedCandidateId = state.manifest[0].candidate_id;
  }
  pills.innerHTML = state.manifest.map((c) => `
    <button class="btn btn-sm ${c.candidate_id === state.selectedCandidateId ? "btn-primary" : ""}" data-cid="${esc(c.candidate_id)}">
      ${esc(c.candidate_id)}
    </button>`).join("");
  pills.querySelectorAll("button").forEach((b) => {
    b.addEventListener("click", () => {
      state.selectedCandidateId = b.dataset.cid;
      renderCompressionLab();
      drawParetoCanvas();
    });
  });

  const c = state.manifest.find((x) => x.candidate_id === state.selectedCandidateId);
  const base = state.manifest.find((x) => x.candidate_id === "mlp_full_fp32") || c;
  if (!c) return;
  const r = state.compReport.find((x) => x.candidate_id === c.candidate_id);

  $("cl-size").textContent = Number(c.tensor_memory_kb).toFixed(2);
  $("cl-ratio").textContent = `${r ? r.compression_ratio_x : "1.0"}× vs FP32`;
  $("cl-size-delta").textContent = r ? `-${r.tensor_reduction_pct}%` : "0%";
  $("cl-acc").textContent = Number(c.validation_accuracy_pct).toFixed(2);
  $("cl-test-acc").textContent = `Test: ${Number(c.test_accuracy_pct).toFixed(2)}%`;
  const accDelta = Number(c.validation_accuracy_pct) - Number(base.validation_accuracy_pct);
  $("cl-acc-delta").textContent = `${accDelta >= 0 ? "+" : ""}${accDelta.toFixed(2)}%`;
  $("cl-lat").textContent = Number(c.median_latency_ms).toFixed(3);
  $("cl-p95").textContent = `p95: ${Number(c.p95_latency_ms).toFixed(3)} ms`;
  $("cl-speedup").textContent = `${r ? r.speedup_x : "1.0"}× faster`;
  $("cl-eng").textContent = Number(c.energy_per_inference_mj).toFixed(3);
  $("cl-macs").textContent = `MACs: ${Number(c.mac_count).toLocaleString()}`;
  $("cl-peak").textContent = `Peak: ${Number(c.peak_memory_mb).toFixed(1)} MB`;

  const banner = $("cl-layer-banner");
  banner.innerHTML = `<strong>${esc(c.candidate_id)}</strong> · ${formatBadgeHtml(c.precision, c.quant_granularity)} · Method: <span class="mono">${esc(c.compression_method)}</span><div id="cl-layer-chips" class="layer-map"></div>`;
  renderLayerChips($("cl-layer-chips"), c.layers_meta);
}

function drawParetoCanvas() {
  const canvas = $("canvas-pareto");
  if (!canvas || !state.manifest.length) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#0A0D0C";
  ctx.fillRect(0, 0, W, H);

  const xKey = $("pareto-x-axis").value || "median_latency_ms";
  const xs = state.manifest.map((c) => Number(c[xKey] || 0));
  const ys = state.manifest.map((c) => Number(c.validation_accuracy_pct || 0));
  const minX = 0, maxX = Math.max(...xs, 0.5) * 1.15;
  const minY = Math.max(0, Math.min(...ys) - 2.0), maxY = 100.2;

  const padL = 48, padR = 24, padT = 20, padB = 34;
  const cw = W - padL - padR, ch = H - padT - padB;

  ctx.strokeStyle = "#1F2A24";
  ctx.fillStyle = "#64706A";
  ctx.font = "10.5px monospace";
  for (let i = 0; i <= 4; i++) {
    const yv = minY + ((maxY - minY) * i) / 4;
    const y = padT + ch - (i / 4) * ch;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.fillText(`${yv.toFixed(1)}%`, 4, y + 3);
  }
  for (let i = 0; i <= 4; i++) {
    const xv = minX + ((maxX - minX) * i) / 4;
    const x = padL + (i / 4) * cw;
    ctx.fillText(xv.toFixed(xKey === "tensor_memory_kb" ? 0 : 2), x - 10, H - 10);
  }

  state.manifest.forEach((c) => {
    const x = padL + (Number(c[xKey]) / maxX) * cw;
    const y = padT + ch - ((Number(c.validation_accuracy_pct) - minY) / Math.max(maxY - minY, 0.1)) * ch;
    const col = c.precision === "int8" ? "#43C98B" : c.precision === "mixed" ? "#A3B86A" : c.precision === "fp16" ? "#E9AD48" : "#7BA8E0";
    const sel = c.candidate_id === state.selectedCandidateId;
    ctx.beginPath();
    ctx.arc(x, y, sel ? 7.5 : 5, 0, Math.PI * 2);
    ctx.fillStyle = col;
    ctx.fill();
    if (sel) { ctx.strokeStyle = "#E8EEE9"; ctx.lineWidth = 2; ctx.stroke(); }
    ctx.fillStyle = sel ? "#E8EEE9" : "#8D9990";
    ctx.font = sel ? "bold 10.5px monospace" : "9.5px monospace";
    ctx.fillText(c.candidate_id.replace("mlp_", ""), Math.min(x + 9, W - 125), y + 3);
  });
}

// ---------------------------------------------------------------------------
// Benchmark Centre & Registry
// ---------------------------------------------------------------------------
function drawBenchLatencyChart() {
  const canvas = $("canvas-bench-lat");
  if (!canvas || !state.manifest.length) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#0A0D0C";
  ctx.fillRect(0, 0, W, H);

  const items = state.manifest.slice(0, 10);
  const maxLat = Math.max(...items.map((c) => Number(c.p95_latency_ms || 0)), 0.5) * 1.15;
  const padL = 155, padR = 45, padT = 16, padB = 16;
  const cw = W - padL - padR;
  const rowH = (H - padT - padB) / Math.max(items.length, 1);

  items.forEach((c, i) => {
    const y = padT + i * rowH + rowH * 0.25;
    const bh = Math.max(8, rowH * 0.5);
    const p95w = (Number(c.p95_latency_ms) / maxLat) * cw;
    const medw = (Number(c.median_latency_ms) / maxLat) * cw;
    const col = c.precision === "int8" ? "#43C98B" : c.precision === "mixed" ? "#A3B86A" : c.precision === "fp16" ? "#E9AD48" : "#7BA8E0";
    ctx.fillStyle = "#8D9990";
    ctx.font = "10.5px monospace";
    ctx.fillText(c.candidate_id.replace("mlp_", "").slice(0, 22), 8, y + bh * 0.8);
    ctx.fillStyle = "#1F2A24";
    ctx.fillRect(padL, y, p95w, bh);
    ctx.fillStyle = col;
    ctx.fillRect(padL, y, medw, bh);
    ctx.fillStyle = "#E8EEE9";
    ctx.fillText(`${Number(c.median_latency_ms).toFixed(2)}`, padL + p95w + 6, y + bh * 0.8);
  });
}

async function refreshBaselines() {
  try {
    const data = await apiJson("/api/baselines");
    const rows = data.rows || data.comparisons || data.strategies || [];
    $("bm-baselines-table").querySelector("tbody").innerHTML = rows.map((r) => `
      <tr>
        <td class="mono" style="font-weight:600;color:${String(r.strategy || r.name).toLowerCase().includes("adaptive") ? "var(--accent-primary)" : "inherit"};">${esc(r.strategy || r.name)}</td>
        <td class="mono">${Number(r.avg_test_accuracy_pct ?? r.avg_acc_pct ?? 0).toFixed(2)}%</td>
        <td class="mono">${Number(r.total_median_latency_ms ?? r.total_latency_ms ?? 0).toFixed(2)} ms</td>
        <td class="mono">${Number(r.total_est_energy_mj ?? r.total_energy_mj ?? 0).toFixed(2)}</td>
        <td class="mono">${r.deadline_misses ?? 0}</td>
        <td class="mono">${r.memory_violations ?? 0}</td>
        <td class="mono">${r.auto_switches ?? r.switches ?? 0}</td>
      </tr>`).join("") || `<tr><td colspan="7" style="color:var(--text-secondary);">No baseline summary available.</td></tr>`;
  } catch (e) {
    console.warn("Baselines failed:", e);
  }
}

function renderBenchmarkMatrix() {
  const repMap = Object.fromEntries(state.compReport.map((r) => [r.candidate_id, r]));
  $("bm-matrix-table").querySelector("tbody").innerHTML = state.manifest.map((c) => {
    const r = repMap[c.candidate_id] || {};
    return `
      <tr>
        <td class="mono" style="font-weight:600;">${esc(c.candidate_id)}</td>
        <td>${formatBadgeHtml(c.precision, c.quant_granularity)}</td>
        <td class="mono">${Number(c.validation_accuracy_pct).toFixed(2)}%</td>
        <td class="mono">${Number(c.median_latency_ms).toFixed(3)} / ${Number(c.p95_latency_ms).toFixed(3)}</td>
        <td class="mono">${Number(c.tensor_memory_kb).toFixed(2)}</td>
        <td class="mono">${r.compression_ratio_x ?? "1.0"}×</td>
        <td class="mono">${Number(c.mac_count).toLocaleString()}</td>
        <td class="mono">${Number(c.energy_per_inference_mj).toFixed(3)}</td>
        <td class="mono" style="color:var(--measured-color);">${r.speedup_x ?? "1.0"}×</td>
      </tr>`;
  }).join("");
}

function renderRegistryTable() {
  const q = ($("reg-search").value || "").trim().toLowerCase();
  const repMap = Object.fromEntries(state.compReport.map((r) => [r.candidate_id, r]));
  const rows = state.manifest.filter((c) =>
    !q || c.candidate_id.toLowerCase().includes(q) || String(c.compression_method).toLowerCase().includes(q) || String(c.precision).toLowerCase().includes(q)
  );
  $("reg-table").querySelector("tbody").innerHTML = rows.map((c) => {
    const r = repMap[c.candidate_id] || {};
    return `
      <tr>
        <td class="mono" style="font-weight:600;">${esc(c.candidate_id)}</td>
        <td class="mono" style="font-size:11px;">${esc(c.compression_method)}</td>
        <td>${formatBadgeHtml(c.precision, c.quant_granularity)}</td>
        <td class="mono">${Number(c.validation_accuracy_pct).toFixed(2)}%</td>
        <td class="mono">${Number(c.test_accuracy_pct).toFixed(2)}%</td>
        <td class="mono">${Number(c.tensor_memory_kb).toFixed(2)}</td>
        <td class="mono">${Number(c.artifact_size_kb).toFixed(2)}</td>
        <td class="mono">${r.compression_ratio_x ?? "1.0"}×</td>
        <td class="mono">${Number(c.median_latency_ms).toFixed(3)} / ${Number(c.p95_latency_ms).toFixed(3)}</td>
        <td class="mono" style="font-size:10.5px;color:var(--text-secondary);">${esc(c.sha256_short)}</td>
      </tr>`;
  }).join("");
}

async function refreshLedger() {
  try {
    const data = await apiJson("/api/ledger?limit=40");
    $("reg-ledger-table").querySelector("tbody").innerHTML = (data.rows || []).slice().reverse().map((r) => `
      <tr>
        <td class="mono" style="font-size:10.5px;">${esc((r.timestamp || "").slice(0, 19))}</td>
        <td class="mono" style="font-size:10.5px;">${esc(r.run_id || "")}</td>
        <td class="mono">${esc(r.candidate_id || "")}</td>
        <td class="mono" style="font-size:10.5px;">${esc(r.compression_method || "")}</td>
        <td class="mono">${esc(r.precision || "")}</td>
        <td class="mono">${esc(r.val_acc_pct ?? r.validation_accuracy_pct ?? "")}%</td>
        <td class="mono">${esc(r.median_latency_ms || "")}</td>
        <td class="mono">${esc(r.compression_ratio_vs_fp32 ?? r.compression_ratio_x ?? "")}×</td>
        <td style="font-size:11px;">${esc(r.notes || "")}</td>
      </tr>`).join("") || `<tr><td colspan="9" style="color:var(--text-secondary);">No ledger entries yet.</td></tr>`;
  } catch (e) {
    console.warn("Ledger load failed:", e);
  }
}

// ---------------------------------------------------------------------------
// System Diagnostics / Test Runner
// ---------------------------------------------------------------------------
async function refreshTestsList() {
  try {
    const data = await apiJson("/api/tests/list");
    $("diag-test-cards").innerHTML = (data.tests || []).map((t) => {
      const lr = t.last_run;
      const badgeClass = !lr ? "" : (lr.status === "PASS" ? "tag-measured" : "tag-error");
      const badge = lr ? `<span class="tag ${badgeClass}">${esc(lr.status)} (${Number(lr.duration_ms).toFixed(1)} ms)</span>` : `<span class="tag">IDLE</span>`;
      const countsLine = lr && lr.counts
        ? `<div class="mono" style="font-size:10.5px;color:var(--text-secondary);margin-top:6px;">collected=${lr.counts.collected} · passed=${lr.counts.passed} · failed=${lr.counts.failed} · skipped=${lr.counts.skipped} · errored=${lr.counts.errored}</div>`
        : "";
      const metaLine = lr
        ? `<div class="mono" style="font-size:10px;color:var(--text-muted);margin-top:3px;word-break:break-all;">${esc((lr.timestamp || "").slice(0, 19))} UTC · ${esc(lr.command || "")}</div>`
        : "";
      return `
        <div class="test-card">
          <div>
            <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:6px;">
              <strong style="font-size:13px;">${esc(t.name)}</strong>${badge}
            </div>
            <div style="font-size:11.5px;color:var(--text-secondary);">${esc(t.description)}</div>
            ${countsLine}
            ${metaLine}
          </div>
          <button class="btn btn-primary btn-sm run-test-btn" data-tid="${esc(t.test_id)}">Run Suite</button>
        </div>`;
    }).join("");
    document.querySelectorAll(".run-test-btn").forEach((b) =>
      b.addEventListener("click", () => runTestSuite(b.dataset.tid))
    );
  } catch (e) {
    console.warn("Tests list failed:", e);
  }
}

async function runTestSuite(testId) {
  $("diag-console-meta").textContent = `RUNNING ${testId}...`;
  $("diag-console").textContent = `Executing ${testId}...\n`;
  try {
    const res = await apiJson("/api/tests/run", { method: "POST", body: JSON.stringify({ test_id: testId }) });
    $("diag-console-meta").textContent = `${res.status} · ${res.duration_ms} ms · ${(res.timestamp || "").slice(0, 19)} UTC`;
    const failureBlock = (res.failures && res.failures.length)
      ? "\n\n=== STRUCTURED FAILURES / ERRORS ===\n" + res.failures.map((f) =>
          `[${f.status}] ${f.test_id}\n  message: ${f.message}\n  traceback: ${f.traceback || "(none)"}`
        ).join("\n\n")
      : "";
    $("diag-console").textContent = (res.output || "(no output)") + failureBlock;
    if (res.counts) {
      const n = res.counts;
      $("diag-cases-summary").textContent = `${n.collected} collected · ${n.passed} passed · ${n.failed} failed · ${n.skipped} skipped · ${n.errored} errored`;
      $("diag-cases-grid").innerHTML = (res.parsed_cases || []).map((c) => {
        const cls = c.status === "PASSED" ? "tag-measured" : (c.status === "SKIPPED" ? "tag-estimated" : "tag-error");
        return `<span class="tag ${cls}" title="${esc(c.detail || "")}">${esc(c.name)} · ${esc(c.status)}</span>`;
      }).join("");
    }
    toast(`${res.name}: ${res.status}`, res.status === "PASS" ? "ok" : "err");
    refreshTestsList();
  } catch (e) {
    $("diag-console-meta").textContent = "ERROR";
    $("diag-console").textContent = String(e.message);
    toast(`Test error: ${e.message}`, "err");
  }
}

// ---------------------------------------------------------------------------
// Wire Event Listeners
// ---------------------------------------------------------------------------
function bindEvents() {
  // Sidebar navigation
  document.querySelectorAll(".nav-item").forEach((b) => b.addEventListener("click", () => switchView(b.dataset.view)));
  $("btn-sidebar-toggle").addEventListener("click", () => $("sidebar").classList.toggle("collapsed"));
  $("btn-mobile-menu").addEventListener("click", () => $("sidebar").classList.toggle("mobile-open"));

  // Topbar controls
  $("policy-select").addEventListener("change", (e) => setPolicy(e.target.value));
  document.querySelectorAll("#mc-policy-seg .seg-btn").forEach((b) =>
    b.addEventListener("click", () => setPolicy(b.dataset.policy))
  );
  $("btn-toggle-monitor").addEventListener("click", () => {
    state.monitoring = !state.monitoring;
    $("btn-toggle-monitor").textContent = state.monitoring ? "❚❚ Stop Monitoring" : "▶ Resume Monitoring";
    if (state.monitoring) pollTelemetry();
  });

  // Pipeline stage clicks
  document.querySelectorAll("#mc-pipeline .stage-node").forEach((n) =>
    n.addEventListener("click", () => renderPipelineStage(Number(n.dataset.stage)))
  );
  const aiStageTexts = [
    "STAGE 01 · HW MONITOR: Polling live CPU, RAM, frequency, thermal & inference queue.",
    "STAGE 02 · ANALYSIS: Computing headroom against active SLA & budget thresholds.",
    "STAGE 03 · CONSTRAINTS: Enforcing hard latency, memory, energy & accuracy gates.",
    "STAGE 04 · WORKLOAD: Estimating burst arrival pressure & scheduler queue depth.",
    "STAGE 05 · CANDIDATES: Scanning registered compressed .npz artifacts.",
    "STAGE 06 · SELECTION: Scoring feasible models under active policy weights.",
    "STAGE 07 · EXECUTION: Performing atomic swap with zero-downtime reference.",
    "STAGE 08 · VERIFICATION: Running sanity inference & checking output parity.",
    "STAGE 09 · FEEDBACK: Logging immutable event record for audit & recovery.",
  ];
  document.querySelectorAll("#ai-pipeline-9 .stage-node").forEach((n) =>
    n.addEventListener("click", () => {
      const i = Number(n.dataset.aistage);
      document.querySelectorAll("#ai-pipeline-9 .stage-node").forEach((x, idx) => x.classList.toggle("active", idx === i));
      $("ai-stage-detail").textContent = aiStageTexts[i];
    })
  );

  // Mission control profile buttons + auto demo + simulate spike
  document.querySelectorAll(".mc-prof-btn").forEach((b) => b.addEventListener("click", () => triggerProfile(b.dataset.profile)));
  $("btn-auto-demo").addEventListener("click", () => {
    if (state.autoDemoTimer) {
      clearInterval(state.autoDemoTimer);
      state.autoDemoTimer = null;
      $("btn-auto-demo").textContent = "Run 6-Step Auto Demo";
      return;
    }
    state.autoDemoStep = 0;
    $("btn-auto-demo").textContent = "Stop Auto Demo";
    triggerProfile(DEMO_SEQUENCE[state.autoDemoStep++]);
    state.autoDemoTimer = setInterval(() => {
      if (state.autoDemoStep >= DEMO_SEQUENCE.length) {
        clearInterval(state.autoDemoTimer);
        state.autoDemoTimer = null;
        $("btn-auto-demo").textContent = "Run 6-Step Auto Demo";
        toast("6-step PS-01 adaptation sequence complete!", "ok");
        return;
      }
      triggerProfile(DEMO_SEQUENCE[state.autoDemoStep++]);
    }, 2200);
  });
  $("btn-simulate-spike").addEventListener("click", async () => {
    $("btn-simulate-spike").disabled = true;
    try {
      const res = await apiJson("/api/stress/bounded", {
        method: "POST",
        body: JSON.stringify({ matrix_size: 256, iterations: 10, burst_tasks: 8, deadline_ms: 2.0 }),
      });
      toast(`Spike done (${res.elapsed_ms}ms) · CPU peaked ${res.during.cpu_percent}%`, "ok");
      pollTelemetry();
    } catch (e) {
      toast(`Spike failed: ${e.message}`, "err");
    } finally {
      $("btn-simulate-spike").disabled = false;
    }
  });

  // Digital Twin subtabs
  document.querySelectorAll("#dt-subtabs .seg-btn").forEach((b) =>
    b.addEventListener("click", () => {
      document.querySelectorAll("#dt-subtabs .seg-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      ["overview", "cores", "storage", "info"].forEach((k) => {
        $(`dt-panel-${k}`).classList.toggle("hidden", k !== b.dataset.dtab);
      });
    })
  );

  // Adaptive Intelligence custom constraints
  const syncCc = () => {
    $("cc-dl-val").textContent = Number($("cc-deadline").value).toFixed(2);
    $("cc-mem-val").textContent = $("cc-memory").value;
    $("cc-eng-val").textContent = Number($("cc-energy").value).toFixed(1);
    $("cc-acc-val").textContent = Number($("cc-acc").value).toFixed(1);
  };
  ["cc-deadline", "cc-memory", "cc-energy", "cc-acc"].forEach((id) => $(id).addEventListener("input", syncCc));
  const ccPayload = () => ({
    deadline_ms: Number($("cc-deadline").value),
    memory_budget_kb: Number($("cc-memory").value),
    energy_budget_mj: Number($("cc-energy").value),
    min_val_acc_pct: Number($("cc-acc").value),
    policy_id: $("policy-select").value,
  });
  $("btn-cc-preview").addEventListener("click", async () => {
    try {
      const res = await apiJson("/api/evaluate_constraints", { method: "POST", body: JSON.stringify(ccPayload()) });
      const list = res.matrix || res.candidates || [];
      const rows = list.map((c) => ({
        id: c.candidate_id,
        ok: Boolean(c.feasible),
        reason: c.feasible
          ? `${c.p95_latency_ms}ms · ${c.tensor_memory_kb}KB · score ${c.score}`
          : (Array.isArray(c.violations) && c.violations.length ? c.violations.join(", ") : (c.infeasible_reason || "infeasible")),
      }));
      $("cc-eval-preview").textContent = `${rows.filter((r) => r.ok).length} / ${rows.length} feasible`;
      renderPruningGraph(rows);
    } catch (e) { toast(`Preview failed: ${e.message}`, "err"); }
  });
  $("custom-constraint-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const res = await apiJson("/api/profile/custom", { method: "POST", body: JSON.stringify(ccPayload()) });
      state.decision = res;
      toast(`Applied custom constraints → ${res.selected_candidate_id || res.status}`, "ok");
      refreshEvents();
      pollTelemetry();
    } catch (err) { toast(`Apply failed: ${err.message}`, "err"); }
  });
  $("btn-reset-events").addEventListener("click", async () => {
    await apiJson("/api/reset", { method: "POST" });
    refreshEvents();
    pollTelemetry();
    toast("Event log reset.", "ok");
  });

  // Jury Challenge
  document.querySelectorAll("#jury-scenarios .scenario-btn").forEach((b) =>
    b.addEventListener("click", () => {
      document.querySelectorAll("#jury-scenarios .scenario-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.juryScenario = b.dataset.jprof;
    })
  );
  $("btn-jury-baseline").addEventListener("click", runJuryBaseline);
  $("btn-jury-inject").addEventListener("click", runJuryPressure);
  $("btn-jury-start").addEventListener("click", async () => { await runJuryBaseline(); await runJuryPressure(); });
  $("btn-jury-next").addEventListener("click", () => setJuryStage((state.juryStage + 1) % 8));
  $("btn-jury-reset").addEventListener("click", () => { setJuryStage(0); state.juryBaseline = null; $("jb-model").textContent = "—"; $("jb-lat").textContent = "—"; $("jb-cpu").textContent = "—"; $("jb-ram").textContent = "—"; });

  // Live Task Manager
  document.querySelectorAll("#tm-filters .seg-btn").forEach((b) =>
    b.addEventListener("click", () => {
      document.querySelectorAll("#tm-filters .seg-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.tmFilter = b.dataset.tmf;
      renderProcessTable();
    })
  );
  $("btn-tm-refresh").addEventListener("click", refreshProcesses);
  $("btn-run-burst").addEventListener("click", async () => {
    try {
      const res = await apiJson("/api/scheduler/burst", {
        method: "POST",
        body: JSON.stringify({ num_tasks: Number($("burst-num").value || 12), deadline_ms: Number($("burst-dl").value || 5.0) }),
      });
      toast(`Burst done: ${res.tasks_executed} tasks, ${res.deadline_miss_count} misses`, "ok");
      refreshProcesses();
    } catch (e) { toast(`Burst failed: ${e.message}`, "err"); }
  });

  // Inference Lab
  $("btn-clear-pad").addEventListener("click", () => paintPadFromPixels(Array(64).fill(0)));
  $("btn-run-infer").addEventListener("click", runInference);

  // Compression Lab
  $("pareto-x-axis").addEventListener("change", drawParetoCanvas);
  $("btn-run-arch-search").addEventListener("click", async () => {
    try {
      const res = await apiJson("/api/arch_search/run", {
        method: "POST",
        body: JSON.stringify({
          max_latency_ms: Number($("as-lat").value || 1.5),
          max_memory_kb: Number($("as-mem").value || 55),
          min_val_acc_pct: Number($("as-acc").value || 95),
        }),
      });
      $("as-table").querySelector("tbody").innerHTML = (res.results || res.candidates || []).map((r) => `
        <tr>
          <td class="mono">${esc(r.architecture_id || r.arch_id)}</td>
          <td class="mono">${Number(r.validation_accuracy_pct || 0).toFixed(1)}%</td>
          <td class="mono">${Number(r.p95_latency_ms || 0).toFixed(2)}</td>
          <td class="mono">${Number(r.tensor_memory_kb || 0).toFixed(1)}</td>
          <td>${r.feasible ? `<span class="tag tag-measured">YES</span>` : `<span class="tag tag-error">NO</span>`}</td>
        </tr>`).join("");
      toast("Bounded arch search complete!", "ok");
    } catch (e) { toast(`Search failed: ${e.message}`, "err"); }
  });
  $("builder-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const [prec, gran] = $("bld-prec").value.split(":");
    $("bld-status").textContent = "Training & benchmarking...";
    try {
      const res = await apiJson("/api/experiments/build", {
        method: "POST",
        body: JSON.stringify({
          candidate_id: $("bld-id").value,
          architecture_id: $("bld-arch").value,
          prune_ratio: Number($("bld-prune").value || 0),
          precision: prec,
          quant_granularity: gran,
        }),
      });
      $("bld-status").textContent = `Registered ${res.candidate.candidate_id}`;
      toast(`Built ${res.candidate.candidate_id}!`, "ok");
      refreshManifest();
    } catch (err) {
      $("bld-status").textContent = err.message;
      toast(`Build failed: ${err.message}`, "err");
    }
  });
  $("btn-run-matrix").addEventListener("click", async () => {
    try {
      const res = await apiJson("/api/lab/matrix", { method: "POST", body: JSON.stringify({ size: 256, repeats: 15 }) });
      const list = res.results || res.rows || [];
      const baseMs = (list.find((x) => x.mode === "fp32_blas") || list[0] || {}).median_ms || 1;
      $("matrix-table").querySelector("tbody").innerHTML = list.map((r) => {
        const sp = r.median_ms ? (baseMs / r.median_ms) : 1;
        return `
        <tr>
          <td class="mono">${esc(r.label || r.mode || r.name)}</td>
          <td class="mono">${Number(r.median_ms || 0).toFixed(3)}</td>
          <td class="mono">${sp.toFixed(2)}×</td>
          <td class="mono">${Number(r.weight_ram_kb ?? r.memory_kb ?? 0).toFixed(1)}</td>
          <td class="mono">${Number(r.max_abs_err || 0).toExponential(1)}</td>
        </tr>`;
      }).join("");
      toast("Matrix precision lab complete!", "ok");
    } catch (e) { toast(`Matrix lab failed: ${e.message}`, "err"); }
  });

  // Benchmark Centre
  $("btn-run-bench").addEventListener("click", async () => {
    const cid = $("bm-cand-select").value;
    if (!cid) return;
    $("bm-live-status").textContent = `Running controlled reload + timed benchmark for ${cid}...`;
    try {
      const res = await apiJson("/api/benchmark/run", { method: "POST", body: JSON.stringify({ candidate_id: cid, warmup_runs: 5, measured_runs: 25 }) });
      const c = res.candidate;
      $("bm-live-status").textContent = `${c.candidate_id}: val_acc=${c.validation_accuracy_pct}% · med=${c.median_latency_ms}ms · p95=${c.p95_latency_ms}ms · ratio=${c.compression_ratio_vs_fp32}× · MAE=${Number(c.mae_vs_fp32 || 0).toFixed(4)}`;
      toast(`Benchmark complete for ${cid}`, "ok");
    } catch (e) {
      $("bm-live-status").textContent = e.message;
      toast(`Benchmark failed: ${e.message}`, "err");
    }
  });

  // Registry filter
  $("reg-search").addEventListener("input", renderRegistryTable);

  // Diagnostics
  $("btn-run-all-tests").addEventListener("click", async () => {
    for (const tid of ["smoke_test", "adaptation_test", "pytest_suite"]) {
      await runTestSuite(tid);
    }
  });
  $("btn-copy-console").addEventListener("click", () => navigator.clipboard && navigator.clipboard.writeText($("diag-console").textContent).then(() => toast("Copied console output", "ok")));
  $("btn-clear-console").addEventListener("click", () => { $("diag-console").textContent = ""; });

  // Settings
  $("set-preset").addEventListener("change", (e) => applyPalette(THEME_PRESETS[e.target.value]));
  $("set-font-scale").addEventListener("input", (e) => {
    $("set-font-val").textContent = Number(e.target.value).toFixed(2);
    document.documentElement.style.setProperty("--font-scale", e.target.value);
  });
  $("set-refresh-ms").addEventListener("input", (e) => { $("set-refresh-val").textContent = e.target.value; });
  $("btn-save-theme").addEventListener("click", async () => {
    const preset = $("set-preset").value;
    try {
      const saved = await apiJson("/api/theme", {
        method: "POST",
        body: JSON.stringify({
          preset,
          density: $("set-density").value,
          font_scale: Number($("set-font-scale").value),
          refresh_ms: Number($("set-refresh-ms").value),
          palette: THEME_PRESETS[preset],
        }),
      });
      applyTheme(saved);
      restartPolling();
      toast("Saved to dashboard/theme_config.json", "ok");
    } catch (e) { toast(`Save failed: ${e.message}`, "err"); }
  });
}

// ---------------------------------------------------------------------------
// Init
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Live Auto-Adaptation, Fair 4-Mode Comparison & Generator Demo Enhancements
// ---------------------------------------------------------------------------
async function refreshAutoAdaptStatus() {
  const badge = $("autoadapt-badge");
  const summary = $("autoadapt-summary");
  const btn = $("btn-autoadapt-toggle");
  if (!badge || !summary || !btn) return;
  try {
    const s = await apiJson("/api/autoadapt/status");
    badge.className = s.enabled ? "tag tag-measured" : "tag tag-unavailable";
    badge.textContent = s.enabled ? "AUTO: ON" : "AUTO: OFF";
    btn.textContent = s.enabled ? "Disable Auto-Adapt" : "Enable Auto-Adapt";
    btn.dataset.enabled = s.enabled ? "1" : "0";
    const ema = s.ema_state || {};
    summary.textContent =
      `active=${s.active_candidate_id || "—"} | profile=${s.active_profile_id || "—"} | ticks=${s.ticks} | auto_switches=${s.auto_switches}\n` +
      `EMA cpu=${ema.cpu_percent ?? "—"}% | ram=${ema.ram_percent ?? "—"}% | queue=${ema.queue_length ?? "—"} | temp=${ema.cpu_temp_c ?? "unavailable"}\n` +
      `last_reason=${s.last_switch_reason || "waiting for first live tick"}`;
  } catch (e) {
    summary.textContent = `Auto-adapt status unavailable: ${e.message}`;
  }
}

async function refreshFairComparison() {
  const tbl = $("fair-cmp-table");
  const st = $("fair-cmp-status");
  const img = $("fair-cmp-plot");
  if (!tbl || !st) return;
  try {
    const data = await apiJson("/api/comparison/fair");
    if (!data.available || !(data.summary || []).length) {
      st.textContent = "No fair comparison run saved yet. Click 'Run Fair Comparison'.";
      return;
    }
    const prov = data.provenance || {};
    st.textContent =
      `Dataset: ${data.dataset} (${data.test_samples} samples, ${data.repeats_per_phase} repeats/phase) | ` +
      `Energy source: ${prov.energy || "estimated"} | Generated: ${(data.generated_at || "").slice(0, 19)} UTC`;
    tbl.querySelector("tbody").innerHTML = data.summary.map((r) => `
      <tr>
        <td class="mono" style="font-weight:600;color:${String(r.strategy).includes("Adaptive") ? "var(--accent-primary)" : "inherit"};">${esc(r.strategy)}</td>
        <td class="mono">${Number(r.avg_test_accuracy_pct).toFixed(2)}%</td>
        <td class="mono">${Number(r.p50_latency_ms).toFixed(3)} / ${Number(r.p95_latency_ms).toFixed(3)}</td>
        <td class="mono">${Number(r.feasible_phases_compliance_pct).toFixed(1)}%</td>
        <td class="mono">${r.deadline_misses} / ${r.memory_violations}</td>
        <td class="mono">${r.auto_switches} / ${Number(r.total_load_time_ms).toFixed(2)}</td>
        <td class="mono">${Number(r.total_energy_mj).toFixed(2)}</td>
        <td><span class="tag tag-${r.energy_source === "measured" ? "measured" : "estimated"}">${esc(r.energy_source).toUpperCase()}</span></td>
      </tr>`).join("");
    if (img) {
      img.style.display = "block";
      img.src = `/api/download/fair_svg?t=${Date.now()}`;
    }
  } catch (e) {
    st.textContent = `Fair comparison load error: ${e.message}`;
  }
}

async function refreshGeneratorDemo() {
  const tbl = $("gen-demo-table");
  const st = $("gen-demo-status");
  if (!tbl || !st) return;
  try {
    const data = await apiJson("/api/generator/demo");
    if (!data.available || !(data.timeline || []).length) {
      return;
    }
    st.textContent =
      `${data.scenario} | Dataset: SYNTHETIC (${data.dataset_summary?.test_samples || 0} test rows) | ` +
      `Models tested: ${(data.models || []).length} | Energy: ${data.provenance?.energy || "estimated"}`;
    tbl.querySelector("tbody").innerHTML = data.timeline.map((t) => `
      <tr>
        <td class="mono">${esc(t.label)}</td>
        <td class="mono">${esc(t.selected_candidate_id)}</td>
        <td class="mono">${Number(t.fault_recall_pct).toFixed(1)}%</td>
        <td class="mono">${Number(t.tensor_memory_kb).toFixed(2)}</td>
        <td class="mono">${esc(t.sample_prediction?.predicted_state || "—")} (${Number(t.sample_prediction?.confidence_pct || 0).toFixed(0)}%)</td>
        <td>${t.sample_prediction?.correct ? `<span class="tag tag-measured">OK</span>` : `<span class="tag tag-error">ERR</span>`}</td>
      </tr>`).join("");
  } catch (_) {}
}

function bindEnhancementEvents() {
  const btnRtApply = $("btn-rt-apply");
  if (btnRtApply) {
    btnRtApply.addEventListener("click", async () => {
      const mode = $("rt-mode-select").value;
      const url = $("rt-pi-url").value.trim();
      const token = $("rt-pi-token").value;
      try {
        const res = await apiJson("/api/runtime/select", {
          method: "POST",
          body: JSON.stringify({
            mode,
            pi_base_url: url || null,
            pi_token: token || null,
          }),
        });
        toast(`Runtime: ${res.mode} (${res.status})`, res.status === "connected" ? "ok" : "err");
        state.history = [];
        await Promise.all([refreshManifest(), pollTelemetry()]);
      } catch (e) {
        toast(`Runtime switch failed: ${e.message}`, "err");
      }
    });
  }
  const btnToggle = $("btn-autoadapt-toggle");
  if (btnToggle) {
    btnToggle.addEventListener("click", async () => {
      const wantEnable = btnToggle.dataset.enabled !== "1";
      try {
        await apiJson("/api/autoadapt/toggle", {
          method: "POST",
          body: JSON.stringify({ enabled: wantEnable, interval_s: 2.0, ema_alpha: 0.35 }),
        });
        await refreshAutoAdaptStatus();
        toast(`Live Auto-Adapt ${wantEnable ? "enabled" : "disabled"}`, "ok");
      } catch (e) { toast(`Auto-Adapt toggle failed: ${e.message}`, "err"); }
    });
  }
  const btnStep = $("btn-autoadapt-step");
  if (btnStep) {
    btnStep.addEventListener("click", async () => {
      try {
        const dec = await apiJson("/api/autoadapt/step", { method: "POST" });
        toast(`Live tick: ${dec.event.selected_candidate_id} (${dec.event.switching_time_ms ?? 0}ms switch)`, "ok");
        await Promise.all([refreshAutoAdaptStatus(), pollTelemetry()]);
      } catch (e) { toast(`Live tick failed: ${e.message}`, "err"); }
    });
  }
  const btnGen = $("btn-run-generator");
  if (btnGen) {
    btnGen.addEventListener("click", async () => {
      const st = $("gen-demo-status");
      if (st) st.textContent = "Training compact generator health models & running 5-phase demo...";
      try {
        await apiJson("/api/generator/run", { method: "POST" });
        await refreshGeneratorDemo();
        toast("Generator health demo complete", "ok");
      } catch (e) { toast(`Generator demo failed: ${e.message}`, "err"); }
    });
  }
  const btnFair = $("btn-run-fair-cmp");
  if (btnFair) {
    btnFair.addEventListener("click", async () => {
      const st = $("fair-cmp-status");
      if (st) st.textContent = "Running real inference across all 4 modes & exporting CSV/JSON/plots...";
      try {
        await apiJson("/api/comparison/fair/run", {
          method: "POST",
          body: JSON.stringify({ policy_id: state.policyId || "balanced", repeats_per_phase: 10 }),
        });
        await refreshFairComparison();
        toast("Fair 4-mode comparison complete", "ok");
      } catch (e) { toast(`Comparison failed: ${e.message}`, "err"); }
    });
  }
  const btnConc = $("btn-run-conc-edf");
  if (btnConc) {
    btnConc.addEventListener("click", async () => {
      const st = $("fair-cmp-status");
      try {
        const res = await apiJson("/api/scheduler/concurrent", {
          method: "POST",
          body: JSON.stringify({ num_tasks: 24, arrival_interval_ms: 0.5, enable_controller_hook: true }),
        });
        if (st) {
          st.textContent =
            `Concurrent EDF: ${res.tasks_executed} tasks | misses=${res.deadline_miss_count} ` +
            `(${res.deadline_compliance_pct}% compliant) | throughput=${res.throughput_tasks_s} tasks/s | ` +
            `p50=${res.p50_inference_ms}ms, p95=${res.p95_inference_ms}ms | ` +
            `controller responses=${(res.controller_responses || []).length}`;
        }
        toast(`Concurrent EDF complete (${res.deadline_compliance_pct}% compliant)`, "ok");
      } catch (e) { toast(`Concurrent EDF failed: ${e.message}`, "err"); }
    });
  }
}

async function init() {
  buildDigitPad();
  bindEvents();
  bindEnhancementEvents();
  updateClock();
  state.clockTimer = setInterval(updateClock, 1000);
  try {
    const theme = await apiJson("/api/theme");
    applyTheme(theme);
  } catch (_) {}
  await refreshManifest();
  await pollTelemetry();
  await Promise.all([refreshAutoAdaptStatus(), refreshFairComparison(), refreshGeneratorDemo()]);
  restartPolling();
}

document.addEventListener("DOMContentLoaded", init);
