/* ══════════════════════════════════════════════════════════════
   Training Story — cinematic per-model "how it trained" walkthrough.
   Loaded after script.js on the same page, so it freely uses the
   globals already defined there: state, escapeHtml, formatLabel,
   formatMetricValue, icon(). This file only ADDS to that scope —
   it never redefines those helpers.
   ══════════════════════════════════════════════════════════════ */

/* ─── 1. Classify a model name into an animation family ─── */
const TS_FAMILIES = [
  { key: "tree_bagging", test: /random.?forest|extra.?trees|bagging/i },
  { key: "boosting",     test: /gradient.?boost|xgboost|xgb|lightgbm|lgbm|catboost|adaboost|hist.?gradient/i },
  { key: "tree_single",  test: /decision.?tree/i },
  { key: "svm",          test: /(^|[^a-z])svc([^a-z]|$)|(^|[^a-z])svr([^a-z]|$)|support.?vector/i },
  { key: "knn",          test: /knn|nearest.?neighbor/i },
  { key: "neural",       test: /mlp|neural|perceptron/i },
  { key: "naive_bayes",  test: /naive.?bayes|gaussian.?nb/i },
  { key: "linear",       test: /logistic|linear|ridge|lasso|elastic.?net/i },
];

function tsClassifyFamily(name = "") {
  for (const f of TS_FAMILIES) if (f.test.test(name)) return f.key;
  return "generic";
}

/* ─── 2. Small helpers local to this file (prefixed ts) ─── */
function tsEsc(v) {
  return (typeof escapeHtml === "function") ? escapeHtml(v) : String(v ?? "");
}
function tsLabel(v) {
  return (typeof formatLabel === "function") ? formatLabel(v) : String(v ?? "");
}
function tsMetric(v) {
  return (typeof formatMetricValue === "function") ? formatMetricValue(v) : String(v ?? "");
}

/* ─── 3. Stage 1 visual: data grid reveal ─── */
function tsBuildDataGridVisual(rows, cols, targetLabel) {
  const gridCols = 8, gridRows = 4;
  const cellW = 34, cellH = 22, gap = 5;
  const targetColIdx = gridCols - 2;
  let cells = "";
  let i = 0;
  for (let r = 0; r < gridRows; r++) {
    for (let c = 0; c < gridCols; c++) {
      const x = c * (cellW + gap);
      const y = r * (cellH + gap);
      const isTarget = c === targetColIdx;
      const delay = (r * gridCols + c) * 0.02;
      cells += `<rect class="ts-cell${isTarget ? " ts-cell-target" : ""}" x="${x}" y="${y}" width="${cellW}" height="${cellH}" rx="4"
        style="animation-delay:${delay.toFixed(2)}s" fill="${isTarget ? "" : "rgba(120,150,200,0.16)"}"/>`;
      i++;
    }
  }
  const w = gridCols * (cellW + gap) - gap;
  const h = gridRows * (cellH + gap) - gap;
  return `
    <svg class="ts-anim" viewBox="0 0 ${w} ${h + 20}" xmlns="http://www.w3.org/2000/svg">
      ${cells}
      <text x="${targetColIdx * (cellW + gap) + cellW / 2}" y="${h + 15}" text-anchor="middle" font-size="9" font-weight="700" fill="var(--accent)">target</text>
    </svg>
  `;
}

/* ─── 4. Stage 4 visuals: one per algorithm family ─── */

function tsTreeGlyph(cx, delayIdx) {
  return `
    <g class="ts-tree-group" style="--tdelay:${(delayIdx * 0.25).toFixed(2)}s">
      <line class="ts-branch" x1="${cx}" y1="118" x2="${cx}" y2="82"/>
      <line class="ts-branch" x1="${cx}" y1="82" x2="${cx - 18}" y2="52"/>
      <line class="ts-branch" x1="${cx}" y1="82" x2="${cx + 18}" y2="52"/>
      <line class="ts-branch" x1="${cx - 18}" y1="52" x2="${cx - 30}" y2="28"/>
      <line class="ts-branch" x1="${cx + 18}" y1="52" x2="${cx + 30}" y2="28"/>
      <circle class="ts-leaf" cx="${cx - 30}" cy="24" r="5"/>
      <circle class="ts-leaf" cx="${cx + 30}" cy="24" r="5"/>
      <circle class="ts-leaf" cx="${cx - 18}" cy="48" r="0" />
    </g>
  `;
}

function tsBuildBaggingAnim() {
  return `
    <svg class="ts-anim" viewBox="0 0 320 160" xmlns="http://www.w3.org/2000/svg">
      ${tsTreeGlyph(60, 0)}
      ${tsTreeGlyph(160, 1)}
      ${tsTreeGlyph(260, 2)}
      <line class="ts-vote-arrow" x1="60" y1="120" x2="150" y2="140"/>
      <line class="ts-vote-arrow" x1="260" y1="120" x2="170" y2="140"/>
      <line class="ts-vote-arrow" x1="160" y1="120" x2="160" y2="138"/>
      <rect class="ts-vote-box" x="122" y="138" width="76" height="20" rx="6"/>
      <text class="ts-vote-label" x="160" y="152" text-anchor="middle">MAJORITY VOTE</text>
    </svg>
  `;
}

function tsBuildSingleTreeAnim() {
  return `
    <svg class="ts-anim" viewBox="0 0 260 150" xmlns="http://www.w3.org/2000/svg">
      <g style="--tdelay:0s" class="ts-tree-group">
        <line class="ts-branch" x1="130" y1="130" x2="130" y2="95" style="stroke-width:3"/>
        <line class="ts-branch" x1="130" y1="95" x2="85" y2="62" style="stroke-width:3"/>
        <line class="ts-branch" x1="130" y1="95" x2="175" y2="62"/>
        <line class="ts-branch" x1="85" y1="62" x2="55" y2="30" style="stroke-width:3"/>
        <line class="ts-branch" x1="85" y1="62" x2="105" y2="30"/>
        <line class="ts-branch" x1="175" y1="62" x2="195" y2="30"/>
        <circle class="ts-leaf" cx="55" cy="24" r="6" style="fill:var(--accent)"/>
        <circle class="ts-leaf" cx="105" cy="24" r="5"/>
        <circle class="ts-leaf" cx="195" cy="24" r="5"/>
      </g>
      <text class="ts-vote-label" x="55" y="12" text-anchor="middle" style="animation-delay:1.2s;fill:var(--accent)">decision path</text>
    </svg>
  `;
}

function tsBuildBoostingAnim() {
  const heights = [62, 44, 26, 12]; // shrinking error, in px
  const rounds = heights.map((h, i) => {
    const isLast = i === heights.length - 1;
    const delay = (i * 0.35).toFixed(2);
    return `
      <div class="ts-round" style="animation-delay:${delay}s">
        <div class="ts-round-label">Round ${i + 1}</div>
        <div class="ts-round-bar-track">
          <div class="ts-round-bar${isLast ? " ts-bar-good" : ""}" style="--bar-h:${h}px;animation-delay:${delay}s"></div>
        </div>
        <div class="ts-round-label">${isLast ? "error ↓ low" : "correcting error"}</div>
      </div>
    `;
  }).join(`<div class="ts-round-arrow" style="animation-delay:0.2s">→</div>`);
  return `<div class="ts-round-row">${rounds}</div>`;
}

function tsBuildLinearAnim() {
  const dots = [
    [30, 100], [55, 70], [70, 110], [95, 60], [120, 90],
    [140, 50], [165, 85], [185, 45], [205, 75], [225, 40],
  ];
  const dotSvg = dots.map(([x, y]) => `<circle class="ts-scatter-dot" cx="${x}" cy="${y}" r="3.4"/>`).join("");
  const residuals = dots.slice(0, 5).map(([x, y]) => {
    const lineY = 100 - (x - 30) * 0.28;
    return `<line class="ts-residual" x1="${x}" y1="${y}" x2="${x}" y2="${lineY.toFixed(1)}"/>`;
  }).join("");
  return `
    <svg class="ts-anim" viewBox="0 0 250 130" xmlns="http://www.w3.org/2000/svg">
      ${dotSvg}
      ${residuals}
      <line class="ts-fit-line" x1="20" y1="100" x2="235" y2="35"/>
    </svg>
  `;
}

function tsBuildSvmAnim() {
  const a = [[30, 100], [50, 115], [40, 80], [65, 105], [25, 70]];
  const b = [[190, 30], [210, 50], [225, 20], [200, 65], [230, 45]];
  const dotsA = a.map(([x, y]) => `<circle class="ts-svm-dot-a" cx="${x}" cy="${y}" r="4.5"/>`).join("");
  const dotsB = b.map(([x, y]) => `<circle class="ts-svm-dot-b" cx="${x}" cy="${y}" r="4.5"/>`).join("");
  return `
    <svg class="ts-anim" viewBox="0 0 260 130" xmlns="http://www.w3.org/2000/svg">
      ${dotsA}${dotsB}
      <line class="ts-margin-line" x1="95" y1="125" x2="150" y2="5"/>
      <line class="ts-margin-line" x1="135" y1="125" x2="190" y2="5"/>
      <line class="ts-hyperplane" x1="115" y1="125" x2="170" y2="5"/>
    </svg>
  `;
}

function tsBuildKnnAnim() {
  const neighbors = [
    [130, 40, 0.1], [165, 55, 0.25], [110, 70, 0.4], [150, 85, 0.55], [95, 45, 0.7],
  ];
  const others = [[40, 100], [220, 30], [200, 100], [45, 30]];
  const nSvg = neighbors.map(([x, y, d]) => `<circle class="ts-knn-neighbor" cx="${x}" cy="${y}" r="4.5" fill="var(--accent)" style="animation-delay:${d}s"/>`).join("");
  const oSvg = others.map(([x, y]) => `<circle cx="${x}" cy="${y}" r="4" fill="rgba(120,150,200,0.35)"/>`).join("");
  return `
    <svg class="ts-anim" viewBox="0 0 260 130" xmlns="http://www.w3.org/2000/svg">
      ${oSvg}
      <circle class="ts-knn-ring" cx="130" cy="62" r="55"/>
      ${nSvg}
      <circle class="ts-knn-query" cx="130" cy="62" r="6"/>
      <text class="ts-knn-label" x="130" y="115" text-anchor="middle">majority class wins</text>
    </svg>
  `;
}

function tsBuildNeuralAnim() {
  const inputs  = [[20, 40], [20, 90]];
  const hidden  = [[120, 25], [120, 62], [120, 100]];
  const outputs = [[220, 45], [220, 85]];
  const nodes = (arr, cls) => arr.map(([x, y]) => `<circle class="ts-nn-node ${cls || ""}" cx="${x}" cy="${y}" r="7"/>`).join("");
  let links = "", pulses = "";
  let pIdx = 0;
  inputs.forEach(([x1, y1]) => hidden.forEach(([x2, y2]) => {
    const id = `tsnn${pIdx}`;
    links += `<path id="${id}" class="ts-nn-link" d="M${x1} ${y1} L${x2} ${y2}"/>`;
    pulses += `<circle class="ts-nn-pulse" r="2.6" style="offset-path:path('M${x1} ${y1} L${x2} ${y2}');--pdelay:${(pIdx * 0.09).toFixed(2)}s"/>`;
    pIdx++;
  }));
  hidden.forEach(([x1, y1]) => outputs.forEach(([x2, y2]) => {
    const id = `tsnn${pIdx}`;
    links += `<path id="${id}" class="ts-nn-link" d="M${x1} ${y1} L${x2} ${y2}"/>`;
    pulses += `<circle class="ts-nn-pulse" r="2.6" style="offset-path:path('M${x1} ${y1} L${x2} ${y2}');--pdelay:${(pIdx * 0.09 + 0.35).toFixed(2)}s"/>`;
    pIdx++;
  }));
  return `
    <svg class="ts-anim" viewBox="0 0 240 130" xmlns="http://www.w3.org/2000/svg">
      ${links}
      ${nodes(inputs)}
      ${nodes(hidden)}
      ${nodes(outputs, "ts-nn-out")}
      ${pulses}
    </svg>
  `;
}

function tsBuildNaiveBayesAnim() {
  return `
    <svg class="ts-anim" viewBox="0 0 240 120" xmlns="http://www.w3.org/2000/svg">
      <path class="ts-bell-path" d="M10 100 C 60 100, 70 10, 120 10 C 170 10, 180 100, 230 100"/>
      <line class="ts-bell-sweep" x1="60" y1="10" x2="60" y2="105"/>
    </svg>
  `;
}

function tsBuildGenericAnim() {
  const dots = [0, 0.3, 0.6, 0.9].map(d => `<circle class="ts-flow-dot" cx="20" cy="60" r="5" fill="var(--accent)" style="--fdelay:${d}s"/>`).join("");
  return `
    <svg class="ts-anim" viewBox="0 0 220 120" xmlns="http://www.w3.org/2000/svg">
      <g class="ts-gear" transform="translate(180,60)">
        <circle r="20" fill="none" stroke="var(--accent)" stroke-width="3"/>
        <circle r="6" fill="var(--accent)"/>
      </g>
      ${dots}
      <rect x="120" y="40" width="40" height="40" rx="8" fill="none" stroke="rgba(120,150,200,0.4)" stroke-width="1.6"/>
    </svg>
  `;
}

const TS_FAMILY_ANIM = {
  tree_bagging: tsBuildBaggingAnim,
  boosting: tsBuildBoostingAnim,
  tree_single: tsBuildSingleTreeAnim,
  svm: tsBuildSvmAnim,
  knn: tsBuildKnnAnim,
  neural: tsBuildNeuralAnim,
  naive_bayes: tsBuildNaiveBayesAnim,
  linear: tsBuildLinearAnim,
  generic: tsBuildGenericAnim,
};

const TS_FAMILY_MECHANISM_LABEL = {
  tree_bagging: "Bagged ensemble of decision trees",
  boosting: "Sequential boosting — each round corrects the last",
  tree_single: "Single decision tree",
  svm: "Maximum-margin hyperplane",
  knn: "Instance-based nearest-neighbor vote",
  neural: "Feedforward neural network",
  naive_bayes: "Probabilistic (Bayes' theorem) classifier",
  linear: "Linear coefficient fit",
  generic: "Learned estimator",
};

/* ─── 5. Assemble the full training-story HTML ─── */
function buildTrainingStoryHtml(opts) {
  const { row, rankIdx, leaderboard, cfg = {}, task, meta, isWinner, rankNote, best } = opts;

  const profile = (state.trainResponse && state.trainResponse.dataset_profile)
    || (state.metadata && state.metadata.dataset_profile) || {};
  const targetCol = (state.trainResponse && state.trainResponse.target_column)
    || (state.metadata && state.metadata.target_column) || "target";
  const rowCount = profile.row_count;
  const colCount = profile.column_count;

  const family = tsClassifyFamily(row.name || "");
  const animBuilder = TS_FAMILY_ANIM[family] || TS_FAMILY_ANIM.generic;
  const mechanismLabel = TS_FAMILY_MECHANISM_LABEL[family] || TS_FAMILY_MECHANISM_LABEL.generic;

  // ── Stage 1: data ──
  const s1Visual = tsBuildDataGridVisual(rowCount, colCount, targetCol);
  const s1Text = `<p class="ts-stage-text">Started from <strong>${tsEsc(tsMetric(rowCount))}</strong> rows and <strong>${tsEsc(tsMetric(colCount))}</strong> columns, with <strong>${tsEsc(targetCol)}</strong> set as the prediction target.</p>`;

  // ── Stage 2: cleaning ──
  const missingSummary = (typeof summarizeMissingValueStrategy === "function")
    ? summarizeMissingValueStrategy(cfg.missing_value_strategy)
    : "";
  const checklistItems = [
    missingSummary ? `Missing values handled: ${missingSummary}` : "No missing values needed handling",
    cfg.duplicate_handling ? `Duplicate rows: ${tsLabel(cfg.duplicate_handling)}` : null,
    cfg.outlier_strategy ? `Outlier strategy: ${tsLabel(cfg.outlier_strategy)}` : null,
  ].filter(Boolean);
  const s2Visual = `
    <div class="ts-check-list">
      ${checklistItems.map((t, i) => `
        <div class="ts-check-item" style="animation-delay:${(i * 0.18).toFixed(2)}s">
          <span class="ts-check-icon">${icon ? icon("success") : "✓"}</span>
          <span>${tsEsc(t)}</span>
        </div>
      `).join("")}
    </div>
  `;

  // ── Stage 3: feature engineering ──
  const chipEntries = [
    cfg.encoding_type ? `Encoding: ${tsLabel(cfg.encoding_type)}` : null,
    cfg.scaling_method ? `Scaling: ${tsLabel(cfg.scaling_method)}` : null,
    cfg.normalization ? "Normalization applied" : null,
    cfg.imbalance_handling ? `Imbalance: ${tsLabel(cfg.imbalance_handling)}` : null,
    cfg.feature_interactions ? "Feature interactions" : null,
    (cfg.polynomial_features && Object.keys(cfg.polynomial_features).length) ? "Polynomial features" : null,
    (cfg.feature_selection_plan && Object.keys(cfg.feature_selection_plan).length) ? "Feature selection" : "All features kept",
  ].filter(Boolean);
  const s3Visual = `
    <div class="ts-chip-row">
      ${chipEntries.map((t, i) => `<span class="ts-chip" style="animation-delay:${(i * 0.09).toFixed(2)}s">${tsEsc(t)}</span>`).join("")}
    </div>
  `;

  // ── Stage 4: training (the cinematic centerpiece) ──
  const s4Visual = animBuilder();
  const cvNote = cfg.cross_validation_strategy
    ? `Validated with ${tsLabel(cfg.cross_validation_strategy)}${cfg.cv_folds ? ` across ${cfg.cv_folds} folds` : ""}.`
    : "Validated on a held-out split.";

  // ── Stage 5: evaluation ──
  const metricsEntries = Object.entries(row.metrics || {}).filter(([k]) => !k.startsWith("_"));
  const s5Visual = `
    <div class="ts-metric-grid">
      ${metricsEntries.length ? metricsEntries.map(([k, v], i) => `
        <div class="ts-metric-tile" style="animation-delay:${(i * 0.08).toFixed(2)}s">
          <div class="ts-m-label">${tsEsc(tsLabel(k))}</div>
          <div class="ts-m-val">${tsEsc(tsMetric(v))}</div>
        </div>
      `).join("") : `<p class="mdd-empty-note">No detailed metrics were stored for this model.</p>`}
    </div>
  `;

  // ── Stage 6: verdict ──
  const s6Visual = `
    <div class="ts-verdict-wrap">
      <div class="ts-verdict-badge ${isWinner ? "ts-winner" : "ts-runnerup"}">${isWinner ? "★" : `#${rankIdx + 1}`}</div>
      <p class="ts-stage-text">${tsEsc(rankNote || "")}</p>
    </div>
  `;

  const s4Text = `<p class="ts-stage-text">${tsEsc(meta?.why || "")}</p><p class="ts-stage-text">${tsEsc(cvNote)}</p>`;

  const stages = [
    { title: "Data received", sub: `${tsMetric(rowCount)} rows · ${tsMetric(colCount)} columns`, visual: s1Visual, text: s1Text },
    { title: "Cleaning & preprocessing", sub: "Handling gaps, duplicates, and outliers", visual: s2Visual, text: "" },
    { title: "Feature engineering", sub: "Encoding, scaling, and selection applied before training", visual: s3Visual, text: "" },
    { title: `Training ${tsLabel(row.name || "")}`, sub: mechanismLabel, visual: s4Visual, text: s4Text },
    { title: "Evaluation & scoring", sub: "Measuring performance on held-out data", visual: s5Visual, text: "" },
    { title: "Verdict", sub: `Rank #${rankIdx + 1} of ${leaderboard.length}`, visual: s6Visual, text: "" },
  ];

  // NOTE: every `text` value above is pre-built, trusted HTML (all interpolated
  // user/model data inside it already ran through tsEsc). Render as-is — do not
  // escape again here.
  const dotsHtml = stages.map((s, i) => `<button class="ts-dot${i === 0 ? " ts-dot-active" : ""}" data-stage="${i}" title="${tsEsc(s.title)}"></button>`).join("");
  const stagesHtml = stages.map((s, i) => `
    <section class="ts-stage${i === 0 ? " ts-active" : ""}" data-stage="${i}">
      <div class="ts-stage-head">
        <span class="ts-stage-num">${i + 1}</span>
        <div>
          <div class="ts-stage-title">${tsEsc(s.title)}</div>
          <div class="ts-stage-sub">${tsEsc(s.sub)}</div>
        </div>
      </div>
      <div class="ts-stage-visual">${s.visual}</div>
      ${s.text || ""}
    </section>
  `).join("");

  return `
    <div class="ts-player" data-stage-count="${stages.length}">
      <div class="ts-progress-track"><div class="ts-progress-fill" id="tsProgressFill" style="width:${(100 / stages.length).toFixed(2)}%"></div></div>
      <div class="ts-controls">
        <button type="button" class="ts-nav-btn" id="tsPrevBtn" aria-label="Previous step">‹</button>
        <div class="ts-dots" id="tsDots">${dotsHtml}</div>
        <button type="button" class="ts-nav-btn" id="tsNextBtn" aria-label="Next step">›</button>
        <button type="button" class="ts-play-btn" id="tsPlayBtn">▶ Play</button>
      </div>
      <div class="ts-stage-viewport" id="tsStageViewport">${stagesHtml}</div>
    </div>
  `;
}

/* ─── 6. Player controller — wires nav/play + restarts animations ─── */
function initTrainingStory(root) {
  const player = root.querySelector(".ts-player");
  if (!player) return;

  const viewport = player.querySelector("#tsStageViewport");
  const stages = Array.from(player.querySelectorAll(".ts-stage"));
  const dots = Array.from(player.querySelectorAll(".ts-dot"));
  const prevBtn = player.querySelector("#tsPrevBtn");
  const nextBtn = player.querySelector("#tsNextBtn");
  const playBtn = player.querySelector("#tsPlayBtn");
  const progressFill = player.querySelector("#tsProgressFill");
  const total = stages.length;
  let current = 0;
  let playing = false;
  let timer = null;

  function restartAnimations(stageEl) {
    // Force CSS animations inside the stage to restart by re-inserting
    // a cloned visual node (fresh node = fresh animation timeline).
    const visual = stageEl.querySelector(".ts-stage-visual");
    if (!visual) return;
    const clone = visual.cloneNode(true);
    visual.replaceWith(clone);
  }

  function show(index) {
    current = Math.max(0, Math.min(total - 1, index));
    stages.forEach((s, i) => {
      const active = i === current;
      s.classList.toggle("ts-active", active);
      if (active) restartAnimations(s);
    });
    dots.forEach((d, i) => {
      d.classList.toggle("ts-dot-active", i === current);
      d.classList.toggle("ts-dot-done", i < current);
    });
    if (progressFill) progressFill.style.width = `${((current + 1) / total) * 100}%`;
    if (prevBtn) prevBtn.disabled = current === 0;
  }

  function stopPlaying() {
    playing = false;
    if (timer) { clearInterval(timer); timer = null; }
    if (playBtn) { playBtn.textContent = "▶ Play"; playBtn.classList.remove("is-playing"); }
  }

  function startPlaying() {
    playing = true;
    if (playBtn) { playBtn.textContent = "⏸ Pause"; playBtn.classList.add("is-playing"); }
    timer = setInterval(() => {
      if (current >= total - 1) { stopPlaying(); return; }
      show(current + 1);
    }, 3200);
  }

  prevBtn?.addEventListener("click", () => { stopPlaying(); show(current - 1); });
  nextBtn?.addEventListener("click", () => { stopPlaying(); show(current + 1); });
  playBtn?.addEventListener("click", () => { playing ? stopPlaying() : startPlaying(); });
  dots.forEach((d, i) => d.addEventListener("click", () => { stopPlaying(); show(i); }));

  show(0);
}