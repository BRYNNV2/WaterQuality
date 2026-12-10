(() => {
  "use strict";

  const FEATURE_GROUPS = {
    aluminium: "metals",
    arsenic: "metals",
    barium: "metals",
    cadmium: "metals",
    chromium: "metals",
    copper: "metals",
    lead: "metals",
    mercury: "metals",
    ammonia: "chemical",
    chloramine: "chemical",
    flouride: "chemical",
    nitrates: "chemical",
    nitrites: "chemical",
    perchlorate: "chemical",
    selenium: "chemical",
    silver: "chemical",
    bacteria: "micro_rad",
    viruses: "micro_rad",
    radium: "micro_rad",
    uranium: "micro_rad",
  };

  const GROUP_LABELS = {
    metals: "Logam Berat",
    chemical: "Kimia & Disinfektan",
    micro_rad: "Mikrobiologi & Radiologis",
  };

  const VIEW_TITLES = {
    overview: "Ringkasan Model & Dataset",
    predict: "Klasifikasi Kelayakan Air Interaktif",
    treatment: "Rekomendasi Perbaikan Air (What-If Advisor)",
    telemetry: "Simulasi Monitoring Sensor Real-Time",
    experiments: "Perbandingan 4 Eksperimen BPNN",
    dataset: "Data, Referensi Baku Mutu & Galeri",
    methodology: "Metodologi BPNN & Verifikasi Model",
  };

  const SERIES_COLORS = ["#0F6B73", "#3B5B8C", "#C97A1B", "#B94A3E"];

  const state = {
    staticMode: false,
    metadata: null,
    eda: null,
    thresholdAnalysis: null,
    activeView: "overview",
    historyMetric: "loss",
    selectedCmIndex: 0,
    activeFeatureGroup: "all",
    selectedEdaFeature: "aluminium",
    corrLimit: 10,
    featureValues: {},
    lastPrediction: null,
    selectedBatchFile: null,
    batchResult: null,
    batchFilter: "all",
    batchCurveMode: "roc",
    predictMode: "batch",
    lightboxIndex: 0,
    treatment: {
      sourceFeatures: null,
      whatIfFeatures: null,
      result: null,
      debounceTimer: null,
    },
    telemetry: {
      running: false,
      loading: false,
      timerId: null,
      queue: [],
      cursor: 0,
      windowReadings: [],
      alerts: [],
      tickCounter: 0,
      alertTotal: 0,
    },
  };

  let initReadyPromise = null;
  let resolveInitReady = null;

  const prefersReducedMotion = () =>
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function showToast(message, isError = false) {
    const container = document.getElementById("toastContainer");
    const toast = document.createElement("div");
    toast.className = `toast${isError ? " error" : ""}`;
    toast.textContent = message;
    container.appendChild(toast);
    setTimeout(() => {
      toast.remove();
    }, 3400);
  }

  function formatNumber(val, decimals = 2) {
    return Number(val).toLocaleString("id-ID", {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals,
    });
  }

  function animateValue(el, start, end, duration, formatter) {
    if (!el) return;
    if (prefersReducedMotion() || duration <= 0) {
      el.textContent = formatter(end);
      return;
    }
    const startTime = performance.now();
    const step = (now) => {
      const progress = Math.min(1, (now - startTime) / duration);
      const eased = 1 - Math.pow(1 - progress, 4);
      const current = start + (end - start) * eased;
      el.textContent = formatter(current);
      if (progress < 1) {
        requestAnimationFrame(step);
      } else {
        el.textContent = formatter(end);
      }
    };
    requestAnimationFrame(step);
  }

  // =========================================================================
  // SIDEBAR & NAVIGATION
  // =========================================================================
  function initSidebarAndNav() {
    const appShell = document.getElementById("appShell");
    const toggleBtn = document.getElementById("sidebarToggleBtn");
    const mobileBtn = document.getElementById("mobileMenuBtn");
    const backdrop = document.getElementById("sidebarBackdrop");

    const savedCollapsed = localStorage.getItem("hydrobpnn_sidebar_collapsed") === "true";
    if (savedCollapsed) {
      appShell.classList.add("sidebar-collapsed");
      toggleBtn.setAttribute("aria-expanded", "false");
    }

    const toggleSidebar = () => {
      const collapsed = appShell.classList.toggle("sidebar-collapsed");
      toggleBtn.setAttribute("aria-expanded", String(!collapsed));
      localStorage.setItem("hydrobpnn_sidebar_collapsed", String(collapsed));
    };

    toggleBtn.addEventListener("click", toggleSidebar);

    const closeMobile = () => appShell.classList.remove("mobile-open");
    mobileBtn.addEventListener("click", () => appShell.classList.toggle("mobile-open"));
    backdrop.addEventListener("click", closeMobile);

    document.addEventListener("keydown", (e) => {
      const tag = document.activeElement?.tagName;
      if (e.key === "[" && tag !== "INPUT" && tag !== "TEXTAREA" && tag !== "SELECT") {
        if (window.innerWidth > 960) {
          toggleSidebar();
        }
      } else if (e.key === "Escape") {
        closeMobile();
        closeLightbox();
      }
    });

    document.querySelectorAll("[data-nav]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.preventDefault();
        switchView(btn.dataset.nav);
        closeMobile();
      });
    });

    document.querySelectorAll("[data-nav-jump]").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.navJump));
    });

    document.getElementById("quickPredictBtn").addEventListener("click", () => {
      switchView("predict");
    });
  }

  function switchView(viewName) {
    if (!VIEW_TITLES[viewName]) return;
    state.activeView = viewName;

    document.querySelectorAll(".nav-item").forEach((el) => {
      el.classList.toggle("active", el.dataset.nav === viewName);
    });
    document.querySelectorAll(".view-section").forEach((sec) => {
      sec.classList.toggle("active", sec.id === `view-${viewName}`);
    });
    document.getElementById("pageTitle").textContent = VIEW_TITLES[viewName];

    if (viewName === "telemetry") {
      requestAnimationFrame(() => renderTelemetryView(true));
      return;
    }

    if (!state.metadata) return;
    if (viewName === "overview") {
      renderOverviewCharts();
    } else if (viewName === "experiments") {
      renderExperimentsCharts();
      if (state.thresholdAnalysis) {
        renderThresholdAnalysis();
      } else {
        loadThresholdAnalysis();
      }
    } else if (viewName === "dataset") {
      if (state.eda) {
        renderEdaCharts();
      } else {
        loadEdaAnalytics();
      }
    } else if (viewName === "predict") {
      if (state.predictMode === "single" && !state.lastPrediction) {
        runSinglePrediction(true);
      } else if (state.predictMode === "batch" && state.batchResult) {
        requestAnimationFrame(() => renderBatchCharts(state.batchResult));
      }
    } else if (viewName === "treatment") {
      if (state.treatment.result) {
        requestAnimationFrame(() => renderTreatmentTrajectory(state.treatment.result));
      } else {
        runTreatmentOptimization(true);
      }
    }
  }

  // =========================================================================
  // OVERVIEW VIEW
  // =========================================================================
  function renderOverviewStatic() {
    const meta = state.metadata;
    const best = meta.best_model;
    const m = best.metrics;

    animateValue(document.querySelector('[data-kpi="accuracy"]'), 0, m.accuracy * 100, 900, (v) => `${v.toFixed(2)}%`);
    animateValue(document.querySelector('[data-kpi="f1"]'), 0, m.f1_score * 100, 950, (v) => `${v.toFixed(2)}%`);
    animateValue(document.querySelector('[data-kpi="auc"]'), 0, m.roc_auc, 1000, (v) => v.toFixed(4));
    animateValue(document.querySelector('[data-kpi="cleanRows"]'), 0, meta.dataset.clean_rows, 900, (v) =>
      Math.round(v).toLocaleString("id-ID")
    );

    document.getElementById("kpiBestArch").textContent = `Arsitektur ${best.architecture}`;
    document.getElementById("kpiPrecRec").textContent = `Precision ${(m.precision * 100).toFixed(1)}% · Recall ${(m.recall * 100).toFixed(1)}%`;
    document.getElementById("kpiMacroF1").textContent = `Macro F1 ${(m.macro_f1 * 100).toFixed(2)}%`;
    document.getElementById("kpiSplitFoot").textContent = `Train ${meta.dataset.split.train} · Val ${meta.dataset.split.validation} · Test ${meta.dataset.split.test}`;
    document.getElementById("historySubtitle").textContent = `${best.name} — ${best.epochs_ran} epoch terlatih (EarlyStopping)`;

    const splitPills = document.getElementById("overviewSplitPills");
    const split = meta.dataset.split;
    splitPills.innerHTML = `
      <div class="split-pill"><strong>${split.train.toLocaleString("id-ID")}</strong><span>Train (70%)</span></div>
      <div class="split-pill"><strong>${split.validation.toLocaleString("id-ID")}</strong><span>Val (15%)</span></div>
      <div class="split-pill"><strong>${split.test.toLocaleString("id-ID")}</strong><span>Test (15%)</span></div>
    `;

    renderArchitectureDiagram();

    document.querySelectorAll("[data-history-metric]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-history-metric]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.historyMetric = btn.dataset.historyMetric;
        renderOverviewHistoryChart();
      });
    });
  }

  function renderArchitectureDiagram() {
    const best = state.metadata.best_model;
    const layers = [
      { label: "Input Layer", units: 20, sub: "StandardScaler" },
      ...best.hidden_units.map((u, idx) => ({
        label: `Hidden ${idx + 1}`,
        units: u,
        sub: best.activation_hidden,
      })),
      { label: "Output Layer", units: 1, sub: best.activation_output },
    ];

    const width = 560;
    const height = 210;
    const colGap = width / (layers.length + 0.5);
    const xPositions = layers.map((_, idx) => Math.round((idx + 0.75) * colGap));

    const layerNodes = layers.map((layer, lIdx) => {
      const displayCount = Math.min(layer.units, 6);
      const spacing = 22;
      const totalH = (displayCount - 1) * spacing;
      const startY = (height - 38) / 2 - totalH / 2 + 12;
      const nodes = [];
      for (let i = 0; i < displayCount; i++) {
        nodes.push({ x: xPositions[lIdx], y: startY + i * spacing });
      }
      return { ...layer, nodes, x: xPositions[lIdx] };
    });

    let edgesSvg = "";
    for (let l = 0; l < layerNodes.length - 1; l++) {
      for (const a of layerNodes[l].nodes) {
        for (const b of layerNodes[l + 1].nodes) {
          edgesSvg += `<line x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}" stroke="#CDD5D0" stroke-width="1" opacity="0.75"/>`;
        }
      }
    }

    let nodesSvg = "";
    layerNodes.forEach((layer, idx) => {
      const isOutput = idx === layerNodes.length - 1;
      const isInput = idx === 0;
      const fill = isOutput ? "#ECF8F3" : isInput ? "#E8F3F4" : "#FFFFFF";
      const stroke = isOutput ? "#137A55" : isInput ? "#0F6B73" : "#3B5B8C";

      layer.nodes.forEach((n) => {
        nodesSvg += `<circle cx="${n.x}" cy="${n.y}" r="7.5" fill="${fill}" stroke="${stroke}" stroke-width="1.8"/>`;
      });

      if (layer.units > 6) {
        const lastY = layer.nodes[layer.nodes.length - 1].y;
        nodesSvg += `<text x="${layer.x}" y="${lastY + 18}" text-anchor="middle" font-size="11" fill="#59656C" font-family="JetBrains Mono, monospace">... (${layer.units})</text>`;
      }

      nodesSvg += `<text x="${layer.x}" y="18" text-anchor="middle" font-size="11.5" font-weight="700" fill="#11181C">${layer.label}</text>`;
      nodesSvg += `<text x="${layer.x}" y="${height - 10}" text-anchor="middle" font-size="10.5" fill="#59656C" font-family="JetBrains Mono, monospace">${layer.units} neuron · ${layer.sub}</text>`;
    });

    document.getElementById("architectureSvgContainer").innerHTML = `
      <svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Diagram Arsitektur BPNN ${best.architecture}">
        ${edgesSvg}
        ${nodesSvg}
      </svg>
    `;

    const totalParams = state.metadata.runtime.layers.reduce((sum, l) => sum + l.params, 0);
    document.getElementById("architectureSpecs").innerHTML = `
      <div class="spec-box"><span>Model Terpilih</span><strong>${best.name}</strong></div>
      <div class="spec-box"><span>Optimizer &amp; LR</span><strong class="mono">${best.optimizer} · ${best.learning_rate}</strong></div>
      <div class="spec-box"><span>Batch Size</span><strong class="mono">${best.batch_size}</strong></div>
      <div class="spec-box"><span>Total Parameter</span><strong class="mono">${totalParams.toLocaleString("id-ID")} bobot</strong></div>
    `;
  }

  function renderOverviewCharts() {
    renderOverviewHistoryChart();
    renderOverviewDistributionChart();
  }

  function renderOverviewHistoryChart() {
    const host = document.getElementById("overviewHistoryChart");
    if (!host || !window.HydroCharts) return;
    const hist = state.metadata.best_model.history;
    const metric = state.historyMetric;
    const trainData = hist[metric];
    const valData = hist[`val_${metric}`];
    const labels = trainData.map((_, i) => `Ep ${i + 1}`);

    const metricNames = {
      loss: "Binary Cross-Entropy Loss",
      accuracy: "Accuracy",
      auc: "ROC-AUC",
    };

    window.HydroCharts.renderLineChart(host, {
      labels,
      height: 265,
      smooth: true,
      beginAtZero: metric === "loss",
      yFormat: (v) => Number(v).toFixed(2),
      series: [
        {
          label: `Training ${metricNames[metric]}`,
          data: trainData,
          color: "#0F6B73",
          fill: "rgba(15, 107, 115, 0.10)",
          width: 2.3,
        },
        {
          label: `Validation ${metricNames[metric]}`,
          data: valData,
          color: "#C97A1B",
          dashed: true,
          width: 2.2,
        },
      ],
    });
  }

  function renderOverviewDistributionChart() {
    const host = document.getElementById("overviewDistributionChart");
    if (!host || !window.HydroCharts) return;
    const dist = state.metadata.dataset.class_distribution;

    window.HydroCharts.renderDonutChart(host, {
      centerLabel: "Data Bersih",
      items: [
        { label: "Tidak Aman (0)", value: dist["0_tidak_aman"], color: "#B9382C" },
        { label: "Aman (1)", value: dist["1_aman"], color: "#137A55" },
      ],
    });
  }

  // =========================================================================
  // PREDICT VIEW (SINGLE + BATCH CSV)
  // =========================================================================
  function initPredictView() {
    const thresholdSlider = document.getElementById("thresholdSlider");
    const thresholdValue = document.getElementById("thresholdValue");

    thresholdSlider.addEventListener("input", () => {
      thresholdValue.textContent = Number(thresholdSlider.value).toFixed(2);
    });
    thresholdSlider.addEventListener("change", () => {
      if (state.predictMode === "batch" && state.selectedBatchFile) {
        runBatchPrediction();
      } else if (state.lastPrediction) {
        runSinglePrediction(true);
      }
    });

    document.querySelectorAll("[data-predict-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-predict-mode]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const mode = btn.dataset.predictMode;
        state.predictMode = mode;
        document.getElementById("predictSinglePanel").classList.toggle("active", mode === "single");
        document.getElementById("predictBatchPanel").classList.toggle("active", mode === "batch");
        if (mode === "batch" && state.batchResult) {
          requestAnimationFrame(() => renderBatchCharts(state.batchResult));
        } else if (mode === "single" && !state.lastPrediction) {
          runSinglePrediction(true);
        }
      });
    });

    document.querySelectorAll("#featureGroupTabs .pill-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#featureGroupTabs .pill-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.activeFeatureGroup = btn.dataset.group;
        filterFeatureInputCards();
      });
    });

    buildFeatureInputs();
    applyPreset("aman", false);

    document.getElementById("presetSafeBtn").addEventListener("click", () => applyPreset("aman", true));
    document.getElementById("presetUnsafeBtn").addEventListener("click", () => applyPreset("tidak_aman", true));
    document.getElementById("presetMedianBtn").addEventListener("click", () => applyPreset("median", true));
    document.getElementById("presetZeroBtn").addEventListener("click", () => applyPreset("zero", true));
    document.getElementById("runSinglePredictBtn").addEventListener("click", () => runSinglePrediction(false));

    const openTreatBtn = document.getElementById("openTreatmentFromSingleBtn");
    if (openTreatBtn) {
      openTreatBtn.addEventListener("click", () => {
        state.treatment.sourceFeatures = { ...state.featureValues };
        switchView("treatment");
        runTreatmentOptimization(false);
      });
    }

    initBatchCsvControls();
  }

  function buildFeatureInputs() {
    const grid = document.getElementById("featureInputsGrid");
    grid.innerHTML = "";

    state.metadata.features.forEach((f) => {
      const group = FEATURE_GROUPS[f.name] || "chemical";
      const step = f.max <= 0.25 ? "0.001" : f.max <= 2 ? "0.01" : "0.05";

      const card = document.createElement("div");
      card.className = "feature-field";
      card.dataset.feature = f.name;
      card.dataset.group = group;

      const guideLabel = f.guideline === 0 ? `Batas: 0 ${f.unit}` : `Batas ≤ ${f.guideline} ${f.unit}`;

      card.innerHTML = `
        <div class="feature-field-top">
          <span class="feature-field-name">${f.label}</span>
          <span class="feature-field-guide">${guideLabel}</span>
        </div>
        <div class="feature-field-controls">
          <input class="feature-range" type="range" min="0" max="${f.max}" step="${step}" value="${f.median}" aria-label="Slider ${f.label}">
          <input class="feature-num" type="number" min="0" step="${step}" value="${f.median}" aria-label="Nilai ${f.label}">
        </div>
      `;

      const rangeEl = card.querySelector(".feature-range");
      const numEl = card.querySelector(".feature-num");

      const updateVal = (raw) => {
        const val = Math.max(0, Number(raw) || 0);
        state.featureValues[f.name] = val;
        rangeEl.value = String(Math.min(f.max, val));
        numEl.value = String(val);
        const exceeded = f.guideline === 0 ? val > 0 : val > f.guideline;
        card.classList.toggle("exceeded", exceeded);
      };

      rangeEl.addEventListener("input", () => updateVal(rangeEl.value));
      numEl.addEventListener("input", () => updateVal(numEl.value));

      grid.appendChild(card);
    });
  }

  function filterFeatureInputCards() {
    const group = state.activeFeatureGroup;
    document.querySelectorAll("#featureInputsGrid .feature-field").forEach((card) => {
      const visible = group === "all" || card.dataset.group === group;
      card.classList.toggle("hidden", !visible);
    });
  }

  function applyPreset(presetKey, runAfter = true) {
    const features = state.metadata.features;
    const presets = state.metadata.sample_presets;

    features.forEach((f) => {
      let val = 0;
      if (presetKey === "aman" || presetKey === "tidak_aman") {
        val = presets[presetKey].features[f.name];
      } else if (presetKey === "median") {
        val = f.median;
      } else if (presetKey === "zero") {
        val = 0;
      }

      state.featureValues[f.name] = val;
      const card = document.querySelector(`#featureInputsGrid .feature-field[data-feature="${f.name}"]`);
      if (card) {
        card.querySelector(".feature-range").value = String(Math.min(f.max, val));
        card.querySelector(".feature-num").value = String(val);
        const exceeded = f.guideline === 0 ? val > 0 : val > f.guideline;
        card.classList.toggle("exceeded", exceeded);
      }
    });

    if (runAfter) {
      runSinglePrediction(false);
    }
  }

  async function runSinglePrediction(silent = false) {
    const threshold = Number(document.getElementById("thresholdSlider").value);
    const btn = document.getElementById("runSinglePredictBtn");
    btn.disabled = true;

    try {
      let data;
      if (state.staticMode) {
        data = window.HydroClientBPNN.predictSingle(state.featureValues, threshold);
      } else {
        const res = await fetch("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            features: state.featureValues,
            threshold,
          }),
        });
        data = await res.json();
        if (!res.ok) {
          throw new Error(data.detail || "Gagal memproses prediksi.");
        }
      }
      state.lastPrediction = data;
      renderSinglePredictionResult(data);
      if (!silent) {
        showToast(`Prediksi selesai: ${data.label} (${(data.prob_safe * 100).toFixed(1)}%)`);
      }
    } catch (err) {
      showToast(err.message, true);
    } finally {
      btn.disabled = false;
    }
  }

  function renderSinglePredictionResult(result) {
    const badge = document.getElementById("resultStatusBadge");
    const isSafe = result.prediction === 1;
    badge.className = `status-badge ${isSafe ? "safe" : "unsafe"}`;
    badge.textContent = isSafe ? "LAYAK / AMAN" : "TIDAK AMAN";

    document.getElementById("resultEngineMeta").textContent =
      `Engine: ${result.engine === "keras" ? "Keras (.keras)" : "Portable NumPy"} · Threshold ${result.threshold.toFixed(2)}`;

    const arc = document.getElementById("gaugeArc");
    const maxLen = 239;
    arc.style.stroke = isSafe ? "#137A55" : "#B9382C";
    arc.style.strokeDashoffset = String(maxLen * (1 - result.prob_safe));

    const pctText = document.getElementById("gaugePercentText");
    animateValue(pctText, 0, result.prob_safe * 100, 650, (v) => `${v.toFixed(1)}%`);

    document.getElementById("probSafeVal").textContent = `${(result.prob_safe * 100).toFixed(2)}%`;
    document.getElementById("probUnsafeVal").textContent = `${(result.prob_unsafe * 100).toFixed(2)}%`;
    document.getElementById("exceedCountVal").textContent = `${result.exceedance_count} / 20 melewati batas`;

    const pClip = Math.min(Math.max(result.prob_safe, 1e-6), 1 - 1e-6);
    const logitZ = Number.isFinite(result.logit_z) ? result.logit_z : Math.log(pClip / (1 - pClip));
    const thClip = Math.min(Math.max(result.threshold, 1e-6), 1 - 1e-6);
    const thresholdLogit = Number.isFinite(result.threshold_logit) ? result.threshold_logit : Math.log(thClip / (1 - thClip));
    const margin = Number.isFinite(result.decision_margin) ? result.decision_margin : result.prob_safe - result.threshold;

    document.getElementById("logitVal").textContent = `${logitZ >= 0 ? "+" : ""}${logitZ.toFixed(2)}`;
    const marginEl = document.getElementById("marginVal");
    marginEl.textContent = `${margin >= 0 ? "+" : ""}${(margin * 100).toFixed(2)}%`;
    marginEl.className = `prob-val mono ${margin >= 0 ? "text-safe" : "text-unsafe"}`;

    renderSigmoidDecisionChart(result, logitZ, thresholdLogit);
    renderScorePositionChart(result);
    renderImpactChart(result.top_impacts);
    renderSampleProfileChart(result.sample_profile);
    renderExceedanceList(result.exceedances);
  }

  function renderSigmoidDecisionChart(result, logitZ, thresholdLogit) {
    const host = document.getElementById("sigmoidDecisionChart");
    if (!host || !window.HydroCharts) return;
    window.HydroCharts.renderSigmoidDecisionChart(host, {
      logitZ,
      probSafe: result.prob_safe,
      threshold: result.threshold,
      thresholdLogit,
      prediction: result.prediction,
      height: 235,
    });
  }

  function renderScorePositionChart(result) {
    const host = document.getElementById("sampleScoreDistChart");
    if (!host || !window.HydroCharts) return;
    const bins = result.score_distribution;
    if (!Array.isArray(bins) || !bins.length) {
      renderChartEmptyState(
        host,
        "Distribusi Skor Klasifikasi Belum Termuat",
        "Restart server (python app.py) di terminal agar distribusi populasi Test Set aktif.",
        () => runSinglePrediction(false)
      );
      return;
    }
    const pct = Number(result.sample_percentile ?? 50);
    document.getElementById("scoreDistSubtitle").textContent =
      `Skor sampel berada pada persentil ke-${pct.toFixed(1)}% dari 1.198 sampel Test Set`;
    window.HydroCharts.renderScorePositionChart(host, {
      bins,
      sampleProb: result.prob_safe,
      threshold: result.threshold,
      percentile: pct,
      prediction: result.prediction,
      height: 235,
    });
  }

  function renderSampleProfileChart(profile) {
    const host = document.getElementById("sampleProfileChart");
    if (!host || !window.HydroCharts) return;
    if (!Array.isArray(profile) || !profile.length) {
      host.innerHTML = `<p class="empty-note">Profil perbandingan belum tersedia.</p>`;
      return;
    }
    window.HydroCharts.renderComparisonProfileChart(host, { items: profile });
  }

  function renderImpactChart(impacts) {
    const host = document.getElementById("impactBarChart");
    if (!host || !window.HydroCharts) return;

    window.HydroCharts.renderDivergingBarChart(host, {
      items: impacts.map((item) => ({
        label: item.label,
        value: Number((item.delta * 100).toFixed(2)),
      })),
    });
  }

  function renderExceedanceList(exceedances) {
    const box = document.getElementById("exceedanceList");
    if (!exceedances.length) {
      box.innerHTML = `<p class="empty-note text-safe">Semua 20 parameter berada di bawah batas ambang referensi.</p>`;
      return;
    }

    box.innerHTML = exceedances
      .map(
        (item) => `
        <div class="exceed-item">
          <div>
            <strong>${item.label}</strong>
            <div class="exceed-meta mono">${item.value} ${item.unit} (batas ${item.guideline} ${item.unit})</div>
          </div>
          <span class="exceed-ratio">${item.ratio ? `${item.ratio}× batas` : "> 0"}</span>
        </div>
      `
      )
      .join("");
  }

  // Batch CSV
  function initBatchCsvControls() {
    const dropzone = document.getElementById("csvDropzone");
    const fileInput = document.getElementById("csvFileInput");
    const browseBtn = document.getElementById("browseCsvBtn");
    const runBtn = document.getElementById("runBatchPredictBtn");

    const setSelectedFile = (file) => {
      if (!file) return;
      state.selectedBatchFile = file;
      document.getElementById("dropzoneFileName").textContent = `File terpilih: ${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
      runBtn.disabled = false;
    };

    browseBtn.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("click", (e) => {
      if (e.target === dropzone || e.target.classList.contains("dropzone-title")) {
        fileInput.click();
      }
    });
    fileInput.addEventListener("change", () => setSelectedFile(fileInput.files[0]));

    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      if (e.dataTransfer.files.length) {
        setSelectedFile(e.dataTransfer.files[0]);
      }
    });

    document.getElementById("downloadTemplateBtn").addEventListener("click", () => {
      const names = state.metadata.features.map((f) => f.name);
      const safeRow = names.map((n) => state.metadata.sample_presets.aman.features[n]);
      const unsafeRow = names.map((n) => state.metadata.sample_presets.tidak_aman.features[n]);
      const csvText = `${names.join(",")},is_safe\n${safeRow.join(",")},1\n${unsafeRow.join(",")},0\n`;
      triggerDownload(csvText, "template_water_quality.csv", "text/csv;charset=utf-8;");
    });

    runBtn.addEventListener("click", runBatchPrediction);

    document.querySelectorAll("#batchFilterGroup .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#batchFilterGroup .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.batchFilter = btn.dataset.batchFilter;
        renderBatchPreviewTable();
      });
    });

    document.getElementById("downloadBatchResultBtn").addEventListener("click", () => {
      if (!state.batchResult) return;
      triggerDownload(state.batchResult.csv_output, "hasil_prediksi_bpnn.csv", "text/csv;charset=utf-8;");
    });

    document.querySelectorAll("#batchCurveModeGroup .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#batchCurveModeGroup .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.batchCurveMode = btn.dataset.batchCurve;
        if (state.batchResult) {
          renderBatchClassCurve(state.batchResult);
        }
      });
    });
  }

  async function runBatchPrediction() {
    if (!state.selectedBatchFile) return;
    const runBtn = document.getElementById("runBatchPredictBtn");
    runBtn.disabled = true;

    const threshold = Number(document.getElementById("thresholdSlider").value);

    try {
      let data;
      if (state.staticMode) {
        const csvText = await state.selectedBatchFile.text();
        data = window.HydroClientBPNN.predictBatchCsv(csvText, threshold);
      } else {
        const formData = new FormData();
        formData.append("file", state.selectedBatchFile);
        formData.append("threshold", String(threshold));
        const res = await fetch("/api/predict-batch", { method: "POST", body: formData });
        data = await res.json();
        if (!res.ok) {
          throw new Error(data.detail || "Gagal memproses CSV batch.");
        }
      }
      state.batchResult = data;
      renderBatchResults(data);
      showToast(`Batch selesai: ${data.valid_rows} baris diprediksi.`);
    } catch (err) {
      showToast(err.message, true);
    } finally {
      runBtn.disabled = false;
    }
  }

  function computeFallbackHistogram(previewRows) {
    const bins = Array.from({ length: 10 }, (_, i) => ({
      start: Number((i * 0.1).toFixed(2)),
      end: Number(((i + 1) * 0.1).toFixed(2)),
      count: 0,
    }));
    (previewRows || []).forEach((row) => {
      const p = Math.max(0, Math.min(1, Number(row.predicted_prob_safe ?? 0)));
      const idx = Math.min(9, Math.floor(p * 10));
      bins[idx].count += 1;
    });
    return bins;
  }

  function renderBatchCharts(data) {
    const donutHost = document.getElementById("batchDonutChart");
    const histHost = document.getElementById("batchHistChart");
    const sigmoidHost = document.getElementById("batchSigmoidChart");
    const exceedHost = document.getElementById("batchExceedChart");
    if (!window.HydroCharts) return;

    if (donutHost) {
      window.HydroCharts.renderDonutChart(donutHost, {
        centerLabel: "Total Valid",
        items: [
          { label: "Aman (1)", value: data.safe_count, color: "#137A55" },
          { label: "Tidak Aman (0)", value: data.unsafe_count, color: "#B9382C" },
        ],
      });
    }

    if (histHost) {
      const bins = Array.isArray(data.prob_histogram) && data.prob_histogram.length
        ? data.prob_histogram
        : computeFallbackHistogram(data.preview);
      window.HydroCharts.renderHistogramChart(histHost, {
        bins,
        threshold: Number(data.threshold ?? 0.5),
        height: 235,
      });
    }

    if (sigmoidHost) {
      if (Array.isArray(data.sigmoid_points) && data.sigmoid_points.length) {
        document.getElementById("batchSigmoidSubtitle").textContent =
          `Menampilkan ${data.sigmoid_points.length} titik sampel CSV pada kurva aktivasi σ(z)`;
        window.HydroCharts.renderBatchSigmoidScatterChart(sigmoidHost, {
          points: data.sigmoid_points,
          threshold: Number(data.threshold ?? 0.5),
          height: 265,
        });
      } else {
        renderChartEmptyState(
          sigmoidHost,
          "Kurva Sigmoid Batch Belum Tersedia",
          "Restart server (python app.py) untuk mengaktifkan sebaran kurva Sigmoid CSV.",
          runBatchPrediction
        );
      }
    }

    renderBatchClassCurve(data);
    renderBatchEvalBox(data);

    if (exceedHost) {
      if (Array.isArray(data.top_exceedances) && data.top_exceedances.length) {
        window.HydroCharts.renderHorizontalPercentBarChart(exceedHost, {
          items: data.top_exceedances,
        });
      } else {
        renderChartEmptyState(
          exceedHost,
          "Ringkasan Pelanggaran Baku Mutu Belum Tersedia",
          "Restart server (python app.py) untuk mengaktifkan analisis pelanggaran baku mutu CSV.",
          runBatchPrediction
        );
      }
    }
  }

  function renderBatchClassCurve(data) {
    const host = document.getElementById("batchClassCurveChart");
    const subtitle = document.getElementById("batchClassCurveSubtitle");
    if (!host || !window.HydroCharts) return;

    const gtEval = data.ground_truth_eval;
    const hasRoc = Boolean(gtEval && gtEval.roc_curve && Array.isArray(gtEval.roc_curve.fpr));
    const useRoc = state.batchCurveMode === "roc" && hasRoc;

    if (useRoc) {
      subtitle.textContent = `Kurva ROC Aktual CSV (AUC = ${Number(gtEval.roc_auc).toFixed(4)} · ${gtEval.samples} sampel berlabel)`;
      window.HydroCharts.renderLineChart(host, {
        xMode: "linear",
        xDomain: [0, 1],
        yDomain: [0, 1.02],
        height: 265,
        xTitle: "False Positive Rate (1 - Specificity)",
        yTitle: "True Positive Rate (Recall)",
        yFormat: (v) => Number(v).toFixed(2),
        series: [
          {
            label: `BPNN Batch ROC (AUC ${Number(gtEval.roc_auc).toFixed(4)})`,
            color: "#0F6B73",
            width: 2.4,
            data: gtEval.roc_curve.fpr.map((fpr, i) => ({ x: fpr, y: gtEval.roc_curve.tpr[i] })),
          },
          {
            label: "Random Baseline (AUC 0.5000)",
            color: "#9BA5AA",
            dashed: true,
            width: 1.4,
            data: [{ x: 0, y: 0 }, { x: 1, y: 1 }],
          },
        ],
      });
      return;
    }

    const sens = data.threshold_sensitivity;
    if (Array.isArray(sens) && sens.length) {
      subtitle.textContent = hasRoc
        ? "Sensitivitas persentase kelas Aman vs Tidak Aman pada threshold 0.10–0.90"
        : "Sensitivitas proporsi kelas Aman vs Tidak Aman (CSV tanpa 2 kelas label is_safe)";
      window.HydroCharts.renderLineChart(host, {
        xMode: "linear",
        xDomain: [0.1, 0.9],
        yDomain: [0, 102],
        height: 265,
        smooth: true,
        xTitle: "Decision Threshold P(is_safe = 1)",
        yTitle: "Persentase Sampel CSV (%)",
        xLabelPrefix: "Threshold = ",
        xFormat: (v) => v.toFixed(2),
        yFormat: (v) => `${Math.round(v)}%`,
        yTooltipFormat: (v) => `${Number(v).toFixed(1)}%`,
        verticalMarker: {
          x: Number(data.threshold ?? 0.5),
          label: `Aktif ${Number(data.threshold ?? 0.5).toFixed(2)}`,
          color: "#B4690E",
        },
        series: [
          {
            label: "% Diprediksi Aman (1)",
            color: "#137A55",
            width: 2.3,
            data: sens.map((s) => ({ x: s.threshold, y: s.safe_pct })),
          },
          {
            label: "% Diprediksi Tidak Aman (0)",
            color: "#B9382C",
            width: 2.3,
            data: sens.map((s) => ({ x: s.threshold, y: s.unsafe_pct })),
          },
        ],
      });
    } else {
      renderChartEmptyState(
        host,
        "Kurva Klasifikasi Batch Belum Tersedia",
        "Restart server (python app.py) untuk mengaktifkan Kurva ROC & Sensitivitas Threshold CSV.",
        runBatchPrediction
      );
    }
  }

  function renderBatchEvalBox(data) {
    const box = document.getElementById("batchEvalMatrixBox");
    const subtitle = document.getElementById("batchEvalSubtitle");
    if (!box) return;

    const gtEval = data.ground_truth_eval;
    if (gtEval && Array.isArray(gtEval.confusion_matrix)) {
      const [[tn, fp], [fn, tp]] = gtEval.confusion_matrix;
      const total = Math.max(1, tn + fp + fn + tp);
      subtitle.textContent = `Evaluasi terhadap kolom is_safe pada CSV (${gtEval.samples.toLocaleString("id-ID")} baris berlabel)`;
      box.innerHTML = `
        <div class="cm-grid">
          <div></div>
          <div class="cm-axis-head">Pred: Tidak Aman (0)</div>
          <div class="cm-axis-head">Pred: Aman (1)</div>

          <div class="cm-axis-side">Aktual:<br>Tidak Aman (0)</div>
          <div class="cm-cell cm-diag">
            <div class="cm-cell-tag">TN</div>
            <div class="cm-cell-val">${tn}</div>
            <div class="cm-cell-pct">${((tn / total) * 100).toFixed(1)}%</div>
          </div>
          <div class="cm-cell cm-off">
            <div class="cm-cell-tag">FP</div>
            <div class="cm-cell-val">${fp}</div>
            <div class="cm-cell-pct">${((fp / total) * 100).toFixed(1)}%</div>
          </div>

          <div class="cm-axis-side">Aktual:<br>Aman (1)</div>
          <div class="cm-cell cm-off">
            <div class="cm-cell-tag">FN</div>
            <div class="cm-cell-val">${fn}</div>
            <div class="cm-cell-pct">${((fn / total) * 100).toFixed(1)}%</div>
          </div>
          <div class="cm-cell cm-diag">
            <div class="cm-cell-tag">TP</div>
            <div class="cm-cell-val">${tp}</div>
            <div class="cm-cell-pct">${((tp / total) * 100).toFixed(1)}%</div>
          </div>
        </div>
        <div class="batch-eval-metrics">
          <div class="spec-box"><span>Accuracy</span><strong class="mono">${(gtEval.accuracy * 100).toFixed(2)}%</strong></div>
          <div class="spec-box"><span>Precision</span><strong class="mono">${(gtEval.precision * 100).toFixed(2)}%</strong></div>
          <div class="spec-box"><span>Recall</span><strong class="mono">${(gtEval.recall * 100).toFixed(2)}%</strong></div>
          <div class="spec-box"><span>F1-Score</span><strong class="mono">${(gtEval.f1_score * 100).toFixed(2)}%</strong></div>
        </div>
      `;
      return;
    }

    const tiers = data.confidence_tiers;
    if (tiers) {
      subtitle.textContent = "CSV tanpa kolom label is_safe — menampilkan distribusi tingkat keyakinan model";
      box.innerHTML = `
        <div class="confidence-tiers-grid">
          <div class="tier-card safe">
            <span>Yakin Aman (≥ 80%)</span>
            <strong class="text-safe">${tiers.high_safe.toLocaleString("id-ID")}</strong>
            <span>${((tiers.high_safe / data.valid_rows) * 100).toFixed(1)}% sampel</span>
          </div>
          <div class="tier-card">
            <span>Area Batas (20%–80%)</span>
            <strong>${tiers.borderline.toLocaleString("id-ID")}</strong>
            <span>${((tiers.borderline / data.valid_rows) * 100).toFixed(1)}% sampel</span>
          </div>
          <div class="tier-card unsafe">
            <span>Yakin Tidak Aman (≤ 20%)</span>
            <strong class="text-unsafe">${tiers.high_unsafe.toLocaleString("id-ID")}</strong>
            <span>${((tiers.high_unsafe / data.valid_rows) * 100).toFixed(1)}% sampel</span>
          </div>
        </div>
      `;
      return;
    }

    renderChartEmptyState(
      box,
      "Evaluasi Klasifikasi Batch Belum Tersedia",
      "Restart server (python app.py) untuk mengaktifkan Confusion Matrix & distribusi keyakinan batch.",
      runBatchPrediction
    );
  }

  function renderBatchResults(data) {
    document.getElementById("batchResultsArea").classList.remove("hidden");
    document.getElementById("batchValidRows").textContent = data.valid_rows.toLocaleString("id-ID");
    document.getElementById("batchDroppedNote").textContent = `${data.dropped_rows} baris tidak valid dilewati`;
    document.getElementById("batchSafeCount").textContent = data.safe_count.toLocaleString("id-ID");
    document.getElementById("batchSafePct").textContent = `${data.safe_pct}% dari total`;
    document.getElementById("batchUnsafeCount").textContent = data.unsafe_count.toLocaleString("id-ID");
    document.getElementById("batchGtAcc").textContent =
      data.ground_truth_accuracy !== null ? `${(data.ground_truth_accuracy * 100).toFixed(2)}%` : "N/A";

    const unsafePct = Number((100 - data.safe_pct).toFixed(2));
    document.getElementById("batchDonutSubtitle").textContent =
      `Total ${data.valid_rows.toLocaleString("id-ID")} sampel valid · Threshold ${Number(data.threshold).toFixed(2)}`;
    document.getElementById("batchProportionSummary").innerHTML = `
      <div class="prop-row">
        <div class="prop-row-head">
          <span class="prop-row-label"><span class="prop-dot safe"></span>Aman (1)</span>
          <span class="mono">${data.safe_count.toLocaleString("id-ID")} (${data.safe_pct}%)</span>
        </div>
        <div class="prop-bar-track"><div class="prop-bar-fill safe" style="width: ${data.safe_pct}%"></div></div>
      </div>
      <div class="prop-row">
        <div class="prop-row-head">
          <span class="prop-row-label"><span class="prop-dot unsafe"></span>Tidak Aman (0)</span>
          <span class="mono">${data.unsafe_count.toLocaleString("id-ID")} (${unsafePct}%)</span>
        </div>
        <div class="prop-bar-track"><div class="prop-bar-fill unsafe" style="width: ${unsafePct}%"></div></div>
      </div>
    `;

    renderBatchPreviewTable();
    requestAnimationFrame(() => renderBatchCharts(data));
  }

  function renderBatchPreviewTable() {
    if (!state.batchResult) return;
    const cols = ["row_index", ...state.batchResult.preview_columns];
    const rows = state.batchResult.preview.filter((r) => {
      if (state.batchFilter === "all") return true;
      return String(r.predicted_is_safe) === state.batchFilter;
    });

    const thead = document.querySelector("#batchPreviewTable thead");
    const tbody = document.querySelector("#batchPreviewTable tbody");

    thead.innerHTML = `<tr>${cols.map((c) => `<th>${c === "row_index" ? "#" : c}</th>`).join("")}</tr>`;
    tbody.innerHTML = rows
      .map(
        (row) => `
        <tr>
          ${cols
            .map((c) => {
              if (c === "predicted_label") {
                const cls = row.predicted_is_safe === 1 ? "safe" : "unsafe";
                return `<td><span class="status-badge ${cls}">${row[c]}</span></td>`;
              }
              return `<td class="mono">${row[c] ?? "—"}</td>`;
            })
            .join("")}
        </tr>
      `
      )
      .join("");
  }

  function triggerDownload(content, filename, mimeType) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  // =========================================================================
  // EXPERIMENTS VIEW
  // =========================================================================
  function renderExperimentsStatic() {
    const exps = state.metadata.experiments;
    const bestName = state.metadata.best_model.name;
    const tbody = document.querySelector("#experimentsTable tbody");
    const cmSelector = document.getElementById("cmModelSelector");

    const bestIdx = exps.findIndex((e) => e.name === bestName);
    state.selectedCmIndex = bestIdx >= 0 ? bestIdx : 0;

    tbody.innerHTML = exps
      .map((e, idx) => {
        const isBest = e.name === bestName;
        const regText = `${e.use_bn ? "BN" : "No BN"} / DO ${e.dropout}`;
        return `
          <tr data-exp-idx="${idx}" class="${idx === state.selectedCmIndex ? "selected-row" : ""}">
            <td><strong>${e.name}</strong>${isBest ? '<span class="best-badge">Terbaik</span>' : ""}</td>
            <td class="mono">${e.hidden_units.join("-")}</td>
            <td>${regText}</td>
            <td class="num">${e.learning_rate}</td>
            <td class="num">${e.epochs_ran}/${e.max_epochs}</td>
            <td class="num">${e.batch_size}</td>
            <td class="num">${(e.metrics.accuracy * 100).toFixed(2)}%</td>
            <td class="num">${(e.metrics.precision * 100).toFixed(2)}%</td>
            <td class="num">${(e.metrics.recall * 100).toFixed(2)}%</td>
            <td class="num"><strong>${(e.metrics.f1_score * 100).toFixed(2)}%</strong></td>
            <td class="num">${e.metrics.roc_auc.toFixed(4)}</td>
            <td class="num">${e.duration_sec}s</td>
          </tr>
        `;
      })
      .join("");

    cmSelector.innerHTML = exps
      .map(
        (e, idx) =>
          `<button class="pill-btn${idx === state.selectedCmIndex ? " active" : ""}" type="button" data-cm-idx="${idx}">${e.name}</button>`
      )
      .join("");

    const selectExp = (idx) => {
      state.selectedCmIndex = idx;
      tbody.querySelectorAll("tr").forEach((tr) => tr.classList.toggle("selected-row", Number(tr.dataset.expIdx) === idx));
      cmSelector.querySelectorAll(".pill-btn").forEach((b) => b.classList.toggle("active", Number(b.dataset.cmIdx) === idx));
      renderConfusionMatrixExplorer();
    };

    tbody.querySelectorAll("tr").forEach((tr) => {
      tr.addEventListener("click", () => selectExp(Number(tr.dataset.expIdx)));
    });
    cmSelector.querySelectorAll(".pill-btn").forEach((btn) => {
      btn.addEventListener("click", () => selectExp(Number(btn.dataset.cmIdx)));
    });

    renderConfusionMatrixExplorer();
  }

  function renderConfusionMatrixExplorer() {
    const exp = state.metadata.experiments[state.selectedCmIndex];
    const [[tn, fp], [fn, tp]] = exp.confusion_matrix;
    const total = tn + fp + fn + tp;
    const specificity = tn / (tn + fp);

    document.getElementById("cmMatrixDisplay").innerHTML = `
      <div class="cm-grid">
        <div></div>
        <div class="cm-axis-head">Pred: Tidak Aman (0)</div>
        <div class="cm-axis-head">Pred: Aman (1)</div>

        <div class="cm-axis-side">Aktual:<br>Tidak Aman (0)</div>
        <div class="cm-cell cm-diag">
          <div class="cm-cell-tag">True Negative (TN)</div>
          <div class="cm-cell-val">${tn}</div>
          <div class="cm-cell-pct">${((tn / total) * 100).toFixed(1)}%</div>
        </div>
        <div class="cm-cell cm-off">
          <div class="cm-cell-tag">False Positive (FP)</div>
          <div class="cm-cell-val">${fp}</div>
          <div class="cm-cell-pct">${((fp / total) * 100).toFixed(1)}%</div>
        </div>

        <div class="cm-axis-side">Aktual:<br>Aman (1)</div>
        <div class="cm-cell cm-off">
          <div class="cm-cell-tag">False Negative (FN)</div>
          <div class="cm-cell-val">${fn}</div>
          <div class="cm-cell-pct">${((fn / total) * 100).toFixed(1)}%</div>
        </div>
        <div class="cm-cell cm-diag">
          <div class="cm-cell-tag">True Positive (TP)</div>
          <div class="cm-cell-val">${tp}</div>
          <div class="cm-cell-pct">${((tp / total) * 100).toFixed(1)}%</div>
        </div>
      </div>
    `;

    document.getElementById("cmDetailsDisplay").innerHTML = `
      <div class="spec-box"><span>Accuracy</span><strong class="mono">${(exp.metrics.accuracy * 100).toFixed(2)}%</strong></div>
      <div class="spec-box"><span>F1-Score (Aman)</span><strong class="mono">${(exp.metrics.f1_score * 100).toFixed(2)}%</strong></div>
      <div class="spec-box"><span>Precision (Aman)</span><strong class="mono">${(exp.metrics.precision * 100).toFixed(2)}%</strong></div>
      <div class="spec-box"><span>Recall / Sensitivity</span><strong class="mono">${(exp.metrics.recall * 100).toFixed(2)}%</strong></div>
      <div class="spec-box"><span>Specificity (Kelas 0)</span><strong class="mono">${(specificity * 100).toFixed(2)}%</strong></div>
      <div class="spec-box"><span>ROC-AUC / Best Val Loss</span><strong class="mono">${exp.metrics.roc_auc.toFixed(4)} / ${exp.best_val_loss}</strong></div>
    `;
  }

  function renderExperimentsCharts() {
    renderExperimentsMetricsChart();
    renderExperimentsRocChart();
  }

  function renderExperimentsMetricsChart() {
    const host = document.getElementById("experimentsMetricsChart");
    if (!host || !window.HydroCharts) return;
    const exps = state.metadata.experiments;

    window.HydroCharts.renderGroupedBarChart(host, {
      labels: ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
      height: 265,
      yMax: 1.05,
      series: exps.map((e, idx) => ({
        label: e.name,
        color: SERIES_COLORS[idx % SERIES_COLORS.length],
        data: [
          e.metrics.accuracy,
          e.metrics.precision,
          e.metrics.recall,
          e.metrics.f1_score,
          e.metrics.roc_auc,
        ],
      })),
    });
  }

  function renderExperimentsRocChart() {
    const host = document.getElementById("experimentsRocChart");
    if (!host || !window.HydroCharts) return;
    const exps = state.metadata.experiments;

    const series = exps.map((e, idx) => ({
      label: `${e.name} (AUC ${e.metrics.roc_auc.toFixed(4)})`,
      color: SERIES_COLORS[idx % SERIES_COLORS.length],
      width: 2.2,
      data: e.roc_curve.fpr.map((fpr, i) => ({ x: fpr, y: e.roc_curve.tpr[i] })),
    }));

    series.push({
      label: "Random Baseline (AUC 0.5000)",
      color: "#9BA5AA",
      dashed: true,
      width: 1.4,
      data: [
        { x: 0, y: 0 },
        { x: 1, y: 1 },
      ],
    });

    window.HydroCharts.renderLineChart(host, {
      xMode: "linear",
      xDomain: [0, 1],
      yDomain: [0, 1.02],
      height: 265,
      xTitle: "False Positive Rate (1 - Specificity)",
      yTitle: "True Positive Rate (Recall)",
      yFormat: (v) => Number(v).toFixed(2),
      series,
    });
  }

  function renderChartEmptyState(host, title, message, onRetry) {
    if (!host) return;
    host.innerHTML = `
      <div class="chart-empty-state">
        <strong>${title}</strong>
        <p>${message}</p>
        <button class="btn btn-outline btn-sm" type="button">Coba Muat Ulang</button>
      </div>
    `;
    const btn = host.querySelector("button");
    if (btn && onRetry) {
      btn.addEventListener("click", onRetry);
    }
  }

  async function loadThresholdAnalysis() {
    try {
      if (state.staticMode) {
        state.thresholdAnalysis = window.HydroClientBPNN.getThresholdAnalysis();
      } else {
        const res = await fetch("/api/threshold-analysis");
        if (!res.ok) {
          throw new Error(
            res.status === 404
              ? "Endpoint /api/threshold-analysis belum aktif. Restart server (python app.py) di terminal."
              : `Gagal memuat analisis threshold (HTTP ${res.status}).`
          );
        }
        state.thresholdAnalysis = await res.json();
      }
      syncThresholdAnalysisControls();
      renderThresholdAnalysis();
    } catch (err) {
      state.thresholdAnalysis = null;
      renderChartEmptyState(
        document.getElementById("thresholdCurveChart"),
        "Analisis Threshold Belum Termuat",
        err.message,
        loadThresholdAnalysis
      );
    }
  }

  function initThresholdAnalysis() {
    const slider = document.getElementById("expThresholdSlider");
    const applyBtn = document.getElementById("applyOptimalThresholdBtn");

    slider.addEventListener("input", () => {
      updateThresholdSimulatorReadout(Number(slider.value));
    });

    applyBtn.addEventListener("click", () => {
      const th = Number(slider.value).toFixed(2);
      const predSlider = document.getElementById("thresholdSlider");
      predSlider.value = th;
      document.getElementById("thresholdValue").textContent = th;
      switchView("predict");
      runSinglePrediction(false);
    });

    if (state.thresholdAnalysis) {
      syncThresholdAnalysisControls();
    } else {
      renderChartEmptyState(
        document.getElementById("thresholdCurveChart"),
        "Analisis Threshold Belum Termuat",
        "Restart server (python app.py) di terminal jika baru memperbarui kode, lalu klik Coba Muat Ulang.",
        loadThresholdAnalysis
      );
    }
  }

  function syncThresholdAnalysisControls() {
    const ta = state.thresholdAnalysis;
    if (!ta) return;
    const slider = document.getElementById("expThresholdSlider");
    const optBadge = document.getElementById("optimalThresholdBadge");
    optBadge.textContent = `Optimal F1: ${ta.optimal.threshold.toFixed(2)} (F1 ${(ta.optimal.f1_score * 100).toFixed(1)}%)`;
    slider.value = String(ta.optimal.threshold.toFixed(2));
    updateThresholdSimulatorReadout(ta.optimal.threshold);
  }

  function updateThresholdSimulatorReadout(thVal) {
    const ta = state.thresholdAnalysis;
    if (!ta || !ta.points.length) return;

    document.getElementById("expThresholdVal").textContent = Number(thVal).toFixed(2);
    let bestPt = ta.points[0];
    let minDiff = Math.abs(bestPt.threshold - thVal);
    for (const pt of ta.points) {
      const d = Math.abs(pt.threshold - thVal);
      if (d < minDiff) {
        minDiff = d;
        bestPt = pt;
      }
    }

    document.getElementById("expThresholdKpis").innerHTML = `
      <div class="spec-box"><span>Precision</span><strong class="mono">${(bestPt.precision * 100).toFixed(2)}%</strong></div>
      <div class="spec-box"><span>Recall</span><strong class="mono">${(bestPt.recall * 100).toFixed(2)}%</strong></div>
      <div class="spec-box"><span>F1-Score</span><strong class="mono">${(bestPt.f1_score * 100).toFixed(2)}%</strong></div>
      <div class="spec-box"><span>Accuracy</span><strong class="mono">${(bestPt.accuracy * 100).toFixed(2)}%</strong></div>
      <div class="spec-box"><span>FP (Lolos Bahaya)</span><strong class="mono text-unsafe">${bestPt.fp}</strong></div>
      <div class="spec-box"><span>FN (Terlewat Aman)</span><strong class="mono">${bestPt.fn}</strong></div>
    `;
  }

  function renderThresholdAnalysis() {
    const host = document.getElementById("thresholdCurveChart");
    const ta = state.thresholdAnalysis;
    if (!host || !ta || !window.HydroCharts) return;

    const pts = ta.points;
    window.HydroCharts.renderLineChart(host, {
      xMode: "linear",
      xDomain: [0.1, 0.9],
      yDomain: [0, 1.05],
      height: 270,
      smooth: true,
      xTitle: "Decision Threshold P(is_safe = 1)",
      yTitle: "Skor Metrik Evaluasi",
      xLabelPrefix: "Threshold = ",
      xFormat: (v) => v.toFixed(2),
      yFormat: (v) => `${Math.round(v * 100)}%`,
      yTooltipFormat: (v) => `${(v * 100).toFixed(2)}%`,
      verticalMarker: {
        x: ta.optimal.threshold,
        label: `Optimal ${ta.optimal.threshold.toFixed(2)}`,
        color: "#B4690E",
      },
      series: [
        {
          label: "F1-Score (Aman)",
          color: "#0F6B73",
          width: 2.5,
          data: pts.map((p) => ({ x: p.threshold, y: p.f1_score })),
        },
        {
          label: "Precision (Aman)",
          color: "#3B5B8C",
          width: 2.2,
          data: pts.map((p) => ({ x: p.threshold, y: p.precision })),
        },
        {
          label: "Recall (Sensitivity)",
          color: "#137A55",
          width: 2.2,
          data: pts.map((p) => ({ x: p.threshold, y: p.recall })),
        },
        {
          label: "Accuracy",
          color: "#C97A1B",
          dashed: true,
          width: 1.9,
          data: pts.map((p) => ({ x: p.threshold, y: p.accuracy })),
        },
      ],
    });
  }

  // =========================================================================
  // DATASET, REFERENCES & LIGHTBOX GALLERY
  // =========================================================================
  function renderDatasetView() {
    const ds = state.metadata.dataset;
    document.getElementById("preprocessingPipelineSteps").innerHTML = `
      <div class="pipe-step">
        <div class="pipe-step-num">01 · DATA MENTAH</div>
        <div class="pipe-step-val">${ds.raw_rows.toLocaleString("id-ID")}</div>
        <div class="pipe-step-desc">20 fitur numerik + label is_safe</div>
      </div>
      <div class="pipe-step">
        <div class="pipe-step-num">02 · DATA CLEANING</div>
        <div class="pipe-step-val">-${ds.dropped_num_error_rows + ds.dropped_negative_ammonia_rows}</div>
        <div class="pipe-step-desc">${ds.dropped_num_error_rows} baris #NUM! &amp; ${ds.dropped_negative_ammonia_rows} ammonia negatif</div>
      </div>
      <div class="pipe-step">
        <div class="pipe-step-num">03 · DATA BERSIH</div>
        <div class="pipe-step-val">${ds.clean_rows.toLocaleString("id-ID")}</div>
        <div class="pipe-step-desc">0 missing value · 0 duplikat</div>
      </div>
      <div class="pipe-step">
        <div class="pipe-step-num">04 · STRATIFIED SPLIT</div>
        <div class="pipe-step-val">70 / 15 / 15</div>
        <div class="pipe-step-desc">${ds.split.train} / ${ds.split.validation} / ${ds.split.test} baris</div>
      </div>
      <div class="pipe-step">
        <div class="pipe-step-num">05 · SCALING &amp; WEIGHT</div>
        <div class="pipe-step-val">1 : 7,78</div>
        <div class="pipe-step-desc">StandardScaler + Class Weight (0.56 vs 4.39)</div>
      </div>
    `;

    const searchInput = document.getElementById("featureSearchInput");
    const catFilter = document.getElementById("featureCategoryFilter");
    searchInput.addEventListener("input", renderFeatureRefTable);
    catFilter.addEventListener("change", renderFeatureRefTable);
    renderFeatureRefTable();

    initEdaInteractive();
    renderFiguresGallery();
  }

  async function loadEdaAnalytics() {
    try {
      if (state.staticMode) {
        state.eda = window.HydroClientBPNN.getEdaAnalytics();
      } else {
        const res = await fetch("/api/eda-analytics");
        if (!res.ok) {
          throw new Error(
            res.status === 404
              ? "Endpoint /api/eda-analytics belum aktif. Restart server (python app.py) di terminal."
              : `Gagal memuat data distribusi EDA (HTTP ${res.status}).`
          );
        }
        state.eda = await res.json();
      }
      renderEdaCharts();
    } catch (err) {
      state.eda = null;
      const msg = err.message || "Gagal memuat analitik dataset.";
      renderChartEmptyState(document.getElementById("edaDistChart"), "Distribusi Fitur Belum Termuat", msg, loadEdaAnalytics);
      renderChartEmptyState(document.getElementById("edaCorrChart"), "Korelasi Fitur Belum Termuat", msg, loadEdaAnalytics);
    }
  }

  function initEdaInteractive() {
    const select = document.getElementById("edaFeatureSelect");
    if (!select) return;

    select.innerHTML = state.metadata.features
      .map((f) => `<option value="${f.name}">${f.label} (${f.unit})</option>`)
      .join("");
    state.selectedEdaFeature = state.metadata.features[0]?.name || "aluminium";
    select.value = state.selectedEdaFeature;

    select.addEventListener("change", () => {
      state.selectedEdaFeature = select.value;
      renderEdaDistributionChart();
    });

    document.querySelectorAll("#edaCorrLimitGroup .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#edaCorrLimitGroup .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.corrLimit = Number(btn.dataset.corrLimit) || 10;
        renderEdaCorrelationChart();
      });
    });

    renderEdaCharts();
  }

  function renderEdaCharts() {
    if (!state.eda) {
      const msg = "Restart server (python app.py) di terminal jika baru memperbarui kode, lalu klik Coba Muat Ulang.";
      renderChartEmptyState(document.getElementById("edaDistChart"), "Distribusi Fitur Belum Termuat", msg, loadEdaAnalytics);
      renderChartEmptyState(document.getElementById("edaCorrChart"), "Korelasi Fitur Belum Termuat", msg, loadEdaAnalytics);
      return;
    }
    renderEdaDistributionChart();
    renderEdaCorrelationChart();
  }

  function renderEdaDistributionChart() {
    const eda = state.eda;
    const host = document.getElementById("edaDistChart");
    if (!eda || !host || !window.HydroCharts) return;

    const info = eda.feature_distributions[state.selectedEdaFeature];
    if (!info) return;

    document.getElementById("edaDistSubtitle").textContent =
      `${info.label} (${info.unit}) · Sumber: ${info.reference_source}`;
    document.getElementById("edaFeatureStats").innerHTML = `
      <div class="eda-stat-box"><span>Mean Aman (1)</span><strong class="mono text-safe">${info.safe_mean} ${info.unit}</strong></div>
      <div class="eda-stat-box"><span>Mean Tidak Aman (0)</span><strong class="mono text-unsafe">${info.unsafe_mean} ${info.unit}</strong></div>
      <div class="eda-stat-box"><span>Median Aman (1)</span><strong class="mono">${info.safe_median} ${info.unit}</strong></div>
      <div class="eda-stat-box"><span>Baku Mutu Ref</span><strong class="mono">${info.guideline} ${info.unit}</strong></div>
    `;

    window.HydroCharts.renderDualDistributionChart(host, {
      bins: info.bins,
      guideline: info.guideline,
      unit: info.unit,
      label: info.label,
      height: 255,
    });
  }

  function renderEdaCorrelationChart() {
    const eda = state.eda;
    const host = document.getElementById("edaCorrChart");
    if (!eda || !host || !window.HydroCharts) return;

    const items = eda.correlations.slice(0, state.corrLimit).map((c) => ({
      label: c.label,
      value: c.r,
    }));

    window.HydroCharts.renderDivergingBarChart(host, {
      items,
      minScale: 0.25,
      tickFormat: (v) => `${v > 0 ? "+" : ""}${v.toFixed(2)}`,
      valueFormat: (v) => `${v >= 0 ? "+" : ""}${v.toFixed(3)}`,
      tooltipLabel: "Korelasi Pearson (r)",
      tooltipValueFormat: (v) => `${v >= 0 ? "+" : ""}${v.toFixed(4)}`,
    });
  }

  function renderFeatureRefTable() {
    const query = document.getElementById("featureSearchInput").value.trim().toLowerCase();
    const cat = document.getElementById("featureCategoryFilter").value;
    const tbody = document.querySelector("#featureRefTable tbody");

    const rows = state.metadata.features.filter((f) => {
      const group = FEATURE_GROUPS[f.name] || "chemical";
      const matchCat = cat === "all" || group === cat;
      const matchQuery =
        !query ||
        f.name.toLowerCase().includes(query) ||
        f.label.toLowerCase().includes(query) ||
        f.reference_source.toLowerCase().includes(query);
      return matchCat && matchQuery;
    });

    tbody.innerHTML = rows
      .map((f) => {
        const group = FEATURE_GROUPS[f.name] || "chemical";
        return `
          <tr>
            <td class="mono">${f.name}</td>
            <td><strong>${f.label}</strong></td>
            <td>${GROUP_LABELS[group]}</td>
            <td class="num">${f.min}</td>
            <td class="num">${f.median}</td>
            <td class="num">${f.max}</td>
            <td class="num">${f.guideline} ${f.unit}</td>
            <td>${f.reference_source}</td>
          </tr>
        `;
      })
      .join("");
  }

  function renderFiguresGallery() {
    const gallery = document.getElementById("figuresGallery");
    const figs = state.metadata.figures || [];
    gallery.innerHTML = figs
      .map(
        (fig, idx) => `
        <button class="figure-card" type="button" data-fig-idx="${idx}">
          <img class="figure-thumb" src="${fig.url}" alt="${fig.title}" loading="lazy">
          <div class="figure-meta">
            <strong>${fig.title}</strong>
            <span>${fig.description}</span>
          </div>
        </button>
      `
      )
      .join("");

    gallery.querySelectorAll(".figure-card").forEach((card) => {
      card.addEventListener("click", () => openLightbox(Number(card.dataset.figIdx)));
    });

    document.getElementById("lightboxCloseBtn").addEventListener("click", closeLightbox);
    document.getElementById("lightboxBackdrop").addEventListener("click", closeLightbox);
    document.getElementById("lightboxPrevBtn").addEventListener("click", () => {
      const len = state.metadata.figures.length;
      openLightbox((state.lightboxIndex - 1 + len) % len);
    });
    document.getElementById("lightboxNextBtn").addEventListener("click", () => {
      const len = state.metadata.figures.length;
      openLightbox((state.lightboxIndex + 1) % len);
    });
  }

  function openLightbox(idx) {
    const figs = state.metadata.figures || [];
    if (!figs.length) return;
    state.lightboxIndex = idx;
    const fig = figs[idx];
    document.getElementById("lightboxImg").src = fig.url;
    document.getElementById("lightboxImg").alt = fig.title;
    document.getElementById("lightboxTitle").textContent = fig.title;
    document.getElementById("lightboxDesc").textContent = fig.description;
    document.getElementById("lightboxCounter").textContent = `${idx + 1} / ${figs.length}`;
    document.getElementById("lightboxModal").classList.remove("hidden");
  }

  function closeLightbox() {
    document.getElementById("lightboxModal").classList.add("hidden");
  }

  // =========================================================================
  // METHODOLOGY VIEW
  // =========================================================================
  function renderMethodologyView() {
    const best = state.metadata.best_model;
    const runtime = state.metadata.runtime;

    document.getElementById("verificationSummaryBox").innerHTML = `
      <div class="spec-box"><span>Engine Aktif Dashboard</span><strong class="mono">${runtime.engine}</strong></div>
      <div class="spec-box"><span>Selisih Max Portable vs Keras</span><strong class="mono">${Number(best.portable_max_abs_diff).toExponential(2)}</strong></div>
      <div class="spec-box"><span>Arsitektur Model Terbaik</span><strong class="mono">${best.architecture}</strong></div>
      <div class="spec-box"><span>Early Stopping Epoch</span><strong class="mono">${best.epochs_ran} epoch</strong></div>
    `;

    const tbody = document.querySelector("#layersTable tbody");
    tbody.innerHTML = runtime.layers
      .map(
        (layer) => `
        <tr>
          <td class="mono">${layer.name}</td>
          <td><strong>${layer.type}</strong></td>
          <td class="mono">${layer.output_shape}</td>
          <td class="mono">${layer.activation}</td>
          <td class="num">${layer.params.toLocaleString("id-ID")}</td>
        </tr>
      `
      )
      .join("");
  }

  // =========================================================================
  // TREATMENT ADVISOR (WHAT-IF & COUNTERFACTUAL)
  // =========================================================================
  function initTreatmentAdvisor() {
    state.treatment.sourceFeatures = { ...state.metadata.sample_presets.tidak_aman.features };

    const slider = document.getElementById("treatThresholdSlider");
    const valLabel = document.getElementById("treatThresholdVal");
    slider.addEventListener("input", () => {
      valLabel.textContent = Number(slider.value).toFixed(2);
    });

    document.getElementById("treatUnsafePresetBtn").addEventListener("click", () => {
      state.treatment.sourceFeatures = { ...state.metadata.sample_presets.tidak_aman.features };
      runTreatmentOptimization(false);
    });

    document.getElementById("treatFromSingleBtn").addEventListener("click", () => {
      state.treatment.sourceFeatures = { ...state.featureValues };
      runTreatmentOptimization(false);
    });

    document.getElementById("treatRandomCriticalBtn").addEventListener("click", async () => {
      try {
        let data;
        if (state.staticMode) {
          data = window.HydroClientBPNN.getTelemetryStream(10, "critical", 0.5);
        } else {
          const res = await fetch("/api/telemetry-stream?count=10&scenario=critical&threshold=0.5");
          data = await res.json();
          if (!res.ok) throw new Error(data.detail || "Gagal mengambil sampel kritis.");
        }
        if (!data.readings?.length) throw new Error("Gagal mengambil sampel kritis.");
        const pick = data.readings[0];
        state.treatment.sourceFeatures = { ...pick.features };
        showToast(`Memuat sampel kritis #${pick.dataset_row} dari dataset.`);
        runTreatmentOptimization(false);
      } catch (err) {
        showToast(err.message, true);
      }
    });

    document.getElementById("runTreatmentBtn").addEventListener("click", () => runTreatmentOptimization(false));

    document.getElementById("applyTreatmentToPredictBtn").addEventListener("click", () => {
      const target = state.treatment.whatIfFeatures || state.treatment.result?.recommended_features;
      if (!target) return;
      state.metadata.features.forEach((f) => {
        const val = target[f.name] ?? 0;
        state.featureValues[f.name] = val;
        const card = document.querySelector(`#featureInputsGrid .feature-field[data-feature="${f.name}"]`);
        if (card) {
          card.querySelector(".feature-range").value = String(Math.min(f.max, val));
          card.querySelector(".feature-num").value = String(val);
          const exceeded = f.guideline === 0 ? val > 0 : val > f.guideline;
          card.classList.toggle("exceeded", exceeded);
        }
      });
      // Pindah ke tab Prediksi Sampel Tunggal agar perubahan langsung terlihat
      state.predictMode = "single";
      document.querySelectorAll("[data-predict-mode]").forEach((b) => {
        b.classList.toggle("active", b.dataset.predictMode === "single");
      });
      document.getElementById("predictSinglePanel").classList.add("active");
      document.getElementById("predictBatchPanel").classList.remove("active");
      switchView("predict");
      runSinglePrediction(false);
    });
  }

  async function runTreatmentOptimization(silent = false) {
    if (!state.treatment.sourceFeatures) {
      state.treatment.sourceFeatures = { ...state.metadata.sample_presets.tidak_aman.features };
    }
    const threshold = Number(document.getElementById("treatThresholdSlider").value);
    const maxChanges = Number(document.getElementById("treatMaxChangesSelect").value);
    const btn = document.getElementById("runTreatmentBtn");
    btn.disabled = true;

    try {
      let data;
      if (state.staticMode) {
        data = window.HydroClientBPNN.recommendTreatment(state.treatment.sourceFeatures, threshold, maxChanges);
      } else {
        const res = await fetch("/api/recommend-treatment", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            features: state.treatment.sourceFeatures,
            threshold,
            max_changes: maxChanges,
          }),
        });
        data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Gagal menghitung rekomendasi treatment.");
      }
      state.treatment.result = data;
      state.treatment.whatIfFeatures = { ...data.recommended_features };
      renderTreatmentResult(data);
      if (!silent) {
        showToast(
          data.reached_safe
            ? `Solusi ditemukan (${data.steps.length} tahap): ${(data.final_prob * 100).toFixed(1)}% Aman`
            : `Probabilitas naik ke ${(data.final_prob * 100).toFixed(1)}%`
        );
      }
    } catch (err) {
      showToast(err.message, true);
    } finally {
      btn.disabled = false;
    }
  }

  function renderTreatmentTrajectory(data) {
    const host = document.getElementById("treatmentTrajectoryChart");
    if (!host || !window.HydroCharts) return;
    window.HydroCharts.renderTrajectoryStepChart(host, {
      trajectory: data.trajectory,
      threshold: data.threshold,
      height: 265,
    });
  }

  function renderTreatmentResult(data) {
    document.getElementById("treatInitialProb").textContent = `${(data.initial_prob * 100).toFixed(2)}%`;
    document.getElementById("treatFinalProb").textContent = `${(data.final_prob * 100).toFixed(2)}%`;
    document.getElementById("treatGainProb").textContent = `${data.prob_gain >= 0 ? "+" : ""}${(data.prob_gain * 100).toFixed(2)}%`;

    const statusEl = document.getElementById("treatStatusVal");
    statusEl.className = `kpi-value ${data.reached_safe ? "text-safe" : "text-unsafe"}`;
    statusEl.textContent = data.already_safe ? "Sudah Aman" : data.reached_safe ? "Berhasil Aman" : "Belum Mencapai Batas";
    document.getElementById("treatStepsCountFoot").textContent = data.already_safe
      ? "Tidak memerlukan intervensi"
      : `${data.steps.length} intervensi parameter direkomendasikan`;

    renderTreatmentTrajectory(data);

    const stepsBox = document.getElementById("treatmentStepsList");
    if (data.already_safe) {
      stepsBox.innerHTML = `<p class="empty-note text-safe">Sampel ini sudah memenuhi threshold kelayakan (${(data.threshold * 100).toFixed(0)}%). Tidak ada perubahan wajib.</p>`;
    } else if (!data.steps.length) {
      stepsBox.innerHTML = `<p class="empty-note">Tidak ditemukan perubahan tunggal yang signifikan. Naikkan Maks Perubahan atau coba sampel lain.</p>`;
    } else {
      stepsBox.innerHTML = data.steps
        .map(
          (st) => `
          <div class="treatment-step-card">
            <div class="treatment-step-top">
              <span class="treatment-step-title">Tahap ${st.step}: ${st.action_type} ${st.label}</span>
              <span class="treatment-step-delta">+${(st.delta_prob * 100).toFixed(1)}% -> ${(st.prob_after * 100).toFixed(1)}%</span>
            </div>
            <div class="treatment-step-change">${st.from_value} ${st.unit} → <strong>${st.to_value} ${st.unit}</strong> (Baku mutu: ${st.guideline} ${st.unit})</div>
            <div class="treatment-step-method">${st.treatment_method}</div>
          </div>
        `
        )
        .join("");
    }

    buildTreatmentWhatIfSliders(data);
  }

  function buildTreatmentWhatIfSliders(data) {
    const grid = document.getElementById("treatmentWhatIfGrid");
    const badge = document.getElementById("whatIfProbBadge");
    const rec = state.treatment.whatIfFeatures;

    badge.className = `status-badge ${data.final_prob >= data.threshold ? "safe" : "unsafe"}`;
    badge.textContent = `Probabilitas Live: ${(data.final_prob * 100).toFixed(2)}%`;

    const focusNames = data.steps.map((s) => s.name);
    ["aluminium", "cadmium", "arsenic", "chloramine", "viruses", "nitrates"].forEach((fallbackName) => {
      if (focusNames.length < 6 && !focusNames.includes(fallbackName)) {
        focusNames.push(fallbackName);
      }
    });

    const metaMap = Object.fromEntries(state.metadata.features.map((f) => [f.name, f]));
    grid.innerHTML = "";

    focusNames.slice(0, 6).forEach((name) => {
      const f = metaMap[name];
      if (!f) return;
      const curVal = rec[name] ?? f.median;
      const step = f.max <= 0.25 ? "0.001" : f.max <= 2 ? "0.01" : "0.05";

      const card = document.createElement("div");
      card.className = "feature-field";
      card.innerHTML = `
        <div class="feature-field-top">
          <span class="feature-field-name">${f.label}</span>
          <span class="feature-field-guide">Batas ${f.guideline} ${f.unit}</span>
        </div>
        <div class="feature-field-controls">
          <input class="feature-range" type="range" min="0" max="${f.max}" step="${step}" value="${curVal}">
          <input class="feature-num" type="number" min="0" step="${step}" value="${curVal}">
        </div>
      `;

      const rangeEl = card.querySelector(".feature-range");
      const numEl = card.querySelector(".feature-num");

      const onChange = (raw) => {
        const v = Math.max(0, Number(raw) || 0);
        state.treatment.whatIfFeatures[name] = v;
        rangeEl.value = String(Math.min(f.max, v));
        numEl.value = String(v);
        clearTimeout(state.treatment.debounceTimer);
        state.treatment.debounceTimer = setTimeout(updateWhatIfPrediction, 160);
      };

      rangeEl.addEventListener("input", () => onChange(rangeEl.value));
      numEl.addEventListener("input", () => onChange(numEl.value));
      grid.appendChild(card);
    });
  }

  async function updateWhatIfPrediction() {
    const threshold = Number(document.getElementById("treatThresholdSlider").value);
    const badge = document.getElementById("whatIfProbBadge");
    try {
      let d;
      if (state.staticMode) {
        d = window.HydroClientBPNN.predictSingle(state.treatment.whatIfFeatures, threshold);
      } else {
        const res = await fetch("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            features: state.treatment.whatIfFeatures,
            threshold,
          }),
        });
        d = await res.json();
        if (!res.ok) return;
      }
      const isSafe = d.prediction === 1;
      badge.className = `status-badge ${isSafe ? "safe" : "unsafe"}`;
      badge.textContent = `Probabilitas Live: ${(d.prob_safe * 100).toFixed(2)}% (${d.label})`;
    } catch (_) {
      // Abaikan gangguan sementara saat menggeser slider cepat
    }
  }

  // =========================================================================
  // LIVE TELEMETRY (SIMULASI MONITORING SENSOR REAL-TIME)
  // =========================================================================
  function initLiveTelemetry() {
    document.getElementById("telemetryToggleBtn").addEventListener("click", () => {
      if (state.telemetry.running) {
        pauseTelemetryStream();
      } else {
        startTelemetryStream();
      }
    });

    document.getElementById("telemetryResetBtn").addEventListener("click", resetTelemetryStream);
    document.getElementById("telemetryScenarioSelect").addEventListener("change", resetTelemetryStream);
    document.getElementById("telemetrySpeedSelect").addEventListener("change", () => {
      if (state.telemetry.running) {
        pauseTelemetryStream();
        startTelemetryStream();
      }
    });
  }

  async function fetchTelemetryBatch() {
    const scenario = document.getElementById("telemetryScenarioSelect").value;
    const threshold = Number(document.getElementById("thresholdSlider")?.value || 0.5);
    let data;
    if (state.staticMode) {
      data = window.HydroClientBPNN.getTelemetryStream(40, scenario, threshold);
    } else {
      const res = await fetch(`/api/telemetry-stream?count=40&scenario=${encodeURIComponent(scenario)}&threshold=${threshold}`);
      data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Gagal memuat aliran sensor telemetry.");
    }
    state.telemetry.queue = data.readings || [];
    state.telemetry.cursor = 0;
  }

  async function startTelemetryStream() {
    const tel = state.telemetry;
    if (tel.running || tel.loading) return;
    const toggleBtn = document.getElementById("telemetryToggleBtn");
    const toggleLabel = document.getElementById("telemetryToggleLabel");
    tel.loading = true;
    if (toggleBtn) toggleBtn.disabled = true;
    if (toggleLabel) toggleLabel.textContent = "Memuat...";
    try {
      if (initReadyPromise && !state.metadata) {
        await initReadyPromise;
      }
      if (state.staticMode && window.HydroClientBPNN && !window.HydroClientBPNN.isReady()) {
        await window.HydroClientBPNN.init("/data");
      }
      if (!tel.queue.length || tel.cursor >= tel.queue.length) {
        await fetchTelemetryBatch();
      }
      tel.running = true;
      updateTelemetryControlsUI();
      if (!tel.windowReadings.length) {
        await stepTelemetryTick();
      }
      const speedMs = Number(document.getElementById("telemetrySpeedSelect").value) || 1100;
      tel.timerId = setInterval(stepTelemetryTick, speedMs);
    } catch (err) {
      showToast(err.message, true);
    } finally {
      tel.loading = false;
      if (toggleBtn) toggleBtn.disabled = false;
      updateTelemetryControlsUI();
    }
  }

  function pauseTelemetryStream() {
    const tel = state.telemetry;
    tel.running = false;
    if (tel.timerId) {
      clearInterval(tel.timerId);
      tel.timerId = null;
    }
    updateTelemetryControlsUI();
  }

  async function resetTelemetryStream() {
    const wasRunning = state.telemetry.running;
    pauseTelemetryStream();
    state.telemetry.queue = [];
    state.telemetry.cursor = 0;
    state.telemetry.windowReadings = [];
    state.telemetry.alerts = [];
    state.telemetry.tickCounter = 0;
    state.telemetry.alertTotal = 0;
    renderTelemetryView(true);
    if (wasRunning) {
      await startTelemetryStream();
    }
  }

  function updateTelemetryControlsUI() {
    const tel = state.telemetry;
    document.getElementById("telemetryToggleLabel").textContent = tel.running ? "Jeda Monitoring" : "Mulai Monitoring";
    document.getElementById("telemetryLiveDot").classList.toggle("running", tel.running);
    const badge = document.getElementById("telemetryStatusBadge");
    badge.className = `status-badge ${tel.running ? "safe" : "neutral"}`;
    badge.textContent = tel.running ? "Monitoring Aktif" : "Siaga (Dijeda)";
  }

  async function stepTelemetryTick() {
    const tel = state.telemetry;
    if (!tel.running) return;
    if (tel.cursor >= tel.queue.length) {
      try {
        await fetchTelemetryBatch();
      } catch (err) {
        pauseTelemetryStream();
        showToast(err.message, true);
        return;
      }
    }

    const next = tel.queue[tel.cursor];
    tel.cursor += 1;
    if (!next) return;

    tel.tickCounter += 1;
    const item = { ...next, tickNum: tel.tickCounter };
    tel.windowReadings.push(item);
    if (tel.windowReadings.length > 25) {
      tel.windowReadings.shift();
    }

    if (item.prediction === 0) {
      tel.alertTotal += 1;
      tel.alerts.unshift(item);
      if (tel.alerts.length > 12) {
        tel.alerts.pop();
      }
    }

    renderTelemetryView(false);
  }

  function renderTelemetryView(animateLine = false) {
    const tel = state.telemetry;
    const latest = tel.windowReadings[tel.windowReadings.length - 1] || null;
    const threshold = Number(document.getElementById("thresholdSlider")?.value || 0.5);

    if (!latest) {
      document.getElementById("telemetryLiveState").textContent = "Siaga";
      document.getElementById("telemetryLiveState").className = "kpi-value";
      document.getElementById("telemetryLatestRow").textContent = "Klik Mulai Monitoring untuk memulai aliran sensor";
      document.getElementById("telemetryLatestProb").textContent = "—";
      document.getElementById("telemetryWindowAvg").textContent = "—";
      document.getElementById("telemetryAlertCount").textContent = "0";
      document.getElementById("telemetrySensorsGrid").innerHTML = `<p class="empty-note">Klik Mulai Monitoring untuk melihat pembacaan sensor.</p>`;
      document.getElementById("telemetryAlertLog").innerHTML = `<p class="empty-note">Belum ada insiden kontaminasi tercatat.</p>`;
    } else {
      const isSafe = latest.prediction === 1;
      const stateEl = document.getElementById("telemetryLiveState");
      stateEl.className = `kpi-value ${isSafe ? "text-safe" : "text-unsafe"}`;
      stateEl.textContent = isSafe ? "NORMAL (AMAN)" : "BAHAYA (TIDAK AMAN)";
      document.getElementById("telemetryLatestRow").textContent = `Tick #${latest.tickNum} · Baris Dataset #${latest.dataset_row}`;
      document.getElementById("telemetryLatestProb").textContent = `${(latest.prob_safe * 100).toFixed(1)}%`;

      const avgProb = tel.windowReadings.reduce((s, r) => s + r.prob_safe, 0) / tel.windowReadings.length;
      document.getElementById("telemetryWindowAvg").textContent = `${(avgProb * 100).toFixed(1)}%`;
      document.getElementById("telemetryAlertCount").textContent = String(tel.alertTotal);

      document.getElementById("telemetrySensorsGrid").innerHTML = latest.key_sensors
        .map(
          (s) => `
          <div class="sensor-card${s.exceeded ? " exceeded" : ""}">
            <div class="sensor-card-head">
              <strong>${s.label}</strong>
              <span>${s.exceeded ? "Melebihi Batas" : "Normal"}</span>
            </div>
            <div class="sensor-card-val">${s.value} <small style="font-size:11px;font-weight:500">${s.unit}</small></div>
            <div class="sensor-card-guide">Baku Mutu: ${s.guideline} ${s.unit}</div>
          </div>
        `
        )
        .join("");

      const alertBox = document.getElementById("telemetryAlertLog");
      if (!tel.alerts.length) {
        alertBox.innerHTML = `<p class="empty-note text-safe">Aliran air stabil, belum ada alarm kontaminasi.</p>`;
      } else {
        alertBox.innerHTML = tel.alerts
          .map((al, idx) => {
            const topEx = al.top_exceedances?.[0];
            const desc = topEx
              ? `${topEx.label}: ${topEx.value} ${topEx.unit} (batas ${topEx.guideline})`
              : `${al.exceed_count} parameter melampaui batas`;
            return `
              <div class="alert-log-item">
                <div class="alert-log-info">
                  <strong>Tick #${al.tickNum} — P(Aman) ${(al.prob_safe * 100).toFixed(1)}%</strong>
                  <span>Baris #${al.dataset_row} · ${desc}</span>
                </div>
                <button class="btn btn-outline btn-sm" type="button" data-alert-treat-idx="${idx}">Optimasi</button>
              </div>
            `;
          })
          .join("");

        alertBox.querySelectorAll("[data-alert-treat-idx]").forEach((btn) => {
          btn.addEventListener("click", () => {
            const al = tel.alerts[Number(btn.dataset.alertTreatIdx)];
            if (!al) return;
            pauseTelemetryStream();
            state.treatment.sourceFeatures = { ...al.features };
            switchView("treatment");
            runTreatmentOptimization(false);
          });
        });
      }
    }

    const host = document.getElementById("telemetryLineChart");
    if (host && window.HydroCharts) {
      window.HydroCharts.renderTelemetryLineChart(host, {
        readings: tel.windowReadings,
        threshold,
        height: 265,
        animate: animateLine,
      });
    }
  }

  // =========================================================================
  // BOOTSTRAP
  // =========================================================================
  async function init() {
    initReadyPromise = new Promise((resolve) => {
      resolveInitReady = resolve;
    });
    initSidebarAndNav();
    initLiveTelemetry();

    try {
      let hasApi = false;
      try {
        const healthRes = await fetch("/api/health");
        if (healthRes.ok) {
          const hJson = await healthRes.json();
          hasApi = Boolean(hJson && hJson.status === "ok");
        }
      } catch (_) {
        hasApi = false;
      }

      if (hasApi) {
        state.staticMode = false;
        const metaRes = await fetch("/api/metadata");
        if (!metaRes.ok) {
          throw new Error("Gagal memuat metadata model dari server.");
        }
        state.metadata = await metaRes.json();
      } else {
        state.staticMode = true;
        if (!window.HydroClientBPNN) {
          throw new Error("Engine browser BPNN (bpnn-client.js) tidak ditemukan.");
        }
        await window.HydroClientBPNN.init("/data");
        state.metadata = window.HydroClientBPNN.getMetadata();
        state.eda = window.HydroClientBPNN.getEdaAnalytics();
        state.thresholdAnalysis = window.HydroClientBPNN.getThresholdAnalysis();
      }

      const engineRaw = state.metadata.runtime.engine;
      const engineName =
        engineRaw === "keras"
          ? "Keras (.keras)"
          : engineRaw === "portable_numpy"
            ? "Portable NumPy"
            : engineRaw;
      document.getElementById("sidebarBestModelName").textContent = state.metadata.best_model.name;
      document.getElementById("sidebarEngineText").textContent = `Engine: ${engineName}`;
      document.getElementById("engineBadgeLabel").textContent = `BPNN · ${engineName}`;

      renderOverviewStatic();
      renderOverviewCharts();
      initPredictView();
      initTreatmentAdvisor();
      renderExperimentsStatic();
      initThresholdAnalysis();
      renderDatasetView();
      renderMethodologyView();

      if (!state.staticMode) {
        loadEdaAnalytics();
        loadThresholdAnalysis();
      }
    } catch (err) {
      showToast(err.message || "Gagal menginisialisasi dashboard.", true);
    } finally {
      if (resolveInitReady) {
        resolveInitReady();
      }
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
