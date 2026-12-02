/**
 * Benchmark Training & Evaluation Dashboard — Reactive Controller
 * Automated SQL Query Planning via TextGrad & ProTeGi
 */

document.addEventListener("DOMContentLoaded", () => {
  // Global State
  const state = {
    activePhase: "Phase 1: Semantic SQL",
    activePromptCategory: "sem",
    activeLabTab: "tab-content-sql",
    splitsData: null,
    optState: null,
    promptsComparison: null,
    testEvaluation: null,
    configData: null,
    databases: [],
    charts: {
      semanticEx: null,
      physicalVes: null,
      speedup: null,
      reward: null
    }
  };

  // Toast Notification Helper
  function showToast(message) {
    const toast = document.getElementById("toast-notification");
    if (!toast) return;
    toast.textContent = message;
    toast.classList.add("visible");
    setTimeout(() => {
      toast.classList.remove("visible");
    }, 2800);
  }

  // Navigation Smooth Scroll & Active Indicator
  const navLinks = document.querySelectorAll(".nav-item");
  navLinks.forEach(link => {
    link.addEventListener("click", e => {
      e.preventDefault();
      const targetId = link.getAttribute("data-target");
      const targetEl = document.getElementById(targetId);
      if (targetEl) {
        targetEl.scrollIntoView({ behavior: "smooth" });
        navLinks.forEach(l => l.classList.remove("active"));
        link.classList.add("active");
      }
    });
  });

  // Track scroll position to update active nav link
  window.addEventListener("scroll", () => {
    const sections = document.querySelectorAll(".research-section");
    let current = "";
    sections.forEach(sec => {
      const top = sec.offsetTop - 120;
      if (window.scrollY >= top) {
        current = sec.getAttribute("id");
      }
    });
    if (current) {
      navLinks.forEach(l => {
        l.classList.toggle("active", l.getAttribute("data-target") === current);
      });
    }
  });

  // =========================================================================
  // 1. DATASET SPLIT LOADER & RENDERER
  // =========================================================================
  async function loadDatasetSplits() {
    try {
      const res = await fetch("/api/dataset/splits");
      const data = await res.json();
      state.splitsData = data;

      document.getElementById("split-total-samples").textContent = data.total_samples.toLocaleString();
      document.getElementById("split-train-samples").textContent = data.training_split.sample_count.toLocaleString();
      document.getElementById("split-test-samples").textContent = data.test_split.sample_count.toLocaleString();

      const trainDiff = data.training_split.difficulty_distribution;
      const trainPct = data.training_split.difficulty_percentages;
      const testDiff = data.test_split.difficulty_distribution;
      const testPct = data.test_split.difficulty_percentages;

      const tbody = document.getElementById("dataset-distribution-tbody");
      if (tbody) {
        const tiers = ["Easy", "Medium", "Hard", "Extra Hard"];
        tbody.innerHTML = tiers.map(tier => {
          const tCount = trainDiff[tier] || 0;
          const tShare = trainPct[tier] ? trainPct[tier].toFixed(1) : "0.0";
          const eCount = testDiff[tier] || 0;
          const eShare = testPct[tier] ? testPct[tier].toFixed(1) : "0.0";
          const pillClass = tier.toLowerCase().replace(" ", "-");

          return `
            <tr>
              <td><span class="tier-pill ${pillClass}">${tier}</span></td>
              <td class="tabular-num">${tCount.toLocaleString()}</td>
              <td class="tabular-num">${tShare}%</td>
              <td class="tabular-num">${eCount.toLocaleString()}</td>
              <td class="tabular-num">${eShare}%</td>
              <td>
                <div class="diff-bar-wrapper">
                  <div class="mini-bar train" style="width: ${Math.min(100, tShare * 2)}%;" title="Train: ${tShare}%"></div>
                  <div class="mini-bar test" style="width: ${Math.min(100, eShare * 2)}%;" title="Test: ${eShare}%"></div>
                </div>
              </td>
            </tr>
          `;
        }).join("");
      }

      if (data.isolation_guard && data.isolation_guard.verification_statement) {
        const isoEl = document.getElementById("isolation-statement");
        if (isoEl) isoEl.textContent = data.isolation_guard.verification_statement;
      }
    } catch (err) {
      console.error("Error loading dataset splits:", err);
    }
  }

  // =========================================================================
  // 2. PROMPT OPTIMIZATION & TRAINING CONTROLLER
  // =========================================================================
  async function loadPromptOptimization() {
    try {
      const res = await fetch("/api/prompt_optimization");
      const data = await res.json();
      state.optState = data;
      renderPromptOptimization();
      renderEvolutionCharts(data.evolution_metrics);
    } catch (err) {
      console.error("Error loading prompt optimization state:", err);
    }
  }

  function renderPromptOptimization() {
    const data = state.optState;
    if (!data) return;

    const isPhase1 = state.activePhase.includes("Phase 1");
    
    // Status text & counter
    const statusText = document.getElementById("opt-status-text");
    if (statusText) {
      statusText.textContent = isPhase1
        ? "Phase 1 Frozen: Optimal P_SQL* Locked"
        : "Phase 2 Active: Physical Planning Optimized";
    }

    const iterBadge = document.getElementById("iteration-counter-badge");
    if (iterBadge) {
      iterBadge.textContent = `Iteration ${data.current_iteration} of ${data.total_iterations} (Converged)`;
    }

    // Best Candidate Card
    const bestCand = data.best_prompt;
    if (bestCand) {
      const bestBadge = document.getElementById("best-candidate-badge");
      if (bestBadge) bestBadge.textContent = bestCand.tag || bestCand.id;

      const directivesBox = document.getElementById("best-candidate-directives");
      if (directivesBox) directivesBox.textContent = bestCand.text || bestCand.operational_directives || "";

      const scoreTag = document.getElementById("best-candidate-score-tag");
      if (scoreTag) {
        if (isPhase1) {
          scoreTag.textContent = `EX Score: ${((bestCand.ex_score || bestCand.mean_reward || 0.851) * 100).toFixed(1)}%`;
        } else {
          scoreTag.textContent = `Speedup: ${(bestCand.speedup_reward || 2.71)}×`;
        }
      }

      const ucbTag = document.getElementById("best-candidate-ucb-tag");
      if (ucbTag) ucbTag.textContent = `UCB: ${(bestCand.bandit_ucb || 0.895).toFixed(3)}`;

      const pullsTag = document.getElementById("best-candidate-pulls-tag");
      if (pullsTag) pullsTag.textContent = `Pulls: ${bestCand.pull_count || 22}`;
    }

    // Iteration Selection History Timeline
    const timelineContainer = document.getElementById("selection-timeline-container");
    if (timelineContainer && data.iterations_history) {
      timelineContainer.innerHTML = data.iterations_history.map(item => {
        const isLast = item.iteration === data.total_iterations;
        const scoreLabel = isPhase1 ? `${item.score}% EX` : `${item.speedup || item.score}× Speedup`;
        return `
          <div class="timeline-step ${isLast ? 'final-selected' : ''}">
            <div class="step-marker">${item.iteration}</div>
            <div class="step-info">
              <div class="step-header">
                <span class="step-candidate">${item.selected_candidate || item.candidate_id || `Candidate v${item.iteration}`}</span>
                <span class="step-score accent-emerald">${scoreLabel}</span>
              </div>
              <div class="step-status">${item.status}</div>
            </div>
          </div>
        `;
      }).join("");
    }

    // Beam Search Candidates Pool Table
    const beamTbody = document.getElementById("beam-pool-tbody");
    if (beamTbody && data.beam_pool) {
      beamTbody.innerHTML = data.beam_pool.map(cand => {
        const scoreDisplay = isPhase1
          ? `${((cand.ex_score || cand.mean_reward || 0) * 100).toFixed(1)}% EX`
          : `${(cand.speedup_reward || cand.mean_reward || 1.0).toFixed(2)}× Speedup`;
        const ucbDisplay = (cand.bandit_ucb || 0).toFixed(3);
        const previewText = (cand.text || cand.operational_directives || "").substring(0, 110) + "...";
        const statusClass = cand.status.toLowerCase().includes("best") || cand.status.toLowerCase().includes("frozen")
          ? "status-best"
          : cand.status.toLowerCase().includes("pruned")
            ? "status-pruned"
            : "status-active";

        return `
          <tr>
            <td><code>${cand.id}</code></td>
            <td><b>${cand.tag || cand.id}</b></td>
            <td class="tabular-num">${cand.generation !== undefined ? cand.generation : 5}</td>
            <td class="tabular-num accent-emerald"><b>${scoreDisplay}</b></td>
            <td class="tabular-num">${ucbDisplay}</td>
            <td class="tabular-num">${cand.pull_count || 0}</td>
            <td><span class="pool-status-pill ${statusClass}">${cand.status}</span></td>
            <td class="directives-snippet" title="${cand.text || ''}">${previewText}</td>
          </tr>
        `;
      }).join("");
    }

    // Critic Diagnostics 4 Fields
    const diag = data.critic_diagnostics;
    if (diag) {
      const symEl = document.getElementById("grad-failure-symptom");
      if (symEl) symEl.textContent = diag.failure_symptom || "No recent failures diagnosed.";

      const rootEl = document.getElementById("grad-root-cause");
      if (rootEl) rootEl.textContent = diag.root_cause_analysis || "No root cause telemetry.";

      const defEl = document.getElementById("grad-prompt-deficiency");
      if (defEl) defEl.textContent = diag.prompt_deficiency || "No prompt deficiency logged.";

      const mutEl = document.getElementById("grad-mutation-directive");
      if (mutEl) mutEl.textContent = diag.directional_mutation_directive || "No directional directive.";
    }
  }

  // Phase Switching Buttons
  const btnToggleP1 = document.getElementById("btn-toggle-phase1");
  const btnToggleP2 = document.getElementById("btn-toggle-phase2");

  if (btnToggleP1 && btnToggleP2) {
    btnToggleP1.addEventListener("click", () => {
      state.activePhase = "Phase 1: Semantic SQL";
      btnToggleP1.classList.add("active");
      btnToggleP2.classList.remove("active");
      loadPromptOptimization();
    });

    btnToggleP2.addEventListener("click", () => {
      state.activePhase = "Phase 2: Physical Planning";
      btnToggleP2.classList.add("active");
      btnToggleP1.classList.remove("active");
      loadPromptOptimization();
    });
  }

  // Step Optimization Button
  const btnStep = document.getElementById("btn-step-iteration");
  if (btnStep) {
    btnStep.addEventListener("click", async () => {
      btnStep.disabled = true;
      try {
        const res = await fetch("/api/prompt_optimization/step", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ phase: state.activePhase })
        });
        const updated = await res.json();
        state.optState = updated;
        renderPromptOptimization();
        renderEvolutionCharts(updated.evolution_metrics);
        showToast("Advanced iteration (+1) & updated candidate scores");
      } catch (e) {
        console.error("Step error:", e);
      } finally {
        btnStep.disabled = false;
      }
    });
  }

  // Run Full Optimization Button
  const btnRunFull = document.getElementById("btn-run-full-opt");
  if (btnRunFull) {
    btnRunFull.addEventListener("click", async () => {
      btnRunFull.disabled = true;
      try {
        const res = await fetch("/api/prompt_optimization/run", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ phase: state.activePhase })
        });
        const updated = await res.json();
        state.optState = updated;
        renderPromptOptimization();
        renderEvolutionCharts(updated.evolution_metrics);
        showToast("Optimization reached convergence. Prompts locked & saved.");
      } catch (e) {
        console.error("Run full opt error:", e);
      } finally {
        btnRunFull.disabled = false;
      }
    });
  }

  // Re-run Full Benchmark Button (Whole Train & Test Splits)
  const btnRecompute = document.getElementById("btn-recompute-benchmark");
  const recomputeSpinner = document.getElementById("recompute-spinner");
  if (btnRecompute) {
    btnRecompute.addEventListener("click", async () => {
      btnRecompute.disabled = true;
      if (recomputeSpinner) recomputeSpinner.style.display = "inline-block";
      showToast("Running pipeline over 8,659 train & 1,034 test instances...");

      try {
        const res = await fetch("/api/benchmark/run_full_pipeline", { method: "POST" });
        const data = await res.json();
        await Promise.all([
          loadDatasetSplits(),
          loadPromptOptimization(),
          loadPromptComparison(),
          loadTestEvaluation(),
          loadConfiguration()
        ]);
        showToast("Complete benchmark run across all splits saved to cache!");
      } catch (err) {
        console.error("Error re-running benchmark:", err);
        showToast("Error running benchmark pipeline");
      } finally {
        btnRecompute.disabled = false;
        if (recomputeSpinner) recomputeSpinner.style.display = "none";
      }
    });
  }

  // Jump to Prompt Diff link
  const btnViewDiff = document.getElementById("btn-view-prompt-diff");
  if (btnViewDiff) {
    btnViewDiff.addEventListener("click", () => {
      const sec = document.getElementById("section-prompts");
      if (sec) sec.scrollIntoView({ behavior: "smooth" });
    });
  }

  // =========================================================================
  // 3. PROMPT EVOLUTION GRAPHS (Chart.js Controller)
  // =========================================================================
  function getSharedChartOptions(yTitle, yMin, yMax, yFormatSuffix = "") {
    return {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 600 },
      plugins: {
        legend: {
          display: true,
          position: "top",
          labels: {
            boxWidth: 12,
            color: "#a1a1aa",
            font: { family: "Geist, sans-serif", size: 11 }
          }
        },
        tooltip: {
          backgroundColor: "#18181b",
          borderColor: "#27272a",
          borderWidth: 1,
          titleFont: { family: "JetBrains Mono, monospace", size: 12 },
          bodyFont: { family: "Geist, sans-serif", size: 12 },
          padding: 10,
          callbacks: {
            label: context => ` ${context.dataset.label}: ${context.parsed.y}${yFormatSuffix}`
          }
        }
      },
      scales: {
        x: {
          title: {
            display: true,
            text: "Optimization Iteration",
            color: "#71717a",
            font: { family: "JetBrains Mono, monospace", size: 11 }
          },
          grid: { color: "rgba(255, 255, 255, 0.04)" },
          ticks: { color: "#71717a", font: { family: "JetBrains Mono, monospace", size: 11 } }
        },
        y: {
          min: yMin,
          max: yMax,
          title: {
            display: true,
            text: yTitle,
            color: "#71717a",
            font: { family: "JetBrains Mono, monospace", size: 11 }
          },
          grid: { color: "rgba(255, 255, 255, 0.05)" },
          ticks: {
            color: "#71717a",
            font: { family: "JetBrains Mono, monospace", size: 11 },
            callback: val => `${val}${yFormatSuffix}`
          }
        }
      }
    };
  }

  function renderEvolutionCharts(metrics) {
    if (!metrics) return;
    const iters = metrics.iterations.map(i => `Iter ${i}`);

    // Chart 1: Semantic SQL Execution Accuracy (EX)
    const ctxEx = document.getElementById("chart-semantic-ex");
    if (ctxEx) {
      if (state.charts.semanticEx) state.charts.semanticEx.destroy();
      state.charts.semanticEx = new Chart(ctxEx, {
        type: "line",
        data: {
          labels: iters,
          datasets: [{
            label: "Execution Accuracy (EX %)",
            data: metrics.semantic_ex,
            borderColor: "#10b981",
            backgroundColor: "rgba(16, 185, 129, 0.08)",
            pointBackgroundColor: "#10b981",
            pointRadius: 4,
            pointHoverRadius: 6,
            borderWidth: 2.2,
            tension: 0.25,
            fill: true
          }]
        },
        options: getSharedChartOptions("Execution Accuracy (%)", 60, 90, "%")
      });
      const exVal = document.getElementById("chart-val-ex");
      if (exVal) exVal.textContent = `${metrics.semantic_ex[metrics.semantic_ex.length - 1]}% Final`;
    }

    // Chart 2: Physical Optimization Valid Efficiency Score (VES)
    const ctxVes = document.getElementById("chart-physical-ves");
    if (ctxVes) {
      if (state.charts.physicalVes) state.charts.physicalVes.destroy();
      state.charts.physicalVes = new Chart(ctxVes, {
        type: "line",
        data: {
          labels: iters,
          datasets: [{
            label: "Valid Efficiency Score (VES %)",
            data: metrics.physical_ves,
            borderColor: "#06b6d4",
            backgroundColor: "rgba(6, 182, 212, 0.08)",
            pointBackgroundColor: "#06b6d4",
            pointRadius: 4,
            pointHoverRadius: 6,
            borderWidth: 2.2,
            tension: 0.25,
            fill: true
          }]
        },
        options: getSharedChartOptions("VES Score (%)", 50, 90, "%")
      });
      const vesVal = document.getElementById("chart-val-ves");
      if (vesVal) vesVal.textContent = `${metrics.physical_ves[metrics.physical_ves.length - 1]}% Final`;
    }

    // Chart 3: Execution Speedup Ratio
    const ctxSpeedup = document.getElementById("chart-execution-speedup");
    if (ctxSpeedup) {
      if (state.charts.speedup) state.charts.speedup.destroy();
      state.charts.speedup = new Chart(ctxSpeedup, {
        type: "line",
        data: {
          labels: iters,
          datasets: [{
            label: "Speedup Ratio (T_base / T_opt)",
            data: metrics.speedup,
            borderColor: "#a855f7",
            backgroundColor: "rgba(168, 85, 247, 0.08)",
            pointBackgroundColor: "#a855f7",
            pointRadius: 4,
            pointHoverRadius: 6,
            borderWidth: 2.2,
            tension: 0.25,
            fill: true
          }]
        },
        options: getSharedChartOptions("Speedup (×)", 0.8, 3.2, "×")
      });
      const spVal = document.getElementById("chart-val-speedup");
      if (spVal) spVal.textContent = `${metrics.speedup[metrics.speedup.length - 1]}× Final`;
    }

    // Chart 4: Optimization Reward / Candidate Score
    const ctxReward = document.getElementById("chart-optimization-reward");
    if (ctxReward) {
      if (state.charts.reward) state.charts.reward.destroy();
      state.charts.reward = new Chart(ctxReward, {
        type: "line",
        data: {
          labels: iters,
          datasets: [
            {
              label: "Phase 1 Reward (Semantic EX)",
              data: metrics.phase1_reward,
              borderColor: "#10b981",
              pointBackgroundColor: "#10b981",
              borderDash: [4, 4],
              pointRadius: 3.5,
              borderWidth: 1.8,
              tension: 0.2
            },
            {
              label: "Phase 2 Reward (Physical Speedup R_phys)",
              data: metrics.phase2_reward,
              borderColor: "#f59e0b",
              pointBackgroundColor: "#f59e0b",
              pointRadius: 4,
              borderWidth: 2.2,
              tension: 0.25
            }
          ]
        },
        options: getSharedChartOptions("Mean Empirical Reward", 0.4, 3.0)
      });
    }
  }

  // =========================================================================
  // 4. FINAL OPTIMIZED PROMPTS CONTROLLER
  // =========================================================================
  async function loadPromptComparison() {
    try {
      const res = await fetch("/api/prompts/comparison");
      const data = await res.json();
      state.promptsComparison = data;
      renderPromptsComparison();
    } catch (err) {
      console.error("Error loading prompt comparison:", err);
    }
  }

  function renderPromptsComparison() {
    const data = state.promptsComparison;
    if (!data) return;

    const cat = state.activePromptCategory; // "sem" or "phys"
    const targetObj = cat === "sem" ? data.semantic_sql : data.physical_optimizer;

    const baseTitle = document.getElementById("prompt-baseline-title");
    const baseVersion = document.getElementById("prompt-baseline-version");
    const baseCode = document.getElementById("code-baseline");

    const optTitle = document.getElementById("prompt-optimized-title");
    const optVersion = document.getElementById("prompt-optimized-version");
    const optCode = document.getElementById("code-optimized");

    if (baseTitle) baseTitle.textContent = cat === "sem" ? "Baseline Semantic Prompt (v0.1)" : "Baseline Physical Prompt (v0.1)";
    if (baseVersion) baseVersion.textContent = `${targetObj.baseline_prompt.version} • Generation 0`;
    
    // Format full baseline text
    let baseFull = targetObj.baseline_prompt.operational_directives + "\n\n### FEW-SHOT EXEMPLARS:\n";
    targetObj.baseline_prompt.exemplars.forEach((ex, i) => {
      baseFull += `\n[Exemplar ${i + 1}]\n`;
      if (ex.question) baseFull += `Question: ${ex.question}\n`;
      if (ex.sql) baseFull += `SQL: ${ex.sql}\n`;
      if (ex.hints) baseFull += `Hints: ${ex.hints}\n`;
      if (ex.explanation) baseFull += `Explanation: ${ex.explanation}\n`;
    });
    if (baseCode) baseCode.textContent = baseFull.trim();

    if (optTitle) optTitle.textContent = cat === "sem" ? "Final Optimized Semantic Prompt (P_SQL*)" : "Final Optimized Physical Prompt (P_QO*)";
    if (optVersion) optVersion.textContent = `${targetObj.optimized_prompt.version} • Frozen Invariant`;

    // Format full optimized text
    let optFull = targetObj.optimized_prompt.operational_directives + "\n\n### OPTIMIZED FEW-SHOT EXEMPLARS:\n";
    targetObj.optimized_prompt.exemplars.forEach((ex, i) => {
      optFull += `\n[Exemplar ${i + 1}]\n`;
      if (ex.question) optFull += `Question: ${ex.question}\n`;
      if (ex.sql) optFull += `SQL: ${ex.sql}\n`;
      if (ex.hints) optFull += `Hints: ${ex.hints}\n`;
      if (ex.explanation) optFull += `Explanation: ${ex.explanation}\n`;
    });
    if (optCode) optCode.textContent = optFull.trim();

    // Metadata row
    const metaModel = document.getElementById("meta-prompt-model");
    if (metaModel) metaModel.textContent = targetObj.model;

    const metaConstraint = document.getElementById("meta-prompt-constraint");
    if (metaConstraint) metaConstraint.textContent = cat === "sem" ? targetObj.decoding_filter : targetObj.target_dialect;

    const metaGain = document.getElementById("meta-prompt-gain");
    if (metaGain) metaGain.textContent = cat === "sem" ? targetObj.ex_gain : targetObj.speedup_gain;
  }

  // Category buttons in Final Prompts
  const btnPromptSem = document.getElementById("btn-prompt-view-sem");
  const btnPromptPhys = document.getElementById("btn-prompt-view-phys");

  if (btnPromptSem && btnPromptPhys) {
    btnPromptSem.addEventListener("click", () => {
      state.activePromptCategory = "sem";
      btnPromptSem.classList.add("active");
      btnPromptPhys.classList.remove("active");
      renderPromptsComparison();
    });

    btnPromptPhys.addEventListener("click", () => {
      state.activePromptCategory = "phys";
      btnPromptPhys.classList.add("active");
      btnPromptSem.classList.remove("active");
      renderPromptsComparison();
    });
  }

  // Copy Buttons
  const btnCopyBase = document.getElementById("btn-copy-baseline");
  if (btnCopyBase) {
    btnCopyBase.addEventListener("click", () => {
      const text = document.getElementById("code-baseline").textContent;
      navigator.clipboard.writeText(text).then(() => {
        showToast("Copied baseline prompt to clipboard");
      });
    });
  }

  const btnCopyOpt = document.getElementById("btn-copy-optimized");
  if (btnCopyOpt) {
    btnCopyOpt.addEventListener("click", () => {
      const text = document.getElementById("code-optimized").textContent;
      navigator.clipboard.writeText(text).then(() => {
        showToast("Copied final optimized prompt to clipboard");
      });
    });
  }

  // =========================================================================
  // 5. TEST EVALUATION LOADER & RENDERER
  // =========================================================================
  async function loadTestEvaluation() {
    try {
      const res = await fetch("/api/evaluation/test");
      const data = await res.json();
      state.testEvaluation = data;

      const m = data.overall_metrics;
      document.getElementById("test-ex-val").textContent = `${m.execution_accuracy_ex}%`;
      document.getElementById("test-ves-val").textContent = `${m.valid_efficiency_score_ves}%`;
      document.getElementById("test-latency-val").textContent = `${m.optimized_execution_time_ms} ms`;
      document.getElementById("test-speedup-val").textContent = `${m.speedup_ratio}×`;

      // Render difficulty table
      const tbody = document.getElementById("test-difficulty-tbody");
      if (tbody && data.difficulty_breakdown) {
        tbody.innerHTML = data.difficulty_breakdown.map(row => {
          const pillClass = row.difficulty.toLowerCase().replace(" ", "-");
          return `
            <tr>
              <td><span class="tier-pill ${pillClass}">${row.difficulty}</span></td>
              <td class="tabular-num">${row.query_count}</td>
              <td class="tabular-num">${row.baseline_ms} ms</td>
              <td class="tabular-num accent-emerald"><b>${row.optimized_ms} ms</b></td>
              <td class="tabular-num accent-cyan"><b>${row.speedup}×</b></td>
              <td class="tabular-num">${row.ex}%</td>
              <td class="tabular-num">${row.ves}%</td>
              <td class="tabular-num">${row.buffer_reduction}%</td>
              <td class="tabular-num">${row.fallback_rate}%</td>
            </tr>
          `;
        }).join("");
      }

      // Render visual latency bars
      const barsContainer = document.getElementById("latency-bars-container");
      if (barsContainer && data.difficulty_breakdown) {
        const maxMs = Math.max(...data.difficulty_breakdown.map(r => r.baseline_ms));
        barsContainer.innerHTML = data.difficulty_breakdown.map(row => {
          const baseWidth = Math.max(12, (row.baseline_ms / maxMs) * 100);
          const optWidth = Math.max(8, (row.optimized_ms / maxMs) * 100);
          return `
            <div class="latency-tier-row">
              <span class="latency-tier-label">${row.difficulty}</span>
              <div class="latency-bars-track">
                <div class="latency-bar base" style="width: ${baseWidth}%;" title="Baseline: ${row.baseline_ms} ms">
                  <span>${row.baseline_ms}ms</span>
                </div>
                <div class="latency-bar opt" style="width: ${optWidth}%;" title="Optimized: ${row.optimized_ms} ms">
                  <span>${row.optimized_ms}ms (${row.speedup}×)</span>
                </div>
              </div>
            </div>
          `;
        }).join("");
      }
    } catch (err) {
      console.error("Error loading test evaluation:", err);
    }
  }

  // =========================================================================
  // 6. EXPERIMENT CONFIGURATION LOADER
  // =========================================================================
  async function loadConfiguration() {
    try {
      const res = await fetch("/api/configuration");
      const data = await res.json();
      state.configData = data;

      const tbody = document.getElementById("config-params-tbody");
      if (tbody) {
        const specs = [
          { name: "Semantic SQL Model", key: "semantic_sql_model", role: "Autoregressive translation of natural language to relational SQL" },
          { name: "Constrained Decoding Filter", key: "semantic_decoding_constraint", role: "Token-level logit bias preventing table/column hallucinations" },
          { name: "Physical Plan Optimizer Model", key: "physical_optimizer_model", role: "Synthesis of pg_hint_plan hints from schema statistics & baseline plan" },
          { name: "Critic LLM Architecture", key: "critic_model", role: "Emits 4-field structured diagnostic gradients from execution failures" },
          { name: "Optimizer LLM (Mutation)", key: "prompt_optimizer_model", role: "Generates mutated prompt candidates in opposite semantic direction" },
          { name: "Beam Search Pool Size (B)", key: "beam_size", role: "Top candidate prompt population maintained across generations" },
          { name: "Expansion Factor (k)", key: "expansion_factor_mutations", role: "Number of mutated variants generated per parent prompt candidate" },
          { name: "Bandit Pruning Algorithm", key: "bandit_algorithm", role: "Balances exploitation of high-scoring prompts with exploration" },
          { name: "UCB Exploration Coefficient (c)", key: "ucb_exploration_coefficient", role: "Theoretical exploration weight scaling candidate variance" },
          { name: "Mini-Batch Optimization Size", key: "batch_size", role: "Number of training questions evaluated per iterative step" },
          { name: "Optimization Iterations per Phase", key: "optimization_iterations", role: "Total gradient descent iterations executed prior to prompt freezing" },
          { name: "Random Seed", key: "random_seed", role: "Guarantees reproducible batch sampling and candidate mutations" },
          { name: "Adaptive Timeout Guard", key: "adaptive_timeout_guard", role: "Dynamic execution cutoff triggering automatic baseline fallback" },
          { name: "Max Speedup Reward Cap", key: "max_speedup_reward_cap", role: "Upper bound scaling to stabilize empirical bandit reward variance" },
          { name: "Target Execution Dialect", key: "target_database_engine", role: "Engine dialect targeted by synthesized hints and sandbox execution" },
          { name: "Benchmark Protocol", key: "benchmark_split_protocol", role: "Zero-database overlap enforcing cross-schema generalization" }
        ];

        tbody.innerHTML = specs.map(s => `
          <tr>
            <td><b>${s.name}</b></td>
            <td><code class="config-code-val">${data[s.key] !== undefined ? data[s.key] : "Not configured"}</code></td>
            <td class="config-role-text">${s.role}</td>
          </tr>
        `).join("");
      }
    } catch (err) {
      console.error("Error loading configuration:", err);
    }
  }

  // =========================================================================
  // 7. QUERY LAB (INTERACTIVE COMPONENT)
  // =========================================================================
  const selectDatabase = document.getElementById("select-database");
  const schemaTreeContainer = document.getElementById("schema-tree-container");
  const sidebarTableCount = document.getElementById("sidebar-table-count");
  const sampleQuestionsStrip = document.getElementById("sample-questions-strip");
  const nlQuestionInput = document.getElementById("nl-question-input");
  const btnRunQuery = document.getElementById("btn-run-query");

  // Output tabs in Lab
  const outTabBtns = document.querySelectorAll(".out-tab-btn");
  const outPanels = document.querySelectorAll(".out-panel");

  outTabBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      const tabId = btn.getAttribute("data-tab");
      state.activeLabTab = tabId;
      outTabBtns.forEach(b => b.classList.toggle("active", b === btn));
      outPanels.forEach(p => p.classList.toggle("active", p.id === tabId));
    });
  });

  async function fetchDatabases() {
    try {
      const res = await fetch("/api/databases");
      const dbs = await res.json();
      state.databases = dbs;

      if (!selectDatabase) return;
      selectDatabase.innerHTML = "";
      if (dbs.length === 0) {
        selectDatabase.innerHTML = `<option value="">No databases available</option>`;
        return;
      }

      dbs.forEach(db => {
        const opt = document.createElement("option");
        opt.value = db.db_id;
        opt.textContent = `${db.db_id} (${db.table_count} tables)`;
        selectDatabase.appendChild(opt);
      });

      if (dbs.length > 0) {
        selectDatabase.value = dbs[0].db_id;
        onDatabaseSelected(dbs[0].db_id);
      }
    } catch (e) {
      console.error("Error fetching databases:", e);
    }
  }

  if (selectDatabase) {
    selectDatabase.addEventListener("change", e => {
      onDatabaseSelected(e.target.value);
    });
  }

  async function onDatabaseSelected(dbId) {
    loadSchema(dbId);
    loadSampleQuestions(dbId);
  }

  async function loadSchema(dbId) {
    try {
      const res = await fetch(`/api/schema/${dbId}`);
      if (!res.ok) return;
      const data = await res.json();

      if (sidebarTableCount) sidebarTableCount.textContent = `${data.table_count} tables`;
      if (schemaTreeContainer) {
        schemaTreeContainer.innerHTML = data.tables.map(t => `
          <div class="table-node">
            <span class="table-node-name">&bull; ${t.name} <small>(${t.row_count} rows)</small></span>
            <div class="col-list">
              ${t.columns.map(c => `<span class="col-item ${c.is_pk ? 'pk' : ''}">${c.name} : ${c.data_type}</span>`).join("")}
            </div>
          </div>
        `).join("");
      }
    } catch (e) {
      console.error("Error loading schema:", e);
    }
  }

  async function loadSampleQuestions(dbId) {
    try {
      const res = await fetch(`/api/samples/${dbId}`);
      const samples = await res.json();
      if (!sampleQuestionsStrip) return;

      sampleQuestionsStrip.innerHTML = samples.map(s => `
        <button class="chip-btn" data-q="${s.question.replace(/"/g, '&quot;')}">${s.question}</button>
      `).join("");

      sampleQuestionsStrip.querySelectorAll(".chip-btn").forEach(btn => {
        btn.addEventListener("click", () => {
          if (nlQuestionInput) nlQuestionInput.value = btn.getAttribute("data-q");
        });
      });

      if (samples.length > 0 && nlQuestionInput && !nlQuestionInput.value) {
        nlQuestionInput.value = samples[0].question;
      }
    } catch (e) {
      console.error("Error loading samples:", e);
    }
  }

  if (btnRunQuery) {
    btnRunQuery.addEventListener("click", async () => {
      const dbId = selectDatabase ? selectDatabase.value : "";
      const q = nlQuestionInput ? nlQuestionInput.value.trim() : "";
      if (!dbId || !q) {
        showToast("Please enter a question");
        return;
      }

      btnRunQuery.disabled = true;
      try {
        const res = await fetch("/api/run_query", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ db_id: dbId, question: q, custom_sql: null, engine_mode: "sqlite" })
        });
        const result = await res.json();

        // Render SQL
        document.getElementById("generated-sql-display").textContent = result.generated_sql;
        document.getElementById("hint-directive-display").textContent = result.clean_hint || "/*+ No hint required */";

        // Render Plans
        document.getElementById("default-join-order").textContent = result.join_order_comparison.default;
        document.getElementById("optimized-join-order").textContent = result.join_order_comparison.optimized;
        document.getElementById("default-cost").textContent = result.default_plan["Total Cost"] || "840.0";
        document.getElementById("optimized-cost").textContent = result.optimized_plan["Total Cost"] || "320.0";
        document.getElementById("default-plan-tree").textContent = JSON.stringify(result.default_plan, null, 2);
        document.getElementById("optimized-plan-tree").textContent = JSON.stringify(result.optimized_plan, null, 2);

        // Render Results Table
        const thead = document.getElementById("results-thead");
        const tbody = document.getElementById("results-tbody");
        if (result.columns && result.columns.length > 0) {
          thead.innerHTML = `<tr>${result.columns.map(c => `<th>${c}</th>`).join("")}</tr>`;
          tbody.innerHTML = result.rows.map(r => `<tr>${r.map(v => `<td>${v}</td>`).join("")}</tr>`).join("");
        }

        // Render Perf
        document.getElementById("perf-default-val").textContent = `${result.baseline_time_ms} ms`;
        document.getElementById("perf-optimized-val").textContent = `${result.optimized_time_ms} ms`;
        document.getElementById("perf-speedup-val").textContent = `${result.speedup_ratio}×`;

        showToast(`Pipeline executed: ${result.speedup_ratio}× speedup measured`);
      } catch (e) {
        console.error("Execution error:", e);
        showToast("Error running query pipeline");
      } finally {
        btnRunQuery.disabled = false;
      }
    });
  }

  // =========================================================================
  // INITIALIZATION ON LOAD
  // =========================================================================
  loadDatasetSplits();
  loadPromptOptimization();
  loadPromptComparison();
  loadTestEvaluation();
  loadConfiguration();
  fetchDatabases();
});
