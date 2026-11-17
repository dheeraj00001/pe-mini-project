/**
 * SQL Planning Research Console — Frontend Reactive Controller
 */

document.addEventListener("DOMContentLoaded", () => {
  // Global State
  const state = {
    activeView: "view-query-lab",
    activeOutputTab: "tab-content-sql",
    currentDbId: "",
    databases: [],
    promptOptState: null,
    benchmarkData: null,
    experiments: [],
    chartInstance: null
  };

  // DOM Elements
  const navTabBtns = document.querySelectorAll(".nav-tab-btn");
  const views = document.querySelectorAll(".console-view");
  const selectDatabase = document.getElementById("select-database");
  const schemaTreeContainer = document.getElementById("schema-tree-container");
  const sidebarTableCount = document.getElementById("sidebar-table-count");
  const sampleQuestionsStrip = document.getElementById("sample-questions-strip");
  const nlQuestionInput = document.getElementById("nl-question-input");
  const customSqlInput = document.getElementById("custom-sql-input");
  const queryDifficultyBadge = document.getElementById("query-difficulty-badge");
  const btnRunQuery = document.getElementById("btn-run-query");
  const runSpinner = document.getElementById("run-spinner");
  const pipelineOverallStatus = document.getElementById("pipeline-overall-status");
  const pipelineSteps = document.querySelectorAll(".pipeline-step");
  
  // Output tabs
  const outTabBtns = document.querySelectorAll(".out-tab-btn");
  const outputPanels = document.querySelectorAll(".output-panel");
  const generatedSqlDisplay = document.getElementById("generated-sql-display");
  const hintDirectiveDisplay = document.getElementById("hint-directive-display");
  const resultsTableThead = document.getElementById("results-thead");
  const resultsTableTbody = document.getElementById("results-tbody");
  const resultsCountBadge = document.getElementById("results-count-badge");
  
  // Performance tab
  const perfDefaultVal = document.getElementById("perf-default-val");
  const perfOptimizedVal = document.getElementById("perf-optimized-val");
  const perfSpeedupVal = document.getElementById("perf-speedup-val");
  const teleReadsDef = document.getElementById("tele-reads-def");
  const teleReadsOpt = document.getElementById("tele-reads-opt");
  const teleTimeoutGuard = document.getElementById("tele-timeout-guard");
  const teleFallbackStatus = document.getElementById("tele-fallback-status");
  
  // Plans tab
  const defaultJoinOrder = document.getElementById("default-join-order");
  const optimizedJoinOrder = document.getElementById("optimized-join-order");
  const defaultPlanTree = document.getElementById("default-plan-tree");
  const optimizedPlanTree = document.getElementById("optimized-plan-tree");
  const diffJoinOrderDef = document.getElementById("diff-join-order-def");
  const diffJoinOrderOpt = document.getElementById("diff-join-order-opt");
  const diffJoinAlgoDef = document.getElementById("diff-join-algo-def");
  const diffJoinAlgoOpt = document.getElementById("diff-join-algo-opt");
  const diffAccessDef = document.getElementById("diff-access-def");
  const diffAccessOpt = document.getElementById("diff-access-opt");

  // Prompt Opt DOM
  const btnPhase1 = document.getElementById("btn-phase1");
  const btnPhase2 = document.getElementById("btn-phase2");
  const btnStepOpt = document.getElementById("btn-step-opt");
  const optIterationCounter = document.getElementById("opt-iteration-counter");
  const bestCandidateTag = document.getElementById("best-candidate-tag");
  const bestCandidateText = document.getElementById("best-candidate-text");
  const bestCandidateScore = document.getElementById("best-candidate-score");
  const beamPoolContainer = document.getElementById("beam-pool-container");
  const gradSymptom = document.getElementById("grad-symptom");
  const gradRootCause = document.getElementById("grad-root-cause");
  const gradDeficiency = document.getElementById("grad-deficiency");
  const gradDirective = document.getElementById("grad-directive");

  // Modal DOM
  const modalOverlay = document.getElementById("inspection-modal");
  const modalTitle = document.getElementById("modal-title");
  const modalBodyContent = document.getElementById("modal-body-content");
  const modalCloseBtn = document.getElementById("modal-close-btn");
  const btnInspectPromptModal = document.getElementById("btn-inspect-prompt-modal");

  // 1. Navigation Controller
  navTabBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      const targetView = btn.getAttribute("data-target");
      switchView(targetView);
    });
  });

  function switchView(viewId) {
    state.activeView = viewId;
    navTabBtns.forEach(b => {
      if (b.getAttribute("data-target") === viewId) {
        b.classList.add("active");
      } else {
        b.classList.remove("active");
      }
    });

    views.forEach(v => {
      if (v.id === viewId) {
        v.classList.add("active");
      } else {
        v.classList.remove("active");
      }
    });

    if (viewId === "view-prompt-opt") {
      fetchPromptOptimization();
    } else if (viewId === "view-benchmark") {
      fetchBenchmark();
    } else if (viewId === "view-history") {
      fetchExperiments();
    }
  }

  // Output Tab Switcher
  outTabBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      const targetTab = btn.getAttribute("data-tab");
      state.activeOutputTab = targetTab;
      outTabBtns.forEach(b => b.classList.toggle("active", b === btn));
      outputPanels.forEach(p => p.classList.toggle("active", p.id === targetTab));
    });
  });

  // 2. Load Databases
  async function fetchDatabases() {
    try {
      const res = await fetch("/api/databases");
      const dbs = await res.json();
      state.databases = dbs;
      
      selectDatabase.innerHTML = "";
      if (dbs.length === 0) {
        selectDatabase.innerHTML = `<option value="">No databases indexed</option>`;
        return;
      }

      // Prioritize popular spider databases
      const preferred = ["world_1", "concert_singer", "car_1", "flight_2", "perpetrator", "academic"];
      dbs.sort((a, b) => {
        const aPref = preferred.indexOf(a.db_id);
        const bPref = preferred.indexOf(b.db_id);
        if (aPref !== -1 && bPref !== -1) return aPref - bPref;
        if (aPref !== -1) return -1;
        if (bPref !== -1) return 1;
        return a.db_id.localeCompare(b.db_id);
      });

      dbs.forEach(db => {
        const opt = document.createElement("option");
        opt.value = db.db_id;
        opt.textContent = `${db.db_id} (${db.table_count} tables, ${db.total_rows} rows)`;
        selectDatabase.appendChild(opt);
      });

      // Select first
      state.currentDbId = dbs[0].db_id;
      selectDatabase.value = state.currentDbId;
      await onDatabaseChanged(state.currentDbId);
    } catch (e) {
      console.error("Failed loading databases:", e);
    }
  }

  selectDatabase.addEventListener("change", async (e) => {
    state.currentDbId = e.target.value;
    await onDatabaseChanged(state.currentDbId);
  });

  async function onDatabaseChanged(dbId) {
    await fetchSchema(dbId);
    await fetchSampleQuestions(dbId);
  }

  // Fetch and render Schema Explorer
  async function fetchSchema(dbId) {
    try {
      const res = await fetch(`/api/schema/${dbId}`);
      if (!res.ok) return;
      const data = await res.json();
      sidebarTableCount.textContent = `${data.table_count} tables`;
      
      schemaTreeContainer.innerHTML = "";
      data.tables.forEach(table => {
        const node = document.createElement("div");
        node.className = "table-node";

        const pks = new Set(table.primary_keys || []);
        const fksMap = {};
        (table.foreign_keys || []).forEach(fk => {
          fksMap[fk.from_column] = `-> ${fk.target_table}.${fk.target_column}`;
        });

        let colsHtml = table.columns.map(col => {
          const isPk = pks.has(col.name);
          const fkTarget = fksMap[col.name];
          return `
            <div class="column-item">
              <span class="column-name ${isPk ? 'pk' : ''}">
                ${isPk ? '🔑 ' : ''}${col.name}
              </span>
              <span class="column-type">${col.data_type}</span>
            </div>
            ${fkTarget ? `<div class="fk-indicator">↳ fk ${fkTarget}</div>` : ''}
          `;
        }).join("");

        node.innerHTML = `
          <div class="table-node-header">
            <span>🗄️ ${table.name}</span>
            <span class="badge-tag">${table.row_count} rows</span>
          </div>
          <div class="table-node-body">
            ${colsHtml}
          </div>
        `;

        schemaTreeContainer.appendChild(node);
      });
    } catch (e) {
      console.error("Failed fetching schema:", e);
    }
  }

  // Fetch Sample Questions
  async function fetchSampleQuestions(dbId) {
    try {
      const res = await fetch(`/api/samples/${dbId}`);
      const samples = await res.json();
      sampleQuestionsStrip.innerHTML = "";

      if (samples.length === 0) {
        sampleQuestionsStrip.innerHTML = `<span style="font-size: 0.75rem; color: var(--text-muted);">No sample questions for this database.</span>`;
        return;
      }

      samples.forEach((sample, idx) => {
        const chip = document.createElement("button");
        chip.className = "sample-chip";
        chip.textContent = sample.question;
        chip.title = `Query: ${sample.query} [Difficulty: ${sample.difficulty}]`;
        chip.addEventListener("click", () => {
          nlQuestionInput.value = sample.question;
          customSqlInput.value = sample.query;
          queryDifficultyBadge.textContent = sample.difficulty;
          if (sample.difficulty === "Easy") queryDifficultyBadge.className = "badge-tag emerald";
          else if (sample.difficulty === "Medium") queryDifficultyBadge.className = "badge-tag cyan";
          else if (sample.difficulty === "Hard") queryDifficultyBadge.className = "badge-tag amber";
          else queryDifficultyBadge.className = "badge-tag";
        });
        sampleQuestionsStrip.appendChild(chip);

        // Autofill first sample by default
        if (idx === 0 && !nlQuestionInput.value) {
          nlQuestionInput.value = sample.question;
          customSqlInput.value = sample.query;
          queryDifficultyBadge.textContent = sample.difficulty;
        }
      });
    } catch (e) {
      console.error("Failed fetching samples:", e);
    }
  }

  // Run Query Pipeline
  btnRunQuery.addEventListener("click", async () => {
    const question = nlQuestionInput.value.trim();
    if (!question) {
      alert("Please enter a natural-language question or select a sample query.");
      return;
    }

    const customSql = customSqlInput.value.trim();
    
    // UI Animation: Stepper
    btnRunQuery.disabled = true;
    runSpinner.style.display = "inline";
    pipelineOverallStatus.textContent = "Executing 5-Stage Pipeline...";
    pipelineOverallStatus.className = "badge-tag cyan";

    // Sequence through steps
    pipelineSteps.forEach(s => s.className = "pipeline-step");
    for (let i = 0; i < pipelineSteps.length; i++) {
      pipelineSteps[i].classList.add("active");
      await new Promise(r => setTimeout(r, 120));
      pipelineSteps[i].classList.remove("active");
      pipelineSteps[i].classList.add("completed");
    }

    try {
      const res = await fetch("/api/run_query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          db_id: state.currentDbId,
          question: question,
          custom_sql: customSql || null,
          engine_mode: "sqlite"
        })
      });

      if (!res.ok) {
        throw new Error(await res.text());
      }

      const result = await res.json();
      renderPipelineResults(result);

      pipelineOverallStatus.textContent = "Execution & Verification Completed";
      pipelineOverallStatus.className = "badge-tag emerald";
    } catch (err) {
      console.error("Pipeline run failed:", err);
      pipelineOverallStatus.textContent = "Execution Error";
      pipelineOverallStatus.className = "badge-tag amber";
      alert("Error executing pipeline: " + err.message);
    } finally {
      btnRunQuery.disabled = false;
      runSpinner.style.display = "none";
    }
  });

  function renderPipelineResults(res) {
    // 1. Generated SQL Tab
    generatedSqlDisplay.textContent = res.generated_sql;
    hintDirectiveDisplay.textContent = res.clean_hint || "/*+ Synthesized pg_hint_plan Directive: None */";

    // 2. Plans Tab
    defaultJoinOrder.textContent = res.join_order_comparison.default;
    optimizedJoinOrder.textContent = res.join_order_comparison.optimized;
    
    diffJoinOrderDef.textContent = res.join_order_comparison.default;
    diffJoinOrderOpt.textContent = res.join_order_comparison.optimized;
    diffJoinAlgoDef.textContent = res.join_algorithms_comparison.default;
    diffJoinAlgoOpt.textContent = res.join_algorithms_comparison.optimized;
    diffAccessDef.textContent = res.access_paths_comparison.default;
    diffAccessOpt.textContent = res.access_paths_comparison.optimized;

    defaultPlanTree.textContent = JSON.stringify(res.default_plan, null, 2);
    optimizedPlanTree.textContent = JSON.stringify(res.optimized_plan, null, 2);

    // 3. Results Tab
    resultsCountBadge.textContent = `${res.row_count} rows`;
    resultsTableThead.innerHTML = `<tr>${res.columns.map(c => `<th>${c}</th>`).join("")}</tr>`;
    if (res.rows.length === 0) {
      resultsTableTbody.innerHTML = `<tr><td colspan="${res.columns.length || 1}" style="color: var(--text-muted);">Query returned 0 rows.</td></tr>`;
    } else {
      resultsTableTbody.innerHTML = res.rows.map(row => {
        return `<tr>${row.map(v => `<td>${v}</td>`).join("")}</tr>`;
      }).join("");
    }

    // 4. Performance Tab (Core Comparison: 840ms vs 320ms -> 2.63x)
    perfDefaultVal.textContent = `${res.baseline_time_ms} ms`;
    perfOptimizedVal.textContent = `${res.optimized_time_ms} ms`;
    perfSpeedupVal.textContent = `${res.speedup_ratio}×`;
    perfSpeedupVal.className = "hero-metric-value emerald";

    teleReadsDef.textContent = `${res.baseline_buffer_reads} blocks`;
    teleReadsOpt.textContent = `${res.optimized_buffer_reads} blocks (-${res.buffer_reduction_pct}%)`;
    teleTimeoutGuard.textContent = `${res.timeout_guard_ms} ms`;
    teleFallbackStatus.textContent = res.fallback_triggered ? "True (Fallback Triggered)" : "False (Safe Plan)";
    teleFallbackStatus.style.color = res.fallback_triggered ? "var(--accent-amber)" : "var(--accent-emerald)";

    // Default to performance tab view
    const perfTabBtn = document.querySelector('[data-tab="tab-content-perf"]');
    if (perfTabBtn) perfTabBtn.click();
  }

  // 3. Prompt Optimization View
  async function fetchPromptOptimization() {
    try {
      const res = await fetch("/api/prompt_optimization");
      const data = await res.json();
      state.promptOptState = data;
      renderPromptOptimization(data);
    } catch (e) {
      console.error("Failed fetching prompt optimization:", e);
    }
  }

  function renderPromptOptimization(data) {
    const isP1 = data.optimization_phase.includes("Phase 1");
    btnPhase1.classList.toggle("active", isP1);
    btnPhase2.classList.toggle("active", !isP1);

    optIterationCounter.textContent = `Iteration ${data.current_iteration} of ${data.total_iterations}`;

    // Best prompt card
    bestCandidateTag.textContent = data.best_prompt.tag;
    bestCandidateText.textContent = data.best_prompt.text;
    bestCandidateScore.textContent = isP1 
      ? `EX Score: ${(data.best_prompt.ex_score * 100).toFixed(1)}%` 
      : `Speedup: ${data.best_prompt.speedup_reward}×`;

    // Beam pool list
    beamPoolContainer.innerHTML = "";
    data.beam_pool.forEach((cand, idx) => {
      const item = document.createElement("div");
      item.className = `beam-candidate-item ${idx === 0 ? 'best' : ''}`;
      
      const scoreLabel = isP1 
        ? `EX: ${(cand.ex_score * 100).toFixed(1)}%` 
        : `Speedup: ${cand.speedup_reward}×`;

      item.innerHTML = `
        <div class="candidate-header">
          <span class="candidate-tag">${cand.tag} ${cand.is_frozen ? '🔒' : ''}</span>
          <div class="candidate-scores">
            <span class="badge-tag ${idx === 0 ? 'emerald' : ''}">${scoreLabel}</span>
            <span>UCB: ${cand.bandit_ucb}</span>
            <span>Pulls: ${cand.pull_count}</span>
          </div>
        </div>
        <p class="candidate-text-preview">${cand.text}</p>
        <div style="font-size: 0.7rem; color: var(--text-muted); font-family: var(--font-mono);">
          Status: ${cand.status}
        </div>
      `;
      beamPoolContainer.appendChild(item);
    });

    // Critic Diagnostics
    gradSymptom.textContent = data.critic_diagnostics.failure_symptom;
    gradRootCause.textContent = data.critic_diagnostics.root_cause_analysis;
    gradDeficiency.textContent = data.critic_diagnostics.prompt_deficiency;
    gradDirective.textContent = data.critic_diagnostics.directional_mutation_directive;

    // Render / Update Chart
    renderChart(data.iterations_history, isP1 ? "Execution Accuracy (%)" : "Speedup Ratio (x)");
  }

  function renderChart(history, label) {
    const ctx = document.getElementById("opt-progression-chart");
    if (!ctx) return;

    const labels = history.map(h => `Iter ${h.iteration}`);
    const dataVals = history.map(h => h.score);

    if (state.chartInstance) {
      state.chartInstance.destroy();
    }

    state.chartInstance = new Chart(ctx, {
      type: "line",
      data: {
        labels: labels,
        datasets: [{
          label: label,
          data: dataVals,
          borderColor: "#10b981",
          backgroundColor: "rgba(16, 185, 129, 0.1)",
          borderWidth: 2,
          fill: true,
          tension: 0.3,
          pointBackgroundColor: "#10b981",
          pointRadius: 4
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false }
        },
        scales: {
          x: {
            grid: { color: "rgba(255, 255, 255, 0.05)" },
            ticks: { color: "#71717a", font: { family: "JetBrains Mono", size: 10 } }
          },
          y: {
            grid: { color: "rgba(255, 255, 255, 0.05)" },
            ticks: { color: "#71717a", font: { family: "JetBrains Mono", size: 10 } }
          }
        }
      }
    });
  }

  // Phase Buttons Toggle
  btnPhase1.addEventListener("click", () => {
    if (state.promptOptState) {
      state.promptOptState.optimization_phase = "Phase 1: Semantic SQL";
      renderPromptOptimization(state.promptOptState);
    }
  });

  btnPhase2.addEventListener("click", () => {
    if (state.promptOptState) {
      state.promptOptState.optimization_phase = "Phase 2: Physical Planning";
      renderPromptOptimization(state.promptOptState);
    }
  });

  // Step Optimization Action
  btnStepOpt.addEventListener("click", async () => {
    btnStepOpt.disabled = true;
    try {
      const activePhase = state.promptOptState ? state.promptOptState.optimization_phase : "Phase 1: Semantic SQL";
      const res = await fetch("/api/prompt_optimization/step", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ phase: activePhase })
      });
      const data = await res.json();
      state.promptOptState = data;
      renderPromptOptimization(data);
    } catch (e) {
      console.error("Step opt failed:", e);
    } finally {
      btnStepOpt.disabled = false;
    }
  });

  // Inspect Prompt Modal
  btnInspectPromptModal.addEventListener("click", () => {
    if (!state.promptOptState) return;
    const cand = state.promptOptState.best_prompt;
    modalTitle.textContent = `Prompt Artifact: ${cand.tag}`;
    modalBodyContent.innerHTML = `
      <div style="background: #0d0d10; padding: 16px; border-radius: var(--radius-md); border: 1px solid var(--border-subtle); font-family: var(--font-mono); font-size: 0.82rem; white-space: pre-wrap; color: #f4f4f5; line-height: 1.6;">
${cand.text}
      </div>
      <div style="margin-top: 16px; display: flex; gap: 12px; font-family: var(--font-mono); font-size: 0.75rem;">
        <span class="badge-tag emerald">Status: Frozen Optimal</span>
        <span class="badge-tag cyan">Bandit UCB: ${cand.bandit_ucb}</span>
        <span class="badge-tag">Pull Count: ${cand.pull_count}</span>
      </div>
    `;
    modalOverlay.classList.add("active");
  });

  modalCloseBtn.addEventListener("click", () => {
    modalOverlay.classList.remove("active");
  });

  modalOverlay.addEventListener("click", (e) => {
    if (e.target === modalOverlay) modalOverlay.classList.remove("active");
  });

  // 4. Benchmark Evaluation
  async function fetchBenchmark() {
    try {
      const res = await fetch("/api/benchmark/summary");
      const data = await res.json();
      state.benchmarkData = data;
      renderBenchmark(data);
    } catch (e) {
      console.error("Failed fetching benchmark:", e);
    }
  }

  function renderBenchmark(data) {
    const tbody = document.getElementById("bm-difficulty-tbody");
    tbody.innerHTML = "";

    data.difficulty_breakdown.forEach(row => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><b>${row.difficulty}</b></td>
        <td>${row.query_count}</td>
        <td style="color: var(--accent-emerald); font-weight: 600;">${row.ex_accuracy}%</td>
        <td>${row.ts_accuracy}%</td>
        <td>${row.em_accuracy}%</td>
        <td>${row.baseline_latency_ms} ms</td>
        <td style="color: var(--accent-emerald);">${row.optimized_latency_ms} ms</td>
        <td><span class="badge-tag emerald">${row.speedup}×</span></td>
        <td>${row.fallback_rate}%</td>
      `;
      tbody.appendChild(tr);
    });
  }

  // 5. Experiment History
  async function fetchExperiments() {
    try {
      const res = await fetch("/api/experiments");
      const exps = await res.json();
      state.experiments = exps;
      renderExperiments(exps);
    } catch (e) {
      console.error("Failed fetching experiments:", e);
    }
  }

  function renderExperiments(exps) {
    const tbody = document.getElementById("experiments-table-tbody");
    tbody.innerHTML = "";

    exps.forEach(exp => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><span class="badge-tag cyan" style="font-weight: 600;">${exp.run_id}</span></td>
        <td>${exp.phase}</td>
        <td>${exp.dataset}</td>
        <td>${exp.model}</td>
        <td style="color: var(--accent-emerald); font-weight: 600;">${exp.ex}</td>
        <td>${exp.efficiency}</td>
        <td><span class="badge-tag emerald">${exp.status}</span></td>
        <td>
          <button class="btn-secondary inspect-run-btn" data-run="${exp.run_id}" style="font-size: 0.72rem; padding: 4px 10px;">
            Inspect
          </button>
        </td>
      `;
      tbody.appendChild(tr);
    });

    document.querySelectorAll(".inspect-run-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        const runId = btn.getAttribute("data-run");
        inspectRun(runId);
      });
    });
  }

  async function inspectRun(runId) {
    try {
      const res = await fetch(`/api/experiments/${runId}`);
      const exp = await res.json();
      modalTitle.textContent = `Experiment Run: ${exp.run_id}`;
      
      let tracesHtml = (exp.traces || []).map(t => {
        return `<div style="display: flex; justify-content: space-between; border-bottom: 1px solid rgba(255,255,255,0.05); padding: 4px 0;">
          <span>Step ${t.step}: [${t.phase}] ${t.event}</span>
          <span style="font-family: var(--font-mono); color: var(--accent-emerald);">${t.duration_ms} ms</span>
        </div>`;
      }).join("");

      modalBodyContent.innerHTML = `
        <div style="display: flex; flex-direction: column; gap: 14px;">
          <div>
            <span class="input-label">Architecture & Configuration:</span>
            <p style="color: var(--text-primary); margin-top: 4px;">${exp.model} | Dataset: ${exp.dataset}</p>
          </div>
          <div>
            <span class="input-label">Notes & Outcome:</span>
            <p style="color: var(--text-primary); margin-top: 4px;">${exp.notes}</p>
          </div>
          <div>
            <span class="input-label">Prompt Snapshot:</span>
            <div style="background: #0d0d10; padding: 12px; border-radius: var(--radius-sm); font-family: var(--font-mono); font-size: 0.78rem; margin-top: 4px; color: #38bdf8;">
              ${exp.prompt_version}
            </div>
          </div>
          <div>
            <span class="input-label">Execution Trace Events:</span>
            <div style="background: #0d0d10; padding: 12px; border-radius: var(--radius-sm); font-size: 0.78rem; margin-top: 4px; max-height: 180px; overflow-y: auto;">
              ${tracesHtml || 'No traces recorded.'}
            </div>
          </div>
        </div>
      `;
      modalOverlay.classList.add("active");
    } catch (e) {
      console.error("Inspect run failed:", e);
    }
  }

  // Initialize
  fetchDatabases();
});
