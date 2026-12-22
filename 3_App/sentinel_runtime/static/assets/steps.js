/* The 9 paper steps: what each one does, what it asks you, and how its result is drawn.
   Used by the step-by-step pipeline page and by the report page. */
(function () {
  const { ACT, COLORS, h, esc, pct, pill, line, bars, donut, heat, timeline, fmtTime } = SX;
  const AX = { x: "#f43f5e", y: "#22c55e", z: "#3b82f6" };

  const STEPS = [
    { n: 1, title: "Pre-processing · Bilateral filter", icon: "🧹", eq: "I_f(p) = 1/W_p · Σ G_s(‖p−q‖) · G_r(|I_p−I_q|) · I_q",
      desc: "Raw phone accelerometer data is noisy. The bilateral filter smooths the noise but keeps sharp motion changes (steps, jumps), because it only averages neighbours that are close in time and in value.",
      ask: "Is the sampling rate right, and how strong should the filter be?",
      fields: [{ k: "fs", l: "Sampling rate of your phone (Hz)", min: 1, max: 500, step: 0.1, hint: "WISDM phones record at 20 Hz" },
               { k: "sigma_spatial", l: "Spatial σ (samples)", min: 0.5, max: 20, step: 0.5, hint: "how far in time it looks (paper: 5)" },
               { k: "sigma_color", l: "Range σ (on the 0–1 scaled signal)", min: 0.005, max: 1, step: 0.005, hint: "jumps bigger than this are kept (paper: 0.05)" }] },
    { n: 2, title: "Multiple Kernel Fusion", icon: "🧬", eq: "K_fused = Σ αᵢ Kᵢ(x),  Σ αᵢ = 1,  αᵢ ≥ 0",
      desc: "A pseudo-gyroscope is derived from the change of acceleration. Then linear, polynomial, RBF and sigmoid kernel responses (plus magnitude) are fused with weights into one signal that keeps both linear and non-linear motion patterns.",
      ask: "How much weight should each kernel get? (The model was trained with 0.25 / 0.20 / 0.25 / 0.15 / 0.15.)",
      fields: [{ k: "mkf_weights", l: "Kernel weights", weights: ["Linear", "Polynomial", "RBF", "Sigmoid", "Magnitude"] }] },
    { n: 3, title: "Multi-windowing / Segmentation", icon: "🪟", eq: "Wᵢ = { x(iS), x(iS+1), …, x(iS+L−1) }",
      desc: "The fused signal is cut into overlapping windows. Overlap keeps continuity between neighbouring windows and gives more examples to classify.",
      ask: "How long should each window be, and how much should windows overlap?",
      fields: [{ k: "window", l: "Window length L (samples)", min: 20, max: 1000, step: 10, hint: "200 samples = 10 s at 20 Hz (trained)" },
               { k: "overlap", l: "Overlap (0 – 0.9)", min: 0, max: 0.9, step: 0.05, hint: "0.5 = 50 % (trained)" }] },
    { n: 4, title: "Hybrid feature extraction", icon: "📐", eq: "F = [F_stat, F_freq, F_temp, F_kernel],  μ = 1/N Σ xᵢ,  X(k) = Σ x(n) e^(−j2πkn/N)",
      desc: "Every window becomes 287 numbers: 20 per signal (mean, std, range, quartiles, IQR, MAD, RMS, energy, skewness, kurtosis, zero/mean crossings, entropy, FFT dominant frequency, spectral energy and entropy) for the 14 accelerometer, pseudo-gyroscope and kernel signals, plus axis correlations and signal magnitude area.",
      ask: "Ready to extract the features from every window?", fields: [] },
    { n: 5, title: "Attentional Feature Fusion (AFF)", icon: "🎯", eq: "F_AFF = Σ αᵢ Fᵢ,  Σ αᵢ = 1",
      desc: "Each feature gets an attention score = ½ mutual information + ½ random-forest importance. The 80 best features are standardised, multiplied by their attention weights (summing to 1) and summed into one fused feature; the result has 161 columns.",
      ask: "Apply the learnt attention weights?", fields: [] },
    { n: 6, title: "Feature optimisation · HFIA", icon: "🧪", eq: "Fitness = Acc − λ · (N_s / N_t)",
      desc: "The Hybrid Feature Immune Optimization Algorithm treats feature subsets as antibodies: the best ones are cloned and mutated, weak ones replaced, so redundant features are dropped while accuracy stays high.",
      ask: "Keep only the optimised feature subset found during training?", fields: [] },
    { n: 7, title: "Temporal alignment · Soft-DTW", icon: "〰️", eq: "SoftDTW_γ(X, Y) = −γ · log Σ_π exp(−C(π)/γ)",
      desc: "The selected features are standardised, and each user-activity sequence of windows is compared with every activity's Soft-DTW barycenter, which tolerates people doing an activity faster or slower. As in the paper's code, these distances are reported but not fed to XGBoost.",
      ask: "Which sequence do you want to inspect, and how soft should the alignment be?",
      fields: [{ k: "inspect", l: "Sequence number to inspect", min: 0, max: 100000, step: 1, hint: "0 = first user-activity sequence" },
               { k: "gamma", l: "Smoothing γ", min: 0.01, max: 10, step: 0.01, hint: "paper: 1.0" }] },
    { n: 8, title: "Activity mapping", icon: "🏷️", eq: "L(aᵢ) = cᵢ,  cᵢ ∈ {0, 1, …, C−1}",
      desc: "Activity names are encoded as class numbers so the classifier can use them (label encoding).",
      ask: "Confirm the activity ↔ class mapping?", fields: [] },
    { n: 9, title: "Classification · XGBoost", icon: "🚀", eq: "ŷᵢ = Σₖ fₖ(xᵢ),  fₖ ∈ F",
      desc: "800 gradient-boosted decision trees classify every window into one of six activities. Each tree corrects the errors of the previous ones.",
      ask: "Classify every window now?", fields: [] },
  ];

  function kpis(items) {
    return h(`<div class="grid g4">${items.map(([l, v, sub]) => `<div class="kpi"><div class="l">${l}</div><div class="v">${v}</div>${sub ? `<div class="small muted">${sub}</div>` : ""}</div>`).join("")}</div>`);
  }
  function box(parent, title, cls) {
    const b = h(`<div class="${cls || ""}"><div class="chart-title">${title}</div><div></div></div>`);
    parent.appendChild(b); return b.lastElementChild;
  }
  function grid(parent, cls) { const g = h(`<div class="grid ${cls}" style="margin-top:16px"></div>`); parent.appendChild(g); return g; }

  function renderSummary(sm, el) {
    el.innerHTML = "";
    el.appendChild(kpis([["Readings", sm.samples.toLocaleString(), sm.bad_lines ? `${sm.bad_lines} unreadable lines skipped` : "all lines read"],
      ["Duration", fmtTime(sm.duration_s), `at ${sm.fs} Hz`], ["Users", sm.n_users, sm.labelled ? "labelled data" : "no labels"],
      ["Sampling rate", sm.fs_estimate ? sm.fs_estimate + " Hz" : "unknown", sm.fs_estimate ? "estimated from timestamps" : "no timestamps; 20 Hz assumed"]]));
    const g = grid(el, sm.activities ? "g2" : "");
    const x0 = sm.excerpt_start_s, dx = 1 / sm.fs;
    line(box(g, "Raw accelerometer signal (first 20 s)"), { series: ["x", "y", "z"].map((k) => ({ name: k.toUpperCase() + " axis", color: AX[k], data: sm.preview[k] })), x0, dx, xLabel: "time (s)", yLabel: "m/s²" });
    if (sm.activities) donut(box(g, "Activities in the file (ground truth)"), { labels: sm.activities.map((a) => a.activity), values: sm.activities.map((a) => a.samples), colors: sm.activities.map((a) => COLORS[a.activity] || "#64748b"), center: sm.activities.length, sub: "activities" });
    if (sm.known_train_users && sm.known_train_users.length)
      el.appendChild(h(`<div class="notice" style="margin-top:14px">Users ${sm.known_train_users.slice(0, 12).map(esc).join(", ")} were part of the training set, so their accuracy will look better than on new people. The sample files use unseen test users.</div>`));
  }

  const R = {};
  R[1] = (r, el, c) => {
    el.appendChild(kpis([["Noise removed X", r.noise_removed[0].toFixed(2), "m/s² (std)"], ["Noise removed Y", r.noise_removed[1].toFixed(2), "m/s² (std)"],
      ["Noise removed Z", r.noise_removed[2].toFixed(2), "m/s² (std)"], ["Jitter reduced", Math.round(r.roughness_drop_pct.reduce((a, b) => a + b) / 3) + "%", "mean sample-to-sample change"]]));
    const g = grid(el, "g3");
    ["x", "y", "z"].forEach((k) => line(box(g, `${k.toUpperCase()} axis: original vs filtered`), { height: 200, x0: c.x0, dx: c.dx, xLabel: "time (s)",
      series: [{ name: "Original", color: "#94a3b8", data: r.raw[k], width: 1, opacity: 0.7 }, { name: "Bilateral filtered", color: AX[k], data: r.filtered[k], width: 2 }] }));
  };
  R[2] = (r, el, c) => {
    const g = grid(el, "g2");
    line(box(g, "Pseudo-gyroscope (derived from acceleration)"), { x0: c.x0, dx: c.dx, xLabel: "time (s)", series: ["x", "y", "z"].map((k) => ({ name: "gyro " + k, color: AX[k], data: r.gyro[k] })) });
    const kc = ["#22d3ee", "#a855f7", "#f97316", "#eab308", "#22c55e"];
    line(box(g, "Kernel responses"), { x0: c.x0, dx: c.dx, xLabel: "time (s)", series: r.kernel_names.map((n, i) => ({ name: n, color: kc[i], data: r.kernels[n], width: 1.3 })) });
    line(box(g, "Fused MKF signal"), { x0: c.x0, dx: c.dx, xLabel: "time (s)", series: [{ name: "fused", color: "#8b5cf6", data: r.fused, area: true, width: 2 }] });
    bars(box(g, "Fusion weights αᵢ (sum = 1)"), { labels: r.kernel_names, values: r.weights, colors: kc, max: 1, fmt: (v) => v.toFixed(2) });
  };
  R[3] = (r, el, c) => {
    el.appendChild(kpis([["Windows", r.n_windows.toLocaleString(), `${r.L} samples each`], ["Window length", r.seconds + " s", `trained with ${r.trained_L} samples`],
      ["New window every", r.hop_seconds + " s", `${Math.round(100 * (1 - r.S / r.L))}% overlap`], ["Too-short pieces", r.dropped_samples, "samples not windowed"]]));
    const g = grid(el, r.per_activity ? "g2" : "");
    const pal = ["#22d3ee", "#a855f7"];
    line(box(g, "Overlapping windows on the fused signal"), { height: 240, x0: c.x0, dx: c.dx, xLabel: "time (s)",
      bands: r.shown.map(([a, b], i) => ({ x0: c.x0 + a * c.dx, x1: c.x0 + Math.min(b, r.signal.length) * c.dx, color: pal[i % 2], opacity: 0.13, label: "W" + (i + 1), row: i % 2 })),
      series: [{ name: "fused", color: "#8b5cf6", data: r.signal, width: 1.8 }] });
    if (r.per_activity) bars(box(g, "Windows per activity"), { labels: r.per_activity.map((a) => a.activity), values: r.per_activity.map((a) => a.windows), colors: r.per_activity.map((a) => COLORS[a.activity] || "#64748b") });
  };
  R[4] = (r, el) => {
    const g = grid(el, "g2");
    donut(box(g, `${r.n_features} features per window`), { labels: r.groups, values: r.per_group, colors: ["#22d3ee", "#a855f7", "#f97316", "#22c55e"], center: r.n_features, sub: "features", fmt: (v) => v });
    const t = box(g, "Feature values of the first window");
    t.innerHTML = `<div class="tablewrap" style="max-height:260px"><table><tr><th>Feature</th><th>Group</th><th>Value</th></tr>${r.first_window.map((f) => `<tr><td>${esc(f.feature)}</td><td class="muted">${f.group}</td><td><b>${f.value}</b></td></tr>`).join("")}</table></div>`;
    heat(box(el, "Feature map: 26 key features × windows (blue = below average, orange = above)", "card"), { mode: "div", values: r.heat.features.map((_, i) => r.heat.z.map((row) => row[i])), rowLabels: r.heat.features, labelW: 150, cell: Math.max(9, Math.min(18, 600 / r.heat.windows.length)), cellH: 14, topH: 8, scale: 1.6 });
    if (r.per_activity) {
      const p = box(el, "Average of key features per activity (ground truth)", "card");
      p.innerHTML = `<table><tr><th>Activity</th>${r.per_activity.features.map((f) => `<th>${esc(f)}</th>`).join("")}</tr>${r.per_activity.rows.map((row) => `<tr><td>${pill(row.activity)}</td>${row.values.map((v) => `<td>${v}</td>`).join("")}</tr>`).join("")}</table>`;
    }
  };
  R[5] = (r, el) => {
    const g = grid(el, "g2");
    donut(box(g, "Group attention weights α (sum = 1)"), { labels: r.groups, values: r.alpha, colors: ["#22d3ee", "#a855f7", "#f97316", "#22c55e"], center: r.dim, sub: "fused dims", fmt: (v) => v.toFixed(3) });
    bars(box(g, `Top 15 of the ${r.n_top} attention-selected features`), { labels: r.top.map((t) => t.feature), values: r.top.map((t) => t.weight), labelW: 210, rowH: 22, fmt: (v) => v.toFixed(4) });
    line(box(el, "Attention-weighted contribution per feature group across the recording", "card"), { xLabel: "window number",
      series: [...r.groups.map((gname, i) => ({ name: gname, color: ["#22d3ee", "#a855f7", "#f97316", "#22c55e"][i], xy: r.windows.map((w, k) => [w, r.fused_series[gname][k]]), width: 1.3 })),
               { name: "attention_fused_feature (sum)", color: "#e2e8f0", xy: r.windows.map((w, k) => [w, r.total_series[k]]), width: 2.2 }] });
  };
  R[6] = (r, el) => {
    el.appendChild(kpis([["Features before", r.n_total, "after AFF"], ["Features kept", r.n_selected, `${Math.round(100 * (1 - r.n_selected / r.n_total))}% removed`],
      ["Fitness of the subset", r.fitness.toFixed(4), `Acc − ${r.lambda}·Ns/Nt`], ["Hold-out accuracy", pct(r.acc), "random forest, 150 trees"]]));
    const g = grid(el, "g2");
    const st = box(g, "HFIA settings used in the paper's run");
    st.innerHTML = `<table>${Object.entries(r.settings).map(([k, v]) => `<tr><td class="muted">${esc(k.replace(/_/g, " "))}</td><td><b>${esc(v)}</b></td></tr>`).join("")}</table>`;
    bars(box(g, "Kept / total per feature group"), { labels: r.per_group.map((p) => `${p.group} (${p.kept}/${p.total})`), values: r.per_group.map((p) => p.kept / Math.max(1, p.total)), max: 1, labelW: 190, fmt: (v) => pct(v, 0) });
    const d = h(`<details class="card" style="margin-top:16px"><summary style="cursor:pointer;font-weight:600">Show the ${r.n_selected} selected features</summary><div class="small muted" style="margin-top:10px;line-height:1.9">${r.selected.map((s) => `<span class="badge" style="margin:2px">${esc(s)}</span>`).join(" ")}</div></details>`);
    el.appendChild(d);
  };
  R[7] = (r, el) => {
    const off = 4, wl = r.window_seq, tl = r.template_seq.map((v) => v - off);
    const g = grid(el, "g2");
    line(box(g, `Sequence ${r.inspect} (${esc(r.group_label)}, ${r.seq_len} windows) aligned to the ${r.template_activity} barycenter · feature ${esc(r.dim_name)}`), { height: 260, xLabel: "window index",
      lines: r.path.map(([i, j]) => [[i, wl[i]], [j, tl[j]]]),
      series: [{ name: "your sequence", color: "#22d3ee", data: wl, width: 2.2 }, { name: `${r.template_activity} barycenter (shifted down)`, color: COLORS[r.template_activity], data: tl, width: 2.2 }] });
    bars(box(g, "Soft-DTW distance to each activity barycenter (lower = more similar)"), { labels: r.activities, values: r.distances.map((v) => Math.max(0, v)), colors: r.activities.map((a) => COLORS[a]), fmt: (v) => v.toFixed(1) });
    bars(box(el, `Closest barycenter for each of the ${r.n_groups} sequences`, "card"), { labels: r.nearest_counts.map((x) => x.activity), values: r.nearest_counts.map((x) => x.windows), colors: r.nearest_counts.map((x) => COLORS[x.activity]) });
  };
  R[8] = (r, el) => {
    el.appendChild(h(`<div class="tablewrap"><table><tr><th>Activity</th><th>Class code</th><th>Windows in your file</th></tr>${r.mapping.map((m) =>
      `<tr><td>${pill(m.activity)}</td><td><b style="font-size:18px">${m.code}</b></td><td>${m.windows ?? "<span class='muted'>no labels</span>"}</td></tr>`).join("")}</table></div>`));
    if (!r.labelled) el.appendChild(h(`<div class="notice info" style="margin-top:12px">Your file has no activity labels, so the model will predict them without a score to compare against.</div>`));
  };
  R[9] = (r, el) => {
    const ev = r.evaluation;
    el.appendChild(kpis([["Windows classified", r.n_windows.toLocaleString(), `${r.per_window_ms} ms per window`], ["Mean confidence", pct(r.mean_confidence), "top-class probability"],
      ev ? ["Accuracy", pct(ev.accuracy), `${ev.n} labelled windows`] : ["Accuracy", "—", "no labels in file"],
      ["Activity changes", r.episodes.length, "episodes found"]]));
    const total = Math.max(...r.timeline.map((t) => t.end));
    const rows = [{ label: "Predicted", items: r.timeline }];
    if (r.truth_timeline) rows.push({ label: "Ground truth", items: r.truth_timeline });
    timeline(box(el, "Activity timeline (hover for details)", "card"), { rows, total });
    const g = grid(el, "g2");
    donut(box(g, "Time spent per activity"), { labels: r.distribution.map((d) => d.activity), values: r.distribution.map((d) => d.seconds), colors: r.distribution.map((d) => COLORS[d.activity]), center: fmtTime(r.distribution.reduce((a, d) => a + d.seconds, 0)), sub: "total", fmt: (v) => fmtTime(v) });
    const ep = box(g, "Activity log");
    ep.innerHTML = `<div class="tablewrap" style="max-height:280px"><table><tr><th>From</th><th>To</th><th>Activity</th><th>Conf.</th></tr>${r.episodes.slice(0, 200).map((e) =>
      `<tr><td>${fmtTime(e.start)}</td><td>${fmtTime(e.end)}</td><td>${pill(e.activity)}</td><td>${pct(e.conf, 0)}</td></tr>`).join("")}</table></div>`;
    if (ev) {
      const g2 = grid(el, "g2");
      heat(box(g2, "Confusion matrix (rows = truth, columns = predicted)"), { values: ev.confusion, rowNorm: true, showValues: true, rowLabels: ACT, colLabels: ACT, cell: 52, cellH: 36, labelW: 92, topH: 72 });
      const t = box(g2, "Per-activity scores");
      t.innerHTML = `<table><tr><th>Activity</th><th>Precision</th><th>Recall</th><th>F1</th><th>n</th></tr>${ev.per_class.map((p) =>
        `<tr><td>${pill(p.activity)}</td><td>${p.precision.toFixed(2)}</td><td>${p.recall.toFixed(2)}</td><td><b>${p.f1.toFixed(2)}</b></td><td class="muted">${p.support}</td></tr>`).join("")}</table>`;
    }
    const tb = box(el, `Window-by-window results${r.n_windows > r.table.length ? ` (first ${r.table.length})` : ""}`, "card");
    tb.innerHTML = `<div class="tablewrap"><table><tr><th>#</th><th>User</th><th>Time</th><th>Predicted</th><th>Confidence</th>${r.table[0] && "truth" in r.table[0] ? "<th>Truth</th>" : ""}<th>Probabilities</th></tr>${r.table.map((w) =>
      `<tr><td>${w.window}</td><td>${esc(w.user)}</td><td>${fmtTime(w.start)}–${fmtTime(w.end)}</td><td>${pill(w.activity)}</td><td>${pct(w.conf, 0)}</td>${"truth" in w ? `<td>${w.truth ? (w.truth === w.activity ? "✅ " : "❌ ") + esc(w.truth) : "—"}</td>` : ""}
      <td><div style="display:flex;height:10px;width:160px;border-radius:5px;overflow:hidden">${w.probs.map((p, i) => `<span title="${ACT[i]} ${pct(p, 0)}" style="width:${p * 100}%;background:${COLORS[ACT[i]]}"></span>`).join("")}</div></td></tr>`).join("")}</table></div>`;
  };

  function renderStep(n, res, el, summary) {
    el.innerHTML = "";
    const ctx = { x0: summary.excerpt_start_s, dx: 1 / (summary.fs || 20) };
    R[n](res, el, ctx);
    el.appendChild(h(`<div class="small muted" style="margin-top:10px">Step ran in ${res.seconds} s.</div>`));
  }

  window.SXSTEPS = { STEPS, renderStep, renderSummary, kpis };
})();
