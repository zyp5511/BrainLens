"use strict";

/* Event-locked mean and SEM panel for acquired voltage channels in the Reader. */
window.createEventAverage = function ({ host, context, getJSON, postJSON }) {
  const tr = (en, zh) => (window.brainlensI18n?.language === "zh-CN" ? zh : en);
  const COLORS = ["#2563eb", "#d97706", "#059669", "#dc2626"];
  const MAX_CHANNELS = 4;

  let ownerKey = "";
  let annotSerial = 0;
  let avgSerial = 0;
  let open = false;
  let origin = "acquisition";
  let selectedLabel = "";
  let selectedChannels = [];
  let preMs = "200";
  let postMs = "500";
  let baseline = true;
  let annotationsDoc = null;
  let annotLoading = false;
  let annotError = "";
  let avgDoc = null;
  let avgLoading = false;
  let avgError = "";

  const keyOf = c => (c ? JSON.stringify([c.case, c.recording, c.fingerprint, c.run_name ?? null, c.generation ?? null]) : "");
  const fmt = v => Number(Number(v).toPrecision(4)).toString();

  function voltageChannels(c) {
    return c ? (c.channels || []).filter(ch => ch.unit === "V") : [];
  }

  function add(parent, tag, text, className) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text !== undefined && text !== null) el.textContent = text;
    parent.append(el);
    return el;
  }

  function labelCounts() {
    if (!annotationsDoc) return [];
    const rows = origin === "local" ? (annotationsDoc.annotations || []) : (annotationsDoc.source_markers || []);
    const counts = new Map();
    for (const row of rows) {
      const name = row?.trial_type;
      if (typeof name === "string" && name.length) {
        counts.set(name, (counts.get(name) || 0) + 1);
      }
    }
    return [...counts.entries()].sort((a, b) => a[0].localeCompare(b[0]));
  }

  function ensureSelections(c) {
    const available = voltageChannels(c);
    const valid = available.map(ch => ch.id);
    selectedChannels = selectedChannels.filter(name => valid.includes(name)).slice(0, MAX_CHANNELS);
    if (!selectedChannels.length && valid.length) {
      const preferred = available.find(ch => ch.name === c.focus || ch.id === c.focus)?.id || valid[0];
      selectedChannels = [preferred];
    }
    const labels = labelCounts().map(([name]) => name);
    if (!labels.includes(selectedLabel)) {
      selectedLabel = labels[0] || "";
    }
  }

  function applyAnnotationRevision(doc, c) {
    if (origin === "local" && annotationsDoc?.revision !== doc?.revision) {
      ++avgSerial;
      avgDoc = null;
      avgError = "";
      avgLoading = false;
    }
    annotationsDoc = doc;
    ensureSelections(c);
  }

  async function loadAnnotations() {
    const c = context();
    if (!c || !open) return;
    const bound = keyOf(c);
    const req = ++annotSerial;
    annotLoading = true;
    annotError = "";
    render();
    try {
      const data = await getJSON("/api/review-annotations", {
        case: c.case,
        recording: c.recording,
      });
      if (req !== annotSerial || bound !== keyOf(context())) return;
      if (data.recording_fingerprint && data.recording_fingerprint !== c.fingerprint) {
        throw new Error(tr("The recording changed. Reload the reader.", "录制已变更，请重新加载阅片器。"));
      }
      applyAnnotationRevision(data, c);
    } catch (err) {
      if (req !== annotSerial || bound !== keyOf(context())) return;
      annotError = err?.message || String(err);
      applyAnnotationRevision(null, c);
    } finally {
      if (req === annotSerial && bound === keyOf(context())) {
        annotLoading = false;
        render();
      }
    }
  }

  async function computeAverage() {
    const c = context();
    if (!c) return;
    ensureSelections(c);
    if (!selectedLabel) {
      avgError = tr("Select an event label first.", "请先选择一个事件标签。");
      avgDoc = null;
      render();
      return;
    }
    if (!selectedChannels.length) {
      avgError = tr("Select at least one voltage channel.", "请至少选择一个电压通道。");
      avgDoc = null;
      render();
      return;
    }
    const preVal = Number(preMs);
    const postVal = Number(postMs);
    if (!Number.isFinite(preVal) || !Number.isFinite(postVal) || preVal < 0 || postVal < 0 || preVal + postVal <= 0) {
      avgError = tr("Enter valid non-negative pre/post ms with positive total duration.", "请输入有效的非负前/后毫秒数，且总时长大于 0。");
      avgDoc = null;
      render();
      return;
    }
    if (baseline && preVal <= 0) {
      avgError = tr("Baseline [-pre, 0) requires pre ms > 0.", "基线校正 [-pre, 0) 需要事件前时长 > 0 ms。");
      avgDoc = null;
      render();
      return;
    }

    const bound = keyOf(c);
    const req = ++avgSerial;
    avgLoading = true;
    avgError = "";
    render();
    try {
      const payload = {
        case: c.case,
        recording: c.recording,
        fingerprint: c.fingerprint,
        source: origin,
        label: selectedLabel,
        channels: selectedChannels.slice(0, MAX_CHANNELS),
        pre_ms: preVal,
        post_ms: postVal,
        baseline,
      };
      if (c.run_name) payload.run_name = c.run_name;
      const data = await postJSON("/api/event-average", payload);
      if (req !== avgSerial || bound !== keyOf(context())) return;
      if (data.recording_fingerprint !== c.fingerprint || data.recording !== c.recording) {
        throw new Error(tr("The recording changed. Reload the reader.", "录制已变更，请重新加载阅片器。"));
      }
      avgDoc = data;
    } catch (err) {
      if (req !== avgSerial || bound !== keyOf(context())) return;
      avgError = err?.message || String(err);
      avgDoc = null;
    } finally {
      if (req === avgSerial && bound === keyOf(context())) {
        avgLoading = false;
        render();
      }
    }
  }

  function renderChart(parent, doc) {
    const usable = (doc.series || []).filter(s => s.n_included > 0 && Array.isArray(s.mean_uv) && s.mean_uv.length > 0);
    if (!usable.length) {
      add(
        parent,
        "p",
        tr("No usable epochs for this event and selection (no waveform plotted).", "当前事件与通道无可用试次（不绘制零基线波形）。"),
        "hint"
      );
      return;
    }

    let minT = Infinity;
    let maxT = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const s of usable) {
      for (let i = 0; i < s.times_ms.length; i++) {
        const t = s.times_ms[i];
        const m = s.mean_uv[i];
        const sem = s.sem_uv ? s.sem_uv[i] : 0;
        if (t < minT) minT = t;
        if (t > maxT) maxT = t;
        if (m - sem < minY) minY = m - sem;
        if (m + sem > maxY) maxY = m + sem;
      }
    }
    if (!Number.isFinite(minT) || !Number.isFinite(maxT) || maxT <= minT) {
      minT = -doc.window.pre_ms;
      maxT = doc.window.post_ms;
    }
    minT = Math.min(minT, 0);
    maxT = Math.max(maxT, 0);
    const pad = Math.max((maxY - minY) * 0.1, 1e-6);
    minY -= pad;
    maxY += pad;

    const W = 560, H = 200, L = 52, R = 16, T = 14, B = 28;
    const plotW = W - L - R;
    const plotH = H - T - B;
    const xOf = t => L + ((t - minT) / Math.max(1e-9, maxT - minT)) * plotW;
    const yOf = y => T + ((maxY - y) / Math.max(1e-9, maxY - minY)) * plotH;

    const svgNS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.setAttribute("width", String(W));
    svg.setAttribute("height", String(H));
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", tr("Event-locked average waveform", "事件锁时平均波形"));
    svg.style.maxWidth = "100%";
    svg.style.height = "auto";
    svg.style.display = "block";

    function svgEl(tag, attrs, text) {
      const node = document.createElementNS(svgNS, tag);
      for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, String(v));
      if (text !== undefined) node.textContent = text;
      svg.append(node);
      return node;
    }

    // Axes frame
    svgEl("line", { x1: L, y1: T, x2: L, y2: T + plotH, stroke: "currentColor", "stroke-opacity": "0.35" });
    svgEl("line", { x1: L, y1: T + plotH, x2: L + plotW, y2: T + plotH, stroke: "currentColor", "stroke-opacity": "0.35" });

    // Horizontal 0 µV reference if in range
    if (minY <= 0 && maxY >= 0) {
      const y0 = yOf(0);
      svgEl("line", { x1: L, y1: y0.toFixed(2), x2: L + plotW, y2: y0.toFixed(2), stroke: "currentColor", "stroke-opacity": "0.2", "stroke-dasharray": "3 3" });
    }

    // Zero trigger vertical line (0 ms)
    if (minT <= 0 && maxT >= 0) {
      const x0 = xOf(0);
      svgEl("line", { x1: x0.toFixed(2), y1: T, x2: x0.toFixed(2), y2: T + plotH, stroke: "#dc2626", "stroke-width": "1.2", "stroke-dasharray": "4 3" });
      svgEl("text", { x: (x0 + 3).toFixed(2), y: T + 10, fill: "#dc2626", "font-size": "10" }, "0 ms");
    }

    // Y axis labels
    svgEl("text", { x: L - 4, y: T + 8, "text-anchor": "end", fill: "currentColor", "font-size": "10" }, `${fmt(maxY)} µV`);
    svgEl("text", { x: L - 4, y: T + plotH, "text-anchor": "end", fill: "currentColor", "font-size": "10" }, `${fmt(minY)} µV`);

    // X axis labels
    svgEl("text", { x: L, y: H - 6, "text-anchor": "start", fill: "currentColor", "font-size": "10" }, `${fmt(minT)} ms`);
    svgEl("text", { x: L + plotW, y: H - 6, "text-anchor": "end", fill: "currentColor", "font-size": "10" }, `${fmt(maxT)} ms`);

    // Series: SEM band + mean polyline
    usable.forEach(s => {
      const color = COLORS[doc.series.indexOf(s) % COLORS.length];
      if (Array.isArray(s.sem_uv) && s.sem_uv.length === s.mean_uv.length) {
        const upper = [];
        const lower = [];
        for (let i = 0; i < s.times_ms.length; i++) {
          const x = xOf(s.times_ms[i]).toFixed(2);
          upper.push(`${x},${yOf(s.mean_uv[i] + s.sem_uv[i]).toFixed(2)}`);
          lower.push(`${x},${yOf(s.mean_uv[i] - s.sem_uv[i]).toFixed(2)}`);
        }
        svgEl("polygon", {
          points: upper.concat(lower.reverse()).join(" "),
          fill: color,
          "fill-opacity": "0.18",
          stroke: "none",
        });
      }
      const pts = s.times_ms.map((t, i) => `${xOf(t).toFixed(2)},${yOf(s.mean_uv[i]).toFixed(2)}`).join(" ");
      svgEl("polyline", {
        points: pts,
        fill: "none",
        stroke: color,
        "stroke-width": "1.6",
      });
    });

    parent.append(svg);

  }

  function renderCounts(parent, doc) {
    const list = add(parent, "div");
    list.style.display = "flex";
    list.style.flexDirection = "column";
    list.style.gap = "4px";
    list.style.marginTop = "6px";

    (doc.series || []).forEach((s, idx) => {
      const row = add(list, "div", null, "row-inline");
      const swatch = add(row, "span", "■");
      swatch.style.color = COLORS[idx % COLORS.length];
      add(row, "strong", s.channel_name);
      add(row, "small", `${fmt(s.sfreq_hz)} Hz`);
      const nText = tr(
        `N=${s.n_included}/${s.n_total}`,
        `N=${s.n_included}/${s.n_total}`
      );
      add(row, "span", nText);
      if (s.n_included === 1) {
        add(row, "small", tr("SEM undefined (N=1)", "SEM 未定义 (N=1)"));
      } else if (s.n_included === 0) {
        add(row, "small", tr("No usable epochs", "无可用试次"));
      }
      const r = s.rejected || {};
      const parts = [];
      if (r.edge) parts.push(tr(`edge:${r.edge}`, `边界:${r.edge}`));
      if (r.gap) parts.push(tr(`gap:${r.gap}`, `缺口:${r.gap}`));
      if (r.bad_marker) parts.push(tr(`bad:${r.bad_marker}`, `BAD:${r.bad_marker}`));
      if (r.qc_invalid) parts.push(tr(`qc:${r.qc_invalid}`, `质控:${r.qc_invalid}`));
      if (r.nonfinite) parts.push(tr(`nonfinite:${r.nonfinite}`, `非有限值:${r.nonfinite}`));
      if (parts.length) {
        add(row, "small", tr(`Rejected (${parts.join(", ")})`, `已剔除 (${parts.join(", ")})`));
      }
    });
  }

  function render() {
    const c = context();
    host.replaceChildren();
    if (!c) {
      host.hidden = true;
      return;
    }
    host.hidden = false;
    ensureSelections(c);

    const details = add(host, "details");
    details.open = open;
    add(details, "summary", tr("Event-locked average", "事件锁时平均"));
    details.addEventListener("toggle", () => {
      if (!host.contains(details) || details.open === open) return;
      open = details.open;
      if (open && !annotationsDoc && !annotLoading) {
        loadAnnotations();
      } else {
        render();
      }
    });

    if (!open) return;

    const body = add(details, "div");
    body.style.padding = "6px 0";

    // Row 1: Origin + Event label
    const row1 = add(body, "div", null, "row-inline");
    const originLabel = add(row1, "label", tr("Origin ", "来源 "));
    const originSel = add(originLabel, "select");
    originSel.append(
      new Option(tr("Acquisition", "采集标记"), "acquisition"),
      new Option(tr("Local", "本地标注"), "local")
    );
    originSel.value = origin;
    originSel.addEventListener("change", () => {
      origin = originSel.value;
      inputsChanged();
      ensureSelections(c);
      render();
    });

    const labelWrap = add(row1, "label", tr("Event ", "事件 "));
    const labelSel = add(labelWrap, "select");
    const counts = labelCounts();
    if (!counts.length) {
      labelSel.append(new Option(annotLoading ? tr("Loading…", "加载中…") : tr("No labels", "无标签"), ""));
      labelSel.disabled = true;
    } else {
      for (const [name, count] of counts) {
        labelSel.append(new Option(`${name} (${count})`, name));
      }
      labelSel.value = selectedLabel;
    }
    labelSel.addEventListener("change", () => {
      selectedLabel = labelSel.value;
      inputsChanged();
    });

    const reloadBtn = add(row1, "button", tr("Reload labels", "刷新标签"), "btn btn-xs");
    reloadBtn.type = "button";
    reloadBtn.disabled = annotLoading;
    reloadBtn.addEventListener("click", () => loadAnnotations());

    // Row 2: Pre/Post ms + Baseline + Compute
    const row2 = add(body, "div", null, "row-inline");
    const preWrap = add(row2, "label", tr("Pre (ms) ", "事件前 (ms) "));
    const preInput = add(preWrap, "input");
    preInput.type = "number";
    preInput.min = "0";
    preInput.max = "5000";
    preInput.step = "10";
    preInput.value = preMs;
    preInput.style.width = "5.5em";
    preInput.addEventListener("input", () => { preMs = preInput.value; inputsChanged(); });

    const postWrap = add(row2, "label", tr("Post (ms) ", "事件后 (ms) "));
    const postInput = add(postWrap, "input");
    postInput.type = "number";
    postInput.min = "0";
    postInput.max = "5000";
    postInput.step = "10";
    postInput.value = postMs;
    postInput.style.width = "5.5em";
    postInput.addEventListener("input", () => { postMs = postInput.value; inputsChanged(); });

    const baseWrap = add(row2, "label");
    const baseCheck = add(baseWrap, "input");
    baseCheck.type = "checkbox";
    baseCheck.checked = baseline;
    baseWrap.append(" ", tr("Baseline [−pre, 0)", "基线 [−pre, 0)"));
    baseCheck.addEventListener("change", () => { baseline = baseCheck.checked; inputsChanged(); });

    const runBtn = add(row2, "button", avgLoading ? tr("Computing…", "计算中…") : tr("Compute", "计算"), "btn btn-xs");
    runBtn.type = "button";
    runBtn.disabled = avgLoading || !selectedLabel || !selectedChannels.length;
    runBtn.addEventListener("click", () => computeAverage());

    // Row 3: Voltage channel selector (1..4)
    const chList = voltageChannels(c);
    const chBox = add(body, "div", null, "row-inline");
    chBox.style.flexWrap = "wrap";
    add(chBox, "small", tr(`Channels (1–${MAX_CHANNELS}):`, `通道 (1–${MAX_CHANNELS}):`));
    if (!chList.length) {
      add(chBox, "small", tr("No acquired voltage channels.", "无原始电压通道。"), "hint");
    } else {
      for (const ch of chList) {
        const lbl = add(chBox, "label");
        const cb = add(lbl, "input");
        cb.type = "checkbox";
        cb.value = ch.name;
        const checked = selectedChannels.includes(ch.id);
        cb.checked = checked;
        cb.disabled = !checked && selectedChannels.length >= MAX_CHANNELS;
        lbl.append(" ", ch.name);
        cb.addEventListener("change", () => {
          if (cb.checked) {
            if (!selectedChannels.includes(ch.id) && selectedChannels.length < MAX_CHANNELS) {
              selectedChannels = [...selectedChannels, ch.id];
            }
          } else {
            selectedChannels = selectedChannels.filter(n => n !== ch.id);
          }
          inputsChanged();
          render();
        });
      }
    }

    // Status / errors
    if (annotError) {
      add(body, "p", annotError, "hint");
    }
    const results = add(body, "div");
    if (avgError) add(results, "p", avgError, "hint");
    if (avgDoc) {
      renderChart(results, avgDoc);
      renderCounts(results, avgDoc);
      if (avgDoc.qc?.status === "partial") {
        add(results, "p", tr("Saved QC is incomplete. Only verified channel intervals were excluded.", "分析分支的质控记录不完整，仅剔除了可核实的通道时间段。"), "hint");
      } else if (avgDoc.run_name && avgDoc.qc?.status !== "available") {
        add(results, "p", tr("Saved run QC unavailable for this average.", "本次平均未使用分析分支的质控结果。"), "hint");
      }
    }

    function inputsChanged() {
      ++avgSerial;
      avgLoading = false;
      avgDoc = null;
      avgError = "";
      results.replaceChildren();
      runBtn.textContent = tr("Compute", "计算");
      runBtn.disabled = !selectedLabel || !selectedChannels.length;
    }
  }

  function reset() {
    ownerKey = "";
    annotSerial += 1;
    avgSerial += 1;
    annotationsDoc = null;
    annotLoading = false;
    annotError = "";
    avgDoc = null;
    avgLoading = false;
    avgError = "";
    selectedLabel = "";
    selectedChannels = [];
    render();
  }

  function sync() {
    const c = context();
    const nextKey = keyOf(c);
    if (!c) {
      reset();
      return;
    }
    if (nextKey !== ownerKey) {
      ownerKey = nextKey;
      annotSerial += 1;
      avgSerial += 1;
      annotationsDoc = null;
      annotLoading = false;
      annotError = "";
      avgDoc = null;
      avgLoading = false;
      avgError = "";
      selectedLabel = "";
      selectedChannels = [];
      if (open) {
        loadAnnotations();
      }
    }
    render();
  }

  function updateAnnotations(doc) {
    const c = context();
    if (!doc || !c || doc.case !== c.case || doc.recording !== c.recording ||
        doc.recording_fingerprint !== c.fingerprint || keyOf(c) !== ownerKey) return;
    if (annotationsDoc?.revision === doc.revision) return;
    ++annotSerial;
    applyAnnotationRevision(doc, c);
    annotError = "";
    annotLoading = false;
    if (open) render();
  }

  render();
  return { sync, reset, updateAnnotations };
};
