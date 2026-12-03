"use strict";

window.createMorphologyReview = function ({element, getJSON, postJSON, context, selection, jump, identity, operationId}) {
  const tr = (en, zh) => window.brainlensI18n.language === "zh-CN" ? zh : en;
  const verdictLabel = key => ({confirm: tr("Confirm", "确认"), artifact: tr("Artifact", "伪迹"),
    uncertain: tr("Uncertain", "不确定")})[key];
  const seconds = n => Number(n.toFixed(4)).toString();
  const keyFor = c => c && JSON.stringify([c.case, c.recording, c.fingerprint, c.epoch]);
  const running = s => s === current && s.key === keyFor(context());
  let current = null;

  function add(parent, tag, label = "") {
    const el = document.createElement(tag);
    el.textContent = label;
    parent.append(el);
    return el;
  }
  function button(parent, label, action) {
    const b = add(parent, "button", label);
    b.type = "button";
    b.className = "btn btn-xs";
    b.addEventListener("click", action);
    return b;
  }
  function labelFor(row) {
    return `${row.recording} · ${row.channel} · ${seconds(row.start_seconds)}–${seconds(row.end_seconds)} s`;
  }
  function clear() {
    current = null;
    element.replaceChildren();
    element.hidden = true;
  }

  function preview(parent, values, scale) {
    if (!values?.length) return;
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 135 34");
    svg.setAttribute("width", "135"); svg.setAttribute("height", "34");
    svg.setAttribute("aria-hidden", "true");
    const line = document.createElementNS(svg.namespaceURI, "polyline");
    line.setAttribute("fill", "none"); line.setAttribute("stroke", "currentColor");
    line.setAttribute("stroke-width", "1.35");
    line.setAttribute("points", values.map((v, i) =>
      `${(1 + 133 * i / Math.max(1, values.length - 1)).toFixed(2)},${(17 - 15 * v / scale).toFixed(2)}`).join(" "));
    svg.append(line); parent.append(svg);
  }

  function render(s) {
    if (!running(s)) return;
    element.replaceChildren();
    element.hidden = false;
    const titleBar = add(element, "div");
    titleBar.className = "row-inline";
    add(titleBar, "strong", s.manual ? tr("Mark a waveform", "人工标记波形") :
      s.focused ? tr("Review matched waveform", "复核匹配波形") : tr("Similar waveforms", "相似波形"));
    button(titleBar, tr("Close", "关闭"), clear);
    const template = s.result?.template || s.template;
    const intro = add(element, "div");
    intro.className = "row-inline";
    add(intro, "span", (s.manual ? "" : tr("Template · ", "模板 · ")) + labelFor(template));
    add(intro, "small", [template.channel_space === "run_derived" ? tr("Run montage", "分析导联") : tr("Acquired", "原始采集"),
      template.reference, template.run_name].filter(Boolean).join(" · "));
    const candidates = s.manual ? [s.template] : s.result?.candidates || [];
    let scale = 1;
    for (const row of [template, ...candidates]) {
      for (const value of row.preview_uv || []) if (Number.isFinite(value)) scale = Math.max(scale, Math.abs(value));
    }
    if (template.preview_uv?.length) {
      preview(intro, template.preview_uv, scale);
      add(intro, "small", `±${seconds(scale)} µV`);
    }
    if (!s.manual && !s.focused) {
      const filters = add(element, "details");
      filters.open = s.filtersOpen;
      add(filters, "summary", tr("Recordings and search settings", "录制和检索设置"));
      filters.addEventListener("toggle", () => { if (running(s)) s.filtersOpen = filters.open; });
      const opts = add(filters, "div");
      opts.className = "row-inline";
      for (const name of s.recordings) {
        const label = add(opts, "label");
        const check = add(label, "input");
        check.type = "checkbox"; check.checked = s.targets.has(name); check.value = name;
        check.disabled = name === s.template.recording || s.saving;
        label.append(" ", name);
        check.addEventListener("change", () => {
          if (check.checked) s.targets.add(name); else s.targets.delete(name);
        });
      }
      const minLabel = add(opts, "label", tr("Minimum correlation ", "最低相关系数 "));
      const threshold = add(minLabel, "input");
      threshold.type = "number"; threshold.min = ".001"; threshold.max = "1"; threshold.step = "any";
      threshold.value = s.threshold; threshold.style.width = "5.5em"; threshold.required = true;
      threshold.addEventListener("input", () => { s.threshold = threshold.value; });
      button(opts, tr("Search again", "重新检索"), () => {
        if (threshold.reportValidity()) search(s);
      }).disabled = s.saving;
    }
    const message = typeof s.message === "function" ? s.message() : s.message;
    const status = add(element, "p", message);
    status.className = "hint"; status.setAttribute("role", "status"); status.dataset.morphStatus = "";
    if (!s.manual && !s.focused && s.result) {
      status.textContent = message || tr(
        `${candidates.length} candidates · ${s.result.searched_recordings.length} recordings searched`,
        `${candidates.length} 个候选 · 已检索 ${s.result.searched_recordings.length} 段录制`);
      if (s.result.skipped_recordings?.length) {
        const skipped = add(element, "details");
        add(skipped, "summary", tr("Skipped recordings", "已跳过的录制"));
        const list = add(skipped, "ul");
        s.result.skipped_recordings.forEach(item => add(list, "li", `${item.recording} · ${item.message || item.reason}`));
      }
    }
    if (!candidates.length) return;
    const selectedControls = add(element, "div");
    selectedControls.className = "row-inline";
    const counter = add(selectedControls, "span");
    const verdicts = ["confirm", "artifact", "uncertain"].map(verdict => {
      const b = button(selectedControls, verdictLabel(verdict), () => save(s, verdict));
      b.dataset.verdict = verdict;
      return b;
    });
    const update = () => {
      counter.textContent = tr(`Selected: ${s.selected.size}`, `已选 ${s.selected.size} 项`);
      verdicts.forEach(b => { b.disabled = !s.selected.size || s.saving; });
    };
    update();
    const holder = add(element, "div");
    holder.className = "evidence-scroll";
    const table = add(holder, "table");
    table.className = "clin-table";
    const head = add(add(table, "thead"), "tr");
    const toggleAll = add(add(head, "th"), "input");
    toggleAll.type = "checkbox"; toggleAll.checked = s.selected.size === candidates.length;
    toggleAll.indeterminate = s.selected.size > 0 && s.selected.size < candidates.length;
    toggleAll.disabled = s.saving;
    toggleAll.setAttribute("aria-label", tr("Select all listed intervals", "选择列出的全部时间窗"));
    add(head, "th", tr("Recording / channel / interval", "录制 / 通道 / 时间窗"));
    if (!s.manual) { add(head, "th", tr("Correlation", "相关系数")); add(head, "th", tr("Waveform", "波形")); }
    add(head, "th", tr("Your review", "您的判断"));
    const body = add(table, "tbody");
    const checks = [];
    for (const row of candidates) {
      const id = row.id || "selection";
      const line = add(body, "tr");
      const check = add(add(line, "td"), "input");
      check.type = "checkbox"; check.checked = s.selected.has(id); check.disabled = s.saving;
      check.setAttribute("aria-label", labelFor(row));
      checks.push([id, check]);
      check.addEventListener("change", () => {
        if (check.checked) s.selected.add(id); else s.selected.delete(id);
        toggleAll.checked = s.selected.size === candidates.length;
        toggleAll.indeterminate = s.selected.size > 0 && s.selected.size < candidates.length;
        update();
      });
      const open = button(add(line, "td"), labelFor(row), async () => {
        if (!running(s)) return;
        const from = context(), actor = identity();
        try {
          const opened = await jump(row);
          const to = context();
          if (opened && !current && !s.manual && to?.case === from.case && to.recording !== from.recording &&
              to.recording === row.recording && to.fingerprint === row.recording_fingerprint &&
              actor.author === identity().author && actor.role === identity().role) {
            // Rebind only the deliberately opened match to the verified target. All old search controls stay cleared.
            current = {...s, key: keyFor(to), focused: true, message: "", saving: false,
              result: {...s.result, candidates: [row]}, selected: new Set([row.id])};
            render(current);
          }
        }
        catch (error) { if (running(s)) { s.message = error.message; render(s); } }
      });
      open.className = "evidence-contact";
      if (!s.manual) {
        add(line, "td", row.score.toFixed(3));
        preview(add(line, "td"), row.preview_uv, scale);
      }
      add(line, "td", s.saved.has(id) ? verdictLabel(s.saved.get(id)) : "—");
    }
    toggleAll.addEventListener("change", () => {
      s.selected.clear();
      for (const [id, check] of checks) {
        check.checked = toggleAll.checked;
        if (check.checked) s.selected.add(id);
      }
      update();
    });
  }

  async function search(s) {
    if (!running(s) || s.saving) return;
    const seq = ++s.query;
    const fresh = () => running(s) && s.query === seq;
    const source = s.template;
    s.result = null;
    s.selected.clear(); s.saved.clear();
    s.message = () => tr("Searching waveforms…", "正在检索波形…");
    render(s);
    try {
      let job = await postJSON("/api/jobs/similar-waveforms", {
        case: s.case, recording: source.recording, recording_fingerprint: source.recording_fingerprint,
        channel: source.channel, start_seconds: source.start_seconds, end_seconds: source.end_seconds,
        reference_run: source.run_name, analysis_signature: source.analysis_signature,
        target_recordings: [...s.targets], min_score: Number(s.threshold),
      });
      while (fresh() && job.job_id && !["complete", "failed"].includes(job.status)) {
        await new Promise(resolve => setTimeout(resolve, 300));
        if (!fresh()) return;
        job = await getJSON(`/api/jobs/${encodeURIComponent(job.job_id)}`);
      }
      if (!fresh()) return;
      if (job.status === "failed") throw new Error(job.error?.message || job.detail);
      const doc = job.result;
      if (doc?.case !== s.case || doc.template?.recording_fingerprint !== source.recording_fingerprint ||
          doc.template.recording !== source.recording || doc.template.channel_id !== source.channel_id ||
          doc.template.channel_space !== source.channel_space ||
          (source.analysis_signature && doc.template.analysis_signature !== source.analysis_signature)) {
        throw new Error(tr("The template changed. Select the waveform again.", "模板已改变，请重新选择波形。"));
      }
      s.result = doc; s.jobId = job.job_id; s.message = "";
    } catch (error) {
      if (!fresh()) return;
      s.message = error.message;
    }
    render(s);
  }

  async function save(s, verdict) {
    if (!running(s) || s.saving || !s.selected.size) return;
    const { role, author } = identity();
    const rows = (s.manual ? [s.template] : s.result?.candidates || []).filter(row => s.selected.has(row.id || "selection"));
    if (!rows.length) return;
    const items = rows.map(row => {
      const id = row.id || "selection", attemptKey = JSON.stringify([id, verdict, role, author]);
      if (!s.operations.has(attemptKey)) s.operations.set(attemptKey, operationId());
      return {
        recording: row.recording, recording_fingerprint: row.recording_fingerprint, channel: row.channel,
        channel_id: row.channel_id, reference: row.reference, channel_space: row.channel_space,
        run_name: row.run_name, analysis_signature: row.analysis_signature,
        start_seconds: row.start_seconds, end_seconds: row.end_seconds, verdict, role, author,
        candidate_id: row.id || null, score: row.score ?? null,
        job_id: s.manual ? null : s.jobId,
        source: s.manual ? "manual_selection" : "morphology_search", operation_id: s.operations.get(attemptKey),
      };
    });
    s.saving = true;
    s.message = () => tr("Saving your review…", "正在保存判断…");
    render(s);
    try {
      await postJSON("/api/manual-events", {case: s.case, items});
      if (!running(s)) return;
      const reviewer = identity();
      if (reviewer.role !== role || reviewer.author !== author) { clear(); return; }
      rows.forEach(row => {
        const id = row.id || "selection";
        s.saved.set(id, verdict);
        // Only retries of an unacknowledged write reuse the operation id.
        for (const choice of ["confirm", "artifact", "uncertain"]) s.operations.delete(JSON.stringify([id, choice, role, author]));
      });
      s.selected.clear();
      s.message = () => tr(`Saved ${rows.length} reviewed intervals.`, `已保存 ${rows.length} 条人工复核。`);
    } catch (error) {
      if (running(s)) s.message = error.message;
    } finally {
      if (running(s)) { s.saving = false; render(s); }
    }
  }

  function begin(manual) {
    clear();
    const scope = context(), sel = selection();
    if (!scope) return;
    if (!sel || sel.recording_fingerprint !== scope.fingerprint || !sel.channel_id ||
        !Number.isFinite(sel.start_seconds) || !Number.isFinite(sel.end_seconds) || sel.start_seconds >= sel.end_seconds) {
      element.hidden = false;
      element.textContent = tr("Select a time interval on a channel first.", "请先在通道上框选一段波形。");
      return;
    }
    const template = {...sel, recording: scope.recording, run_name: sel.reference_run || null};
    const s = {
      key: keyFor(scope), case: scope.case, template, manual, selected: new Set(manual ? ["selection"] : []),
      recordings: [...new Set([scope.recording, ...scope.recordings])], targets: new Set([scope.recording]),
      threshold: ".75", filtersOpen: false, query: 0, result: null, saved: new Map(), operations: new Map(),
      saving: false, message: "",
    };
    current = s;
    if (manual) render(s); else search(s);
    element.scrollIntoView({block: "nearest"});
  }
  document.addEventListener("brainlens-languagechange", () => { if (current && running(current)) render(current); });
  return {find: () => begin(false), mark: () => begin(true), clear};
};
