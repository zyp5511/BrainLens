/* Read-only Welch power spectrum of acquired channels with the current run's saved QC. */
window.createReaderSpectrumPanel = function ({ context, getJSON, jump }) {
  const { t } = window.brainlensI18n;
  const el = id => document.getElementById(id);
  const panel = el("spectrumPanel"), summary = el("spectrumSummary"), status = el("spectrumStatus");
  const contextLine = el("spectrumContext"), content = el("spectrumContent"), canvas = el("spectrumCanvas");
  const readout = el("spectrumReadout"), qcBody = el("spectrumQcBody"), qcHead = el("spectrumQcHead");
  const pickA = el("spectrumChannelA"), pickB = el("spectrumChannelB"), mode = el("spectrumWindowMode");
  const custom = el("spectrumCustomWindow"), startInput = el("spectrumStart"), endInput = el("spectrumEnd");
  const resolution = el("spectrumResolution"), range = el("spectrumRange"), sort = el("spectrumSort");
  const LEFT = 54, RIGHT_PAD = 14, OVERLAY = "#f59e0b";
  let owner = "", sourceKey = "", serial = 0, shown = "", pending = "", optionsKey = "";
  let doc = null, loading = false, error = "", hover = null, chosenA = false;
  const keyOf = c => c ? JSON.stringify([c.case, c.recording, c.fingerprint, c.run_name ?? null]) : "";
  const fresh = n => n === serial && owner === keyOf(context());
  const num = v => Number(Number(v).toPrecision(4)).toString();
  const seconds = v => num(Number(v).toFixed(3));
  const reasonText = code => ({ unsupported_unit: t("Unsupported unit"), no_acquired_samples: t("No acquired samples"),
    insufficient_data: t("Insufficient data"), native_unavailable: t("Native samples unavailable") })[code] || code;

  function add(parent, tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    parent.append(node);
    return node;
  }

  function channels() {
    const c = context();
    return c ? (c.channels || []).filter(ch => ch.unit === "V") : [];
  }

  function fillSelects() {
    const list = channels(), next = list.map(ch => ch.id).join("\n");
    if (next === optionsKey) return;
    optionsKey = next;
    pickA.replaceChildren(...list.map(ch => new Option(ch.name, ch.name)));
    pickB.replaceChildren(new Option(t("None"), ""), ...list.map(ch => new Option(ch.name, ch.name)));
    chosenA = false;
    if (context()) pickA.value = channelA(context());
  }

  // Channel A follows the reader focus until the reader picks one explicitly.
  function channelA(c) {
    const list = channels(), name = chosenA ? pickA.value : c.focus;
    return list.some(ch => ch.name === name) ? name : (list[0]?.name || "");
  }

  function windowParams(c) {
    if (mode.value !== "custom") return { start_seconds: c.start, end_seconds: Math.min(c.duration, c.start + c.seconds) };
    if (!startInput.reportValidity() || !endInput.reportValidity()) return null;
    const a = startInput.valueAsNumber, b = endInput.valueAsNumber, max = doc?.limits.max_window_seconds ?? 60;
    if (!(a < b) || a < 0 || b > c.duration || b - a > max) {
      throw new Error(t("Enter a window inside 0–{duration} s that is at most {max} s long.", { duration: num(c.duration), max }));
    }
    return { start_seconds: a, end_seconds: b };
  }

  async function load() {
    const c = context();
    if (!c || !panel.open) return;
    let params;
    try { params = windowParams(c); } catch (e) { error = e.message; doc = null; render(); return; }
    if (!params) { error = t("Enter both a window start and an end."); render(); return; }
    const primary = channelA(c);
    // A rebuilt or refocused list must show the channel that is really plotted.
    if (!chosenA) pickA.value = primary;
    const names = [...new Set([primary, pickB.value].filter(Boolean))];
    const signature = JSON.stringify([keyOf(c), names, resolution.value, params]);
    if (signature === shown || signature === pending) return;
    const request = ++serial, bound = keyOf(c);
    pending = signature;
    loading = true; error = ""; render();
    try {
      const data = await getJSON("/api/spectrum", { case: c.case, recording: c.recording, run_name: c.run_name,
        channels: names.join(","), resolution_hz: resolution.value, ...params });
      if (!fresh(request) || bound !== keyOf(context())) return;
      if (data.recording_fingerprint !== c.fingerprint || data.recording !== c.recording) {
        throw new Error(t("The recording changed. Reload the reader."));
      }
      doc = data; shown = signature;
    } catch (e) {
      if (!fresh(request)) return;
      error = e.message; doc = null;
    } finally {
      if (request === serial) pending = "";
      if (fresh(request)) { loading = false; render(); }
    }
  }

  function ratioText(ratio, hz) {
    return ratio == null ? t("Not measured") : t("{ratio}× at {hz} Hz", { ratio: num(ratio), hz: num(hz) });
  }

  function renderTable() {
    qcHead.replaceChildren();
    qcBody.replaceChildren();
    const rows = [...doc.table];
    if (sort.value === "window") {
      rows.sort((x, y) => ((x.line_noise_window_ratio == null) - (y.line_noise_window_ratio == null))
        || (y.line_noise_window_ratio ?? 0) - (x.line_noise_window_ratio ?? 0) || x.position - y.position);
    } else if (sort.value === "name") rows.sort((x, y) => x.position - y.position);
    const head = add(qcHead, "tr");
    add(head, "th", "", t("Channel"));
    for (const detail of [t("Saved QC"), t("This window")]) add(add(head, "th", "", t("Line noise")), "small", "", detail);
    add(head, "th", "", t("Flags"));
    add(head, "th", "", t("Analyzed (s)"));
    for (const row of rows) {
      const line = add(qcBody, "tr", "row-link spectrum-row");
      line.dataset.channel = row.channel_name;
      if (row.channel_name === doc.spectra[0]?.channel_name) line.classList.add("is-current");
      const center = seconds((doc.window.start_seconds + doc.window.end_seconds) / 2);
      const open = add(add(line, "td"), "button", "evidence-contact", row.channel_name);
      open.type = "button";
      open.title = t("Open {channel} at {time} s in the reader", { channel: row.channel_name, time: center });
      open.addEventListener("click", event => { event.stopPropagation(); activate(row); });
      line.addEventListener("click", () => activate(row));
      add(line, "td", "mono-meta", !row.assessed ? t("Not assessed") : ratioText(row.line_noise_saved_ratio, row.line_noise_saved_peak_hz));
      const measured = Object.entries(row.line_noise_window || {}).filter(([, ratio]) => ratio != null)
        .sort((x, y) => y[1] - x[1])[0];
      add(line, "td", "mono-meta", measured ? ratioText(measured[1], measured[0]) : row.status === "ok" ? "—" : reasonText(row.reason));
      const flags = add(line, "td", "spectrum-flags");
      const badges = [];
      if (row.flat === true) badges.push(t("Flat"));
      if (row.amplitude_warning === true) badges.push(t("Amplitude warning"));
      if (row.invalid_seconds_in_window > 0) badges.push(t("Invalid {seconds} s", { seconds: seconds(row.invalid_seconds_in_window) }));
      if (row.status !== "ok") badges.push(reasonText(row.reason));
      for (const badge of badges.length ? badges : ["—"]) add(flags, "span", "spectrum-badge", badge);
      add(line, "td", "mono-meta", row.status === "ok" ? seconds(row.analyzed_seconds) : "—");
    }
  }

  function qcNotes(notes) {
    const qc = doc.qc, run = qc.run_name;
    if (qc.status === "available") {
      const spans = qc.assessed_spans_seconds ?? (qc.assessed_seconds ? [qc.assessed_seconds] : []);
      const span = spans.map(([a, b]) => `${seconds(a)}–${seconds(b)}`).join(", ") || "—";
      notes.push(t("Saved QC · run {run} · {source} · assessed {span} s", { run, source: qc.source, span }));
    } else if (qc.status === "no_run") notes.push(t("No saved QC for run {run}. Channels are listed as not assessed.", { run }));
    else if (qc.status === "run_recording_mismatch") notes.push(t("Saved QC belongs to an earlier recording snapshot and is withheld."));
    else if (qc.status === "missing") notes.push(t("Saved QC artifact is missing for run {run}.", { run }));
    else notes.push(t("Saved QC could not be read ({reason}).", { reason: qc.reason }));
    if (qc.unmapped_channel_count) notes.push(t("{count} saved QC entries match no acquired channel and are not shown.", { count: qc.unmapped_channel_count }));
    const reference = doc.montage.run_reference_mode;
    if (reference && reference !== "original") {
      notes.push(t("Run {run} analyzed a {mode} montage. Spectra and QC here are acquired contacts only.",
        { run: doc.montage.run_name, mode: t(reference) }));
    }
  }

  function emptyText() {
    const states = new Set(doc.channels.filter(ch => doc.spectra.length === 0 || !doc.spectra.some(s => s.channel_id === ch.channel_id))
      .map(ch => ch.status));
    if (!doc.pieces.length || (states.size === 1 && states.has("no_acquired_samples"))) {
      return t("No acquired samples in this window: it lies inside a recording gap.");
    }
    return t("No spectrum available for the selected channels in this window.");
  }

  function render() {
    status.textContent = loading ? t("Loading spectrum…") : error;
    content.hidden = !doc;
    content.classList.toggle("is-loading", loading);
    contextLine.replaceChildren();
    qcHead.replaceChildren();
    qcBody.replaceChildren();
    if (!doc) { summary.textContent = ""; draw(); return; }
    const w = doc.window, first = doc.spectra[0], notes = [];
    if (first) notes.push(t("Acquired · Welch · Hann · 50% overlap · {resolution} Hz", { resolution: num(first.resolution_hz) }));
    notes.push(t("{start}–{end} s · {acquired} s acquired in {pieces} piece(s)", {
      start: seconds(w.start_seconds), end: seconds(w.end_seconds), acquired: seconds(doc.acquired_seconds), pieces: doc.pieces.length }));
    if (w.clipped) notes.push(t("Window clipped to the recording."));
    for (const gap of doc.gaps) notes.push(`${t("Gap")} ${seconds(gap.start_seconds)}–${seconds(gap.end_seconds)} s`);
    if (doc.resolution.reduced) notes.push(t("Resolution reduced to fit the longest recorded piece."));
    const short = first ? first.pieces.filter(piece => !piece.segments).length : 0;
    if (short) notes.push(t("{count} piece(s) shorter than one segment excluded", { count: short }));
    if (first?.nonfinite_samples) notes.push(t("{count} nonfinite samples excluded", { count: first.nonfinite_samples }));
    qcNotes(notes);
    for (const note of notes) add(contextLine, "span", "spectrum-note", note);
    const top = doc.table.find(row => row.line_noise_saved_ratio != null);
    summary.textContent = top ? t("{channel} · {ratio}× at {hz} Hz", { channel: top.channel_name, ratio: num(top.line_noise_saved_ratio), hz: num(top.line_noise_saved_peak_hz) })
      : t("Acquired spectra · no saved line-noise QC");
    if (!loading && !error && !first) status.textContent = emptyText();
    renderTable();
    draw();
  }

  function activate(row) {
    if (!context()) return;
    if (channels().some(ch => ch.name === row.channel_name)) { pickA.value = row.channel_name; chosenA = true; }
    const center = doc ? (doc.window.start_seconds + doc.window.end_seconds) / 2 : 0;
    return Promise.resolve()
      .then(() => jump(row.channel_name, center))
      .catch(e => { if (owner === keyOf(context())) { error = e.message; render(); } })
      .then(() => load());
  }

  function ticks(low, high) {
    const found = [];
    for (let decade = 10 ** Math.floor(Math.log10(low)); decade <= high; decade *= 10) {
      for (const multiple of [1, 2, 5]) if (multiple * decade >= low && multiple * decade <= high) found.push(multiple * decade);
    }
    return found;
  }

  // One definition of the plotted frequency span for drawing, the pointer and the keyboard.
  function bounds() {
    const first = doc.spectra[0];
    const fMin = Math.max(0.5, first.resolution_hz);
    let fMax = range.value === "line" ? Math.min(70, first.nyquist_hz)
      : range.value === "limit" ? Math.min(first.lowpass_hz ?? first.nyquist_hz, first.nyquist_hz) : first.nyquist_hz;
    if (!(fMax > fMin)) fMax = fMin * 2;
    return { fMin, fMax };
  }

  function draw() {
    readout.textContent = "";
    if (!doc || content.hidden || !canvas.clientWidth) return;
    const first = doc.spectra[0];
    const width = canvas.clientWidth, height = canvas.clientHeight, dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    const css = getComputedStyle(canvas);
    const surface = css.getPropertyValue("--bg-surface").trim() || "#ffffff";
    const ink = css.getPropertyValue("--ink-1").trim() || "#374151";
    const faint = css.getPropertyValue("--ink-3").trim() || "#9ca3af";
    const accent = css.getPropertyValue("--accent").trim() || "#1d4ed8";
    const left = LEFT, right = width - RIGHT_PAD, top = 14, bottom = height - 28;
    ctx.fillStyle = surface;
    ctx.fillRect(0, 0, width, height);
    ctx.font = "11px system-ui";
    ctx.textBaseline = "middle";
    if (!first) {
      ctx.fillStyle = ink;
      ctx.textAlign = "center";
      ctx.fillText(emptyText(), (left + right) / 2, (top + bottom) / 2);
      return;
    }
    const { fMin, fMax } = bounds();
    const lx = f => left + Math.log(f / fMin) / Math.log(fMax / fMin) * (right - left);
    let lo = Infinity, hi = -Infinity;
    const series = doc.spectra.map(s => {
      const step = s.resolution_hz, values = [];
      for (let i = 0; i < s.psd.length; i++) {
        if (s.freqs_hz[i] < fMin || s.freqs_hz[i] > fMax || !(s.psd[i] > 0)) continue;
        const db = 10 * Math.log10(s.psd[i]);
        values.push([s.freqs_hz[i], db]);
        lo = Math.min(lo, db); hi = Math.max(hi, db);
      }
      return { s, values };
    });
    if (!Number.isFinite(lo)) {
      ctx.fillStyle = ink;
      ctx.textAlign = "center";
      ctx.fillText(t("No spectrum values in the selected range."), (left + right) / 2, (top + bottom) / 2);
      return;
    }
    lo = Math.floor((lo - 4) / 10) * 10;
    hi = Math.max(lo + 20, Math.ceil((hi + 4) / 10) * 10);
    const ly = db => bottom - (db - lo) / (hi - lo) * (bottom - top);
    const line = (x0, y0, x1, y1) => { ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke(); };
    ctx.strokeStyle = faint;
    ctx.lineWidth = 1;
    ctx.globalAlpha = 0.35;
    const gridTicks = ticks(fMin, fMax);
    for (const f of gridTicks) line(lx(f), top, lx(f), bottom);
    const dbStep = hi - lo > 80 ? 20 : 10;
    const dbTicks = [];
    for (let db = lo; db <= hi; db += dbStep) { dbTicks.push(db); line(left, ly(db), right, ly(db)); }
    ctx.globalAlpha = 1;
    ctx.fillStyle = ink;
    ctx.textAlign = "center";
    for (const f of gridTicks) ctx.fillText(num(f), lx(f), bottom + 12);
    ctx.textAlign = "right";
    for (const db of dbTicks) ctx.fillText(String(db), left - 6, ly(db));
    // Saved QC line-noise frequencies are guides; the spectrum itself is unfiltered.
    ctx.textAlign = "left";
    ctx.setLineDash([3, 3]);
    for (const f of doc.qc.line_noise_frequencies_hz) {
      if (f < fMin || f > fMax) continue;
      ctx.strokeStyle = "#a8b3c2";
      line(lx(f), top, lx(f), bottom);
      ctx.fillStyle = faint;
      ctx.fillText(`${num(f)} Hz`, lx(f) + 3, bottom - 8);
    }
    ctx.setLineDash([]);
    series.forEach(({ s, values }, index) => {
      ctx.strokeStyle = index ? OVERLAY : accent;
      ctx.lineWidth = 1.6;
      ctx.setLineDash(index ? [6, 4] : []);
      ctx.beginPath();
      values.forEach(([f, db], i) => { if (i) ctx.lineTo(lx(f), ly(db)); else ctx.moveTo(lx(f), ly(db)); });
      ctx.stroke();
      ctx.setLineDash([]);
    });
    if (hover && hover.f >= fMin && hover.f <= fMax) {
      ctx.strokeStyle = faint;
      line(lx(hover.f), top, lx(hover.f), bottom);
      series.forEach(({ s }, index) => {
        const i = Math.max(0, Math.min(s.psd.length - 1, Math.round((hover.f - s.freqs_hz[0]) / s.resolution_hz)));
        if (s.psd[i] > 0) { ctx.fillStyle = index ? OVERLAY : accent; ctx.beginPath(); ctx.arc(lx(s.freqs_hz[i]), ly(10 * Math.log10(s.psd[i])), 3, 0, 2 * Math.PI); ctx.fill(); }
      });
      readout.textContent = doc.spectra.map(s => {
        const i = Math.max(0, Math.min(s.psd.length - 1, Math.round((hover.f - s.freqs_hz[0]) / s.resolution_hz)));
        return t("{channel} · {hz} Hz · {value} µV²/Hz", { channel: s.channel_name, hz: num(s.freqs_hz[i]), value: num(s.psd[i]) });
      }).join(" · ");
    }
    ctx.strokeStyle = faint;
    ctx.strokeRect(left + 0.5, top + 0.5, right - left, bottom - top);
    ctx.fillStyle = ink;
    ctx.textAlign = "left";
    ctx.fillText(t("dB re 1 µV²"), left, top - 7);
    ctx.textAlign = "right";
    ctx.fillText("Hz", right, bottom + 12);
  }

  function pointerFrequency(event) {
    const { fMin, fMax } = bounds();
    const rect = canvas.getBoundingClientRect();
    const x = event.clientX - rect.left;
    if (x < LEFT || x > rect.width - RIGHT_PAD) return null;
    return fMin * (fMax / fMin) ** ((x - LEFT) / (rect.width - RIGHT_PAD - LEFT));
  }

  function reset() {
    serial++; shown = pending = optionsKey = "";
    doc = null; loading = false; error = ""; hover = null;
    render();
  }

  // A custom window belongs to the recording it was typed for.
  function resetWindow() {
    mode.value = "visible";
    custom.hidden = true;
    startInput.value = endInput.value = "";
  }

  async function sync() {
    const c = context(), next = keyOf(c), source = c ? JSON.stringify([c.case, c.recording, c.fingerprint]) : "";
    panel.hidden = !c;
    if (!c) { if (owner) { reset(); resetWindow(); owner = sourceKey = ""; } return; }
    if (source !== sourceKey) { reset(); resetWindow(); owner = next; sourceKey = source; }
    else if (next !== owner) { reset(); owner = next; }
    fillSelects();
    await load();
  }

  panel.addEventListener("toggle", () => { if (panel.open) load(); });
  mode.addEventListener("change", () => {
    const c = context();
    custom.hidden = mode.value !== "custom";
    if (!custom.hidden && c && startInput.value === "") {
      startInput.value = String(c.start);
      endInput.value = String(Math.min(c.duration, c.start + c.seconds));
    }
    load();
  });
  pickA.addEventListener("change", () => { chosenA = true; load(); });
  pickB.addEventListener("change", load);
  [resolution, startInput, endInput].forEach(input => input.addEventListener("change", load));
  range.addEventListener("change", draw);
  sort.addEventListener("change", renderTable);
  canvas.addEventListener("pointermove", event => {
    if (!doc || !doc.spectra.length) return;
    const f = pointerFrequency(event);
    hover = f === null ? null : { f };
    draw();
  });
  canvas.addEventListener("pointerleave", () => { hover = null; draw(); });
  canvas.addEventListener("keydown", event => {
    if (!doc || !doc.spectra.length || !["ArrowLeft", "ArrowRight", "Escape"].includes(event.key)) return;
    event.preventDefault(); event.stopPropagation();
    const { fMin, fMax } = bounds(), step = doc.spectra[0].resolution_hz;
    if (event.key === "Escape") hover = null;
    else {
      const f = hover?.f ?? fMin;
      hover = { f: Math.max(fMin, Math.min(fMax, event.key === "ArrowRight" ? f + step : f - step)) };
    }
    draw();
  });
  new ResizeObserver(() => draw()).observe(canvas);
  document.addEventListener("brainlens-languagechange", () => { optionsKey = ""; if (owner) fillSelects(); render(); });
  return { sync, clear: () => { reset(); resetWindow(); owner = sourceKey = ""; panel.hidden = true; } };
};
