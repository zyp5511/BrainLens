"use strict";

// All times in this panel are seconds on the acquired recording clock.
window.createIctalPlayback = function (host, { data, spec, getJSON, openContact, current, restore }) {
  const { t } = window.brainlensI18n;
  const tr = (en, zh) => window.brainlensI18n.language === "zh-CN" ? zh : en;
  const seconds = value => Number(value.toFixed(3)).toString();
  const rows = data.channels;
  const hasDetection = row => row.ei != null && row.state !== "unassessed" && Number.isFinite(row.detection_seconds);
  const firstRecruitment = row => hasDetection(row) ? row.detection_seconds : Infinity;
  const names = [...rows].sort((a, b) => firstRecruitment(a) - firstRecruitment(b)).map(row => row.channel);
  const byName = new Map(rows.map(row => [row.channel, row]));
  const [start, end] = data.window_seconds;
  const span = end - start;
  let channel = byName.has(restore?.channel) ? restore.channel : names[0];
  let cursor = Math.max(start, Math.min(end, restore?.cursor_seconds ?? data.onset_seconds));
  let closed = false, frame = 0, waveRequest = 0, debounce = 0;
  let wave = null, pending = null, failed = null;
  const active = () => !closed && current() && host.isConnected;
  const svgNS = "http://www.w3.org/2000/svg";

  function add(parent, tag, value = "") {
    const child = document.createElement(tag);
    child.textContent = value;
    parent.append(child);
    return child;
  }
  function button(parent, label, id) {
    const b = add(parent, "button", label);
    b.type = "button";
    b.className = "btn btn-xs";
    b.id = id;
    return b;
  }
  function svgElement(parent, tag, attrs) {
    const element = document.createElementNS(svgNS, tag);
    for (const [key, value] of Object.entries(attrs)) element.setAttribute(key, value);
    parent.append(element);
    return element;
  }

  const controls = add(host, "div");
  controls.className = "row-inline";
  const play = button(controls, tr("Play", "播放"), "ictalPlay");
  const timeLabel = add(controls, "label", tr("Recording time (s) ", "录制时间（秒）"));
  const slider = add(timeLabel, "input");
  slider.id = "ictalTime";
  slider.type = "range";
  slider.min = start; slider.max = end; slider.step = "any";
  const timeReadout = add(controls, "input");
  timeReadout.type = "number"; timeReadout.step = "any"; timeReadout.min = start; timeReadout.max = end;
  timeReadout.style.width = "6.5em";
  timeReadout.setAttribute("aria-label", tr("Exact cursor time (seconds)", "精确游标时间（秒）"));
  const selectorLabel = add(controls, "label", t("Contact") + " ");
  const selector = add(selectorLabel, "select");
  selector.id = "ictalContact";
  names.forEach(name => selector.add(new Option(name, name)));
  const open = button(controls, tr("Open raw Reader", "打开原始波形"), "ictalOpenReader");
  const recruited = add(host, "p");
  recruited.className = "hint";
  recruited.id = "ictalRecruitment";

  const waveLabel = add(host, "p");
  waveLabel.className = "hint";
  waveLabel.id = "ictalWaveLabel";
  const raw = add(host, "canvas");
  raw.id = "ictalWave";
  raw.width = 850; raw.height = 85;
  raw.style.maxWidth = "100%";
  raw.setAttribute("role", "img");
  raw.setAttribute("aria-labelledby", waveLabel.id);

  const sp = spec?.spatial;
  const spaceOK = sp?.coordinate_system && ["mm", "cm", "m"].includes(sp.units) && sp.source;
  const exactPositions = spaceOK ? sp.positions || {} : {};
  const points = [];
  for (const row of rows) {
    // A bipolar lead measures a difference; assigning it to one of its parents is ambiguous.
    const key = Object.hasOwn(exactPositions, row.channel) ? row.channel :
      row.contacts?.length === 1 ? row.contacts[0] : null;
    if (key && Object.hasOwn(exactPositions, key)) {
      const xyz = exactPositions[key];
      if (Array.isArray(xyz) && xyz.length === 3 && xyz.every(Number.isFinite)) points.push({ row, xyz });
    }
  }
  const spaceLabel = add(host, "p");
  spaceLabel.className = "hint";
  spaceLabel.id = "ictalSpaceLabel";
  const dots = [];
  if (points.length) {
    const caption = [sp.coordinate_system, sp.units, sp.source, sp.template ? t("TEMPLATE (not patient MRI)") : null,
      spec.provenance?.is_synthetic ? t("synthetic engineering data") : null,
      tr(`${points.length}/${rows.length} channels mapped`, `${points.length}/${rows.length} 个通道有坐标`)];
    spaceLabel.textContent = caption.filter(Boolean).join(" · ");
    const svg = document.createElementNS(svgNS, "svg");
    svg.id = "ictalSpace";
    svg.setAttribute("viewBox", "0 0 440 125");
    svg.style.width = "440px"; svg.style.maxWidth = "100%";
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-labelledby", spaceLabel.id);
    host.append(svg);
    const bounds = [0, 1, 2].map(dim => {
      const values = points.map(p => p.xyz[dim]);
      return [Math.min(...values), Math.max(...values)];
    });
    const mid = bounds.map(([lo, hi]) => (lo + hi) / 2);
    function drawProjection(second, offset, label) {
      const scale = Math.min(185 / (bounds[0][1] - bounds[0][0] || 1), 90 / (bounds[second][1] - bounds[second][0] || 1));
      svgElement(svg, "text", {x: offset + 8, y: 14, fill: "currentColor", "font-size": 11}).textContent = label;
      for (const { row, xyz } of points) {
        const dot = svgElement(svg, "circle", {
          cx: offset + 110 + (xyz[0] - mid[0]) * scale,
          cy: 67 - (xyz[second] - mid[second]) * scale,
          r: 3.5, "data-contact": row.channel,
        });
        svgElement(dot, "title", {}).textContent = row.channel;
        dot.addEventListener("click", () => selectContact(row.channel));
        dots.push([dot, row]);
      }
    }
    drawProjection(1, 0, "X / Y");
    drawProjection(2, 220, "X / Z");
  } else {
    spaceLabel.textContent = tr("No matched electrode coordinates for this recording.", "本段记录无匹配的电极坐标。");
  }

  function drawWave() {
    const ctx = raw.getContext("2d");
    ctx.clearRect(0, 0, raw.width, raw.height);
    const trace = wave?.trace;
    if (!trace || wave.channel !== channel || cursor < wave.start || cursor > wave.end) {
      raw.hidden = true;
      waveLabel.textContent = failed?.channel === channel && cursor >= failed.start && cursor <= failed.end
        ? failed.message : tr("Loading acquired waveform…", "正在读取原始波形…");
      return;
    }
    const amplitude = wave.amplitude;
    const x = t => (t - wave.start) / (wave.end - wave.start) * raw.width;
    const y = v => raw.height / 2 - v / (amplitude || 1) * (raw.height / 2 - 5);
    raw.hidden = false;
    const suffix = wave.hasSamples ? `±${seconds(amplitude)} µV` : tr("No samples in this window", "该时间窗没有采样");
    waveLabel.textContent = `${channel} · ${tr("acquired", "原始采集")} · ${seconds(wave.start)}–${seconds(wave.end)} s · ${suffix}`;
    ctx.strokeStyle = getComputedStyle(host).color;
    ctx.beginPath();
    let connected = false;
    for (let i = 0; i < trace.times.length; ++i) {
      const v = trace.values_uv[i], time = trace.times[i];
      if (!Number.isFinite(v) || !Number.isFinite(time)) { connected = false; continue; }
      if (connected) ctx.lineTo(x(time), y(v));
      else ctx.moveTo(x(time), y(v));
      connected = true;
    }
    ctx.stroke();
    ctx.strokeStyle = "#cb6815";
    ctx.beginPath(); ctx.moveTo(x(cursor), 0); ctx.lineTo(x(cursor), raw.height); ctx.stroke();
  }

  function waveAt(selection, time) {
    return selection && selection.channel === channel && time >= selection.start && time <= selection.end;
  }
  function loadWave() {
    drawWave();
    if (!active() || !channel) return;
    if (waveAt(wave, cursor)) {
      if (pending && !waveAt(pending, cursor)) { ++waveRequest; pending = null; clearTimeout(debounce); }
      return;
    }
    if (waveAt(pending, cursor) || waveAt(failed, cursor)) return;
    const duration = Math.min(8, spec.duration || span);
    const left = Math.max(0, Math.min(cursor - duration / 2, (spec.duration || end) - duration));
    pending = { channel, start: left, end: left + duration };
    const next = pending;
    const seq = ++waveRequest;
    clearTimeout(debounce);
    debounce = setTimeout(async () => {
      if (!active() || seq !== waveRequest) return;
      try {
        const batch = await getJSON("/api/multichannel", {case: data.case, recording: data.recording_id,
          focus_channel: next.channel, start_seconds: left, duration_seconds: duration, source_only: 1,
          shaft: "NEIGHBORHOOD", page_size: 1, montage: "acquired", display_filter: "broadband"});
        if (!active() || seq !== waveRequest) return;
        const trace = batch.traces?.find(t => t.channel_name === next.channel);
        if (!trace || batch.case !== data.case || batch.recording !== data.recording_id ||
            batch.recording_fingerprint !== data.recording_fingerprint || batch.effective_reference_mode !== "original") {
          throw new Error(tr("Acquired channel or recording identity changed.", "原始通道或录制身份已改变。"));
        }
        const values = trace.values_uv.filter(Number.isFinite);
        wave = { channel: next.channel, start: batch.start_seconds, end: batch.end_seconds, trace,
          hasSamples: values.length > 0, amplitude: values.reduce((max, v) => Math.max(max, Math.abs(v)), 0) };
        failed = null;
      } catch (error) {
        if (!active() || seq !== waveRequest) return;
        failed = { ...next, message: error.message };
      } finally {
        if (active() && seq === waveRequest) { pending = null; drawWave(); }
      }
    }, 45);
  }

  function render() {
    if (!active()) return;
    slider.value = cursor;
    timeReadout.value = seconds(cursor);
    selector.value = channel || "";
    open.disabled = !channel;
    const selected = byName.get(channel);
    const activeNames = names.filter(name => firstRecruitment(byName.get(name)) <= cursor);
    const latest = activeNames.slice(-3);
    const anatomy = (spec.channels || []).find(ch => ch.name === channel)?.anatomy;
    const status = selected?.reason || selected?.state;
    recruited.textContent = [
      tr(`Recruited by cursor: ${activeNames.length}`, `游标时已参与的通道数：${activeNames.length}`),
      latest.length ? tr(`Most recent: ${latest.join(", ")}`, `最近出现：${latest.join("、")}`) : "",
      selected ? `${channel} · ${t(status)}` : "", anatomy?.display_label,
    ].filter(Boolean).join(" · ");
    for (const [dot, row] of dots) {
      const seen = firstRecruitment(row) <= cursor;
      dot.setAttribute("fill", seen ? "#c46414" : row.ei == null ? "none" : "#828c96");
      dot.setAttribute("stroke", row.channel === channel ? "currentColor" : "#828c96");
      dot.setAttribute("stroke-width", row.channel === channel ? 2 : 1);
      dot.setAttribute("r", row.channel === channel ? 5 : 3.5);
      dot.setAttribute("data-recruited", String(seen));
    }
    loadWave();
  }
  function stop() {
    cancelAnimationFrame(frame);
    frame = 0;
    play.textContent = tr("Play", "播放");
  }
  function selectContact(name, jumpToDetection = false) {
    if (!active() || !byName.has(name)) return;
    stop();
    channel = name;
    const detected = byName.get(name).detection_seconds;
    if (jumpToDetection && hasDetection(byName.get(name))) cursor = detected;
    failed = null;
    render();
  }
  selector.addEventListener("change", () => selectContact(selector.value));
  slider.addEventListener("input", () => { stop(); cursor = slider.valueAsNumber; failed = null; render(); });
  timeReadout.addEventListener("change", () => {
    if (!timeReadout.reportValidity() || !Number.isFinite(timeReadout.valueAsNumber)) return;
    stop(); cursor = timeReadout.valueAsNumber; failed = null; render();
  });
  raw.addEventListener("click", event => {
    if (!active() || !waveAt(wave, cursor)) return;
    const rect = raw.getBoundingClientRect();
    if (rect.width <= 0) return;
    stop();
    const time = wave.start + (event.clientX - rect.left) / rect.width * (wave.end - wave.start);
    cursor = Math.min(end, Math.max(start, time));
    render();
  });
  play.addEventListener("click", () => {
    if (frame) { stop(); return; }
    if (!active()) return;
    if (cursor >= end) cursor = start;
    const initial = cursor, clock = performance.now();
    play.textContent = tr("Pause", "暂停");
    function tick(stamp) {
      if (!active() || !host.getClientRects().length) { stop(); return; }
      const value = Math.min(end, initial + (stamp - clock) / 1000);
      // The cursor advances in recording seconds. A lower paint cadence also keeps long channel lists interactive.
      if (value - cursor >= 0.1 || value === end) { cursor = value; render(); }
      if (value >= end) stop();
      else frame = requestAnimationFrame(tick);
    }
    frame = requestAnimationFrame(tick);
  });
  open.addEventListener("click", () => { if (active() && channel) { stop(); openContact(channel, cursor); } });
  render();
  return {
    selectContact,
    snapshot: () => active() && channel ? {
      recording: data.recording_id, recording_fingerprint: data.recording_fingerprint, cache_key: data.cache_key,
      onset_seconds: data.onset_seconds, cursor_seconds: cursor, channel,
    } : null,
    destroy() { closed = true; ++waveRequest; clearTimeout(debounce); stop(); },
  };
};
