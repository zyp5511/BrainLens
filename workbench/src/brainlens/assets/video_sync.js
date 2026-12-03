/* Local read-only video playback in the EEG acquisition clock. */
window.createVideoSyncPanel = function ({ context, getJSON, eegTime, jump, onClock, t }) {
  const $ = id => document.getElementById(id);
  const panel = $("videoSyncPanel"), media = $("syncVideo"), status = $("videoSyncStatus");
  const select = $("videoSegment"), details = $("videoClockDetails"), reverse = $("videoToEeg");
  let info = null, owner = "", selected = null, serial = 0, pendingSeek = null;
  let lastEeg = null, cursor = null, aligning = false;
  const binding = () => ({ case: info.case, recording: info.recording,
    recording_fingerprint: info.recording_fingerprint, sync_id: info.sync_id });
  const key = c => c ? JSON.stringify([c.case, c.recording, c.fingerprint]) : "";
  const valid = n => serial === n && owner === key(context()) && panel.open;

  function release() {
    media.pause();
    if (media.hasAttribute("src")) { media.removeAttribute("src"); media.load(); }
    pendingSeek = selected = cursor = null;
    media.hidden = reverse.disabled = true;
    onClock(null, false);
  }
  function reset() {
    serial++; info = lastEeg = null; owner = ""; aligning = false;
    select.replaceChildren(); details.textContent = status.textContent = "";
    $("videoControls").hidden = true;
    release();
  }
  function clock() {
    if (!selected || !info || aligning || pendingSeek !== null || media.readyState < 1 || !panel.open || key(context()) !== owner) return;
    const v = media.currentTime;
    const interval = selected.active_intervals.find(i => v >= i.video_start_seconds && v <= i.video_end_seconds);
    cursor = interval ? (v - selected.offset_seconds) / selected.clock_rate : null;
    reverse.disabled = !interval;
    if (interval) {
      status.textContent = t("EEG {eeg} s · video {video} s", {eeg: cursor.toFixed(3), video: v.toFixed(3)});
    } else {
      status.textContent = t("No synchronized EEG at this video time.");
      if (!media.paused) media.pause();
    }
    onClock(cursor, !media.paused);
  }
  function seek() {
    if (!selected || pendingSeek === null || media.readyState < 1) return;
    const target = pendingSeek;
    pendingSeek = null;
    if (target > media.duration + .05) {
      media.pause(); reverse.disabled = true; status.textContent = t("Frame lies outside the playable file."); return;
    }
    media.currentTime = Math.min(target, media.duration);
    clock();
  }
  function openSegment(segment, seconds) {
    const changed = selected?.id !== segment.id;
    pendingSeek = seconds; selected = segment; select.value = segment.id;
    media.hidden = false; reverse.disabled = true;
    const drift = Number(segment.drift_ppm).toFixed(1), offset = Number(segment.offset_seconds).toFixed(3);
    details.textContent = t("Offset {offset} s · drift {drift} ppm · {count} calibration anchors",
                            {offset, drift, count: segment.anchor_count});
    if (changed) {
      media.pause();
      media.src = "/api/video-media?" + new URLSearchParams({...binding(), segment_id: segment.id});
      media.load();
    } else seek();
  }
  async function align(seconds, force = false) {
    if (!info?.available || !panel.open || !Number.isFinite(seconds) || key(context()) !== owner) return;
    if (!force && seconds === lastEeg) return;
    const version = ++serial;
    lastEeg = seconds; aligning = true; reverse.disabled = true;
    try {
      const result = await getJSON("/api/video-sync/map", {...binding(), eeg_seconds: seconds});
      if (!valid(version)) return;
      aligning = false;
      if (!result.available) {
        release(); status.textContent = t("No synchronized video at this EEG time."); return;
      }
      openSegment(info.segments.find(s => s.id === result.segment_id), result.video_seconds);
    } catch (err) {
      if (valid(version)) { release(); status.textContent = err.message; }
    } finally { if (valid(version)) aligning = false; }
  }
  async function sync() {
    const ctx = context(), next = key(ctx);
    panel.hidden = !ctx;
    if (!ctx || !panel.open) { if (info || owner) reset(); return; }
    if (next === owner) return;
    reset(); owner = next;
    const version = ++serial;
    status.textContent = t("Checking local video…");
    try {
      const data = await getJSON("/api/video-sync", {case: ctx.case, recording: ctx.recording, recording_fingerprint: ctx.fingerprint});
      if (!valid(version)) return;
      info = data;
      if (!data.available) { status.textContent = t("No video sidecar for this recording."); return; }
      select.replaceChildren(...data.segments.map(s => new Option(s.id, s.id)));
      select.hidden = data.segments.length < 2;
      $("videoControls").hidden = false;
      await align(eegTime(), true);
    } catch (err) { if (valid(version)) status.textContent = err.message; }
  }
  panel.addEventListener("toggle", sync);
  select.addEventListener("change", () => {
    const segment = info?.segments.find(s => s.id === select.value);
    if (segment?.active_intervals.length) align(segment.active_intervals[0].eeg_start_seconds, true);
  });
  $("eegToVideo").addEventListener("click", () => align(eegTime(), true));
  reverse.addEventListener("click", async () => {
    if (!selected || !info || key(context()) !== owner) return;
    media.pause();
    const version = ++serial;
    try {
      const result = await getJSON("/api/video-sync/map", {...binding(), segment_id: selected.id, video_seconds: media.currentTime});
      if (valid(version) && result.available) { lastEeg = result.eeg_seconds; jump(result.eeg_seconds); }
    } catch (err) { if (valid(version)) { release(); status.textContent = err.message; } }
  });
  media.addEventListener("loadedmetadata", seek);
  media.addEventListener("timeupdate", clock);
  media.addEventListener("seeked", clock);
  media.addEventListener("error", () => {
    if (selected && media.error) {
      cursor = null; reverse.disabled = true; onClock(null, false);
      status.textContent = t("Video cannot be played. Check the file and browser codec.");
    }
  });
  return {sync, reset, align, cursor: () => cursor};
};
