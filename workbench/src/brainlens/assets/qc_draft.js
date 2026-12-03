"use strict";

window.createQcDraftController = function ({
  host,
  postJSON,
  context,
  selection,
  isJobBusy,
  submitBranchJob,
  onVisualChange,
  onBranchApplied,
  clearSelection,
  toast,
}) {
  const { t } = window.brainlensI18n;

  const drafts = new Map();
  let expanded = false;
  let activeKey = "";
  let submitting = false;
  let exporting = false;
  let statusTone = ""; // "" | "error" | "info" | "loading"
  let statusMessage = null; // null | () => string
  let lastExport = null; // { scopeKey, url, filename, mode, counts, hasDraft }
  let exportIncludeDraft = true;
  let exportReqSeq = 0;
  let intStartVal = "";
  let intEndVal = "";
  let intScopeVal = "global"; // "global" | "scoped"
  let intChannelVal = "";
  let intReasonVal = "";
  let chSelectVal = "";
  let chReasonVal = "";
  let branchNameVal = "";
  let lastHeight = -1;

  function syncCanvasHeight() {
    if (!host) return;
    const h = host.offsetHeight;
    if (lastHeight !== h) {
      lastHeight = h;
      requestAnimationFrame(() => onVisualChange());
    }
  }

  function scopeKeyFor(ctx) {
    if (!ctx || !ctx.case || !ctx.recording) return "";
    return JSON.stringify([ctx.case, ctx.recording, ctx.runName || "baseline", ctx.fingerprint || ""]);
  }

  function cloneDraft(d) {
    return {
      badChannels: d.badChannels.map((c) => ({ ...c })),
      badIntervals: d.badIntervals.map((iv) => ({
        ...iv,
        channels: [...iv.channels],
        channelNames: [...iv.channelNames],
      })),
    };
  }

  function getOrCreateDraft(key) {
    if (!key) return { badChannels: [], badIntervals: [], undoStack: [] };
    if (!drafts.has(key)) {
      drafts.set(key, { badChannels: [], badIntervals: [], undoStack: [] });
    }
    return drafts.get(key);
  }

  function currentDraft() {
    const ctx = context();
    const key = scopeKeyFor(ctx);
    if (!key) return { ctx: null, key: "", draft: { badChannels: [], badIntervals: [], undoStack: [] } };
    return { ctx, key, draft: getOrCreateDraft(key) };
  }

  function setStatus(tone, msgFn) {
    statusTone = tone || "";
    statusMessage = msgFn || null;
  }

  function clearTransientMessages() {
    statusTone = "";
    statusMessage = null;
    lastExport = null;
  }

  function recordingDuration(spec) {
    if (!spec) return 0;
    const sfreq = Number(spec.sfreq || 0);
    if (Array.isArray(spec.pieces) && spec.pieces.length && sfreq > 0) {
      const last = spec.pieces[spec.pieces.length - 1];
      return Number(last.onset_seconds || 0) + (Number(spec.n_samples || 0) - Number(last.start_sample || 0)) / sfreq;
    }
    return sfreq > 0 ? Number(spec.n_samples || 0) / sfreq : 0;
  }

  function hasRecordedSamples(spec, start, end) {
    const pieces = spec?.pieces || [];
    const sfreq = Number(spec?.sfreq || 0);
    if (!pieces.length) return end > start;
    if (!(sfreq > 0)) return false;
    return pieces.some((p) => {
      const pStart = Number(p.onset_seconds || 0);
      const pEnd = pStart + (Number(p.stop_sample || 0) - Number(p.start_sample || 0)) / sfreq;
      return end > pStart + 1e-9 && start < pEnd - 1e-9;
    });
  }

  function rawChannelsFor(ctx) {
    return (ctx?.recordingSpec?.channels || []).slice();
  }

  function findRawChannel(ctx, token) {
    const raw = rawChannelsFor(ctx);
    const tok = String(token || "").trim();
    if (!tok) return null;
    return (
      raw.find((c) => c.id === tok || c.name === tok || c.original_label === tok) ||
      raw.find((c) => c.id.toLowerCase() === tok.toLowerCase() || c.name.toLowerCase() === tok.toLowerCase()) ||
      null
    );
  }

  function pushUndo(draft) {
    draft.undoStack.push(cloneDraft(draft));
    if (draft.undoStack.length > 50) draft.undoStack.shift();
  }

  function fmtSec(n) {
    return Number(Number(n).toFixed(3)).toString();
  }

  function stageBadChannel(token, reason = "", opts = {}) {
    const { ctx, key, draft } = currentDraft();
    if (!ctx || !key) return false;
    const ch = findRawChannel(ctx, token);
    if (!ch) {
      setStatus("error", () => t("Select a valid raw recording contact."));
      render();
      return false;
    }
    const existingIdx = draft.badChannels.findIndex((c) => c.channel_id === ch.id);
    if (existingIdx >= 0) {
      if (opts.toggle) {
        pushUndo(draft);
        draft.badChannels.splice(existingIdx, 1);
        setStatus("info", () => t("Removed {channel} from QC draft.", { channel: ch.name }));
        lastExport = null;
        render();
        onVisualChange();
        return true;
      }
      setStatus("info", () => t("{channel} is already staged in QC draft.", { channel: ch.name }));
      render();
      return false;
    }
    pushUndo(draft);
    draft.badChannels.push({
      channel_id: ch.id,
      channel_name: ch.name,
      reason: String(reason || "").trim(),
    });
    setStatus("info", () => t("Staged bad contact {channel} (draft, not yet applied).", { channel: ch.name }));
    lastExport = null;
    render();
    onVisualChange();
    return true;
  }

  function removeBadChannel(channelId) {
    const { ctx, draft } = currentDraft();
    if (!ctx) return false;
    const idx = draft.badChannels.findIndex((c) => c.channel_id === channelId);
    if (idx < 0) return false;
    const removed = draft.badChannels[idx];
    pushUndo(draft);
    draft.badChannels.splice(idx, 1);
    setStatus("info", () => t("Removed {channel} from QC draft.", { channel: removed.channel_name }));
    lastExport = null;
    render();
    onVisualChange();
    return true;
  }

  function stageBadInterval({ start, end, scopeMode = "global", channelTokens = [], reason = "" }) {
    const { ctx, key, draft } = currentDraft();
    if (!ctx || !key) return false;
    const spec = ctx.recordingSpec;
    const dur = recordingDuration(spec);
    const s = Number(start);
    const e = Number(end);
    if (!Number.isFinite(s) || !Number.isFinite(e) || e <= s) {
      setStatus("error", () => t("Enter a valid interval with end time greater than start time."));
      render();
      return false;
    }
    if (s < -1e-6 || e > dur + 1e-6) {
      setStatus("error", () => t("Interval must stay within recording bounds [0, {duration}s].", { duration: fmtSec(dur) }));
      render();
      return false;
    }
    const cs = Math.max(0, Number(s.toFixed(4)));
    const ce = Math.min(dur, Number(e.toFixed(4)));
    if (ce <= cs) {
      setStatus("error", () => t("Enter a valid interval with end time greater than start time."));
      render();
      return false;
    }
    if (!hasRecordedSamples(spec, cs, ce)) {
      setStatus("error", () => t("Interval falls inside a recording clock gap with no recorded samples."));
      render();
      return false;
    }

    const isScoped = scopeMode === "scoped";
    const resolvedIds = [];
    const resolvedNames = [];
    if (isScoped) {
      for (const tok of channelTokens) {
        const ch = findRawChannel(ctx, tok);
        if (!ch) {
          setStatus("error", () => t("Select a valid raw recording contact for the scoped interval."));
          render();
          return false;
        }
        if (!resolvedIds.includes(ch.id)) {
          resolvedIds.push(ch.id);
          resolvedNames.push(ch.name);
        }
      }
      if (!resolvedIds.length) {
        setStatus("error", () => t("Select a valid raw recording contact for the scoped interval."));
        render();
        return false;
      }
    }

    const dup = draft.badIntervals.some(
      (iv) =>
        Math.abs(iv.start - cs) < 1e-4 &&
        Math.abs(iv.end - ce) < 1e-4 &&
        iv.global === !isScoped &&
        JSON.stringify([...iv.channels].sort()) === JSON.stringify([...resolvedIds].sort())
    );
    if (dup) {
      setStatus("info", () => t("This bad interval is already staged in QC draft."));
      render();
      return false;
    }

    pushUndo(draft);
    draft.badIntervals.push({
      id: `iv_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
      start: cs,
      end: ce,
      global: !isScoped,
      scope: "acquired",
      channels: resolvedIds,
      channelNames: resolvedNames,
      reason: String(reason || "").trim(),
    });
    setStatus("info", () =>
      isScoped
        ? t("Staged scoped bad interval [{start}s, {end}s) on {channels} (draft).", {
            start: fmtSec(cs),
            end: fmtSec(ce),
            channels: resolvedNames.join(", "),
          })
        : t("Staged global bad interval [{start}s, {end}s) (draft).", {
            start: fmtSec(cs),
            end: fmtSec(ce),
          })
    );
    lastExport = null;
    render();
    onVisualChange();
    return true;
  }

  function stageFromSelection(scoped) {
    const sel = selection();
    if (!sel || !Number.isFinite(sel.t0) || !Number.isFinite(sel.t1) || sel.t1 <= sel.t0) {
      setStatus("error", () => t("Drag a waveform interval first."));
      expanded = true;
      render();
      return false;
    }
    const rawTokens = scoped ? (sel.rawChannelIds && sel.rawChannelIds.length ? sel.rawChannelIds : sel.channel ? [sel.channel] : []) : [];
    const ok = stageBadInterval({
      start: sel.t0,
      end: sel.t1,
      scopeMode: scoped ? "scoped" : "global",
      channelTokens: rawTokens,
      reason: "",
    });
    if (ok && clearSelection) clearSelection();
    return ok;
  }

  function removeBadInterval(index) {
    const { ctx, draft } = currentDraft();
    if (!ctx || index < 0 || index >= draft.badIntervals.length) return false;
    pushUndo(draft);
    draft.badIntervals.splice(index, 1);
    setStatus("info", () => t("Removed bad interval from QC draft."));
    lastExport = null;
    render();
    onVisualChange();
    return true;
  }

  function undo() {
    const { ctx, draft } = currentDraft();
    if (!ctx || !draft.undoStack.length) return false;
    const prev = draft.undoStack.pop();
    draft.badChannels = prev.badChannels;
    draft.badIntervals = prev.badIntervals;
    setStatus("info", () => t("Undid last QC draft edit."));
    lastExport = null;
    render();
    onVisualChange();
    return true;
  }

  function clearDraft() {
    const { ctx, draft } = currentDraft();
    if (!ctx || (!draft.badChannels.length && !draft.badIntervals.length)) return false;
    pushUndo(draft);
    draft.badChannels = [];
    draft.badIntervals = [];
    setStatus("info", () => t("Cleared staged QC draft."));
    lastExport = null;
    render();
    onVisualChange();
    return true;
  }

  function buildBranchPayload(ctx, draft) {
    const overrides = {};
    const appliedIds = new Set(ctx.qcState?.applied_bad_channel_ids || []);
    const newChs = draft.badChannels.filter((c) => !appliedIds.has(c.channel_id));
    const effectiveChs = newChs.length || draft.badIntervals.length ? newChs : draft.badChannels;
    if (effectiveChs.length) {
      const nameCounts = {};
      rawChannelsFor(ctx).forEach((c) => {
        nameCounts[c.name] = (nameCounts[c.name] || 0) + 1;
      });
      overrides.exclude_channels = effectiveChs.map((c) =>
        nameCounts[c.channel_name] === 1 ? c.channel_name : c.channel_id
      );
    }
    if (draft.badIntervals.length) {
      overrides.exclude_intervals = draft.badIntervals.map((iv) => {
        const item = {
          start: iv.start,
          end: iv.end,
          scope: iv.scope || "acquired",
          reason:
            iv.reason ||
            (iv.global
              ? `QC bad interval [${fmtSec(iv.start)}, ${fmtSec(iv.end)})s (global)`
              : `QC bad interval [${fmtSec(iv.start)}, ${fmtSec(iv.end)})s (${iv.channelNames.join(", ")})`),
        };
        if (!iv.global && iv.channels.length) item.channels = [...iv.channels];
        return item;
      });
    }

    const parts = [];
    if (draft.badChannels.length) {
      parts.push(`${draft.badChannels.length} bad ch (${draft.badChannels.map((c) => c.channel_name).join(", ")})`);
    }
    if (draft.badIntervals.length) {
      parts.push(
        `${draft.badIntervals.length} bad interval (${draft.badIntervals
          .map((iv) => `[${fmtSec(iv.start)}, ${fmtSec(iv.end)})s ${iv.global ? "global" : iv.channelNames.join("/")}`)
          .join(", ")})`
      );
    }
    const reason = `QC draft apply: ${parts.join("; ")}`;
    const customRun = branchNameVal.trim();
    let runName = customRun || null;
    if (!runName) {
      const sigStr = JSON.stringify([ctx.runName || "baseline", overrides]);
      let h = 2166136261;
      for (let i = 0; i < sigStr.length; i++) {
        h ^= sigStr.charCodeAt(i);
        h = Math.imul(h, 16777619) >>> 0;
      }
      const hex = h.toString(16).padStart(8, "0").slice(0, 6);
      const pTag = ctx.runName && ctx.runName !== "baseline" ? `${ctx.runName.slice(0, 16)}_` : "";
      const cTag = draft.badChannels.length ? `${draft.badChannels.length}ch_` : "";
      const iTag = draft.badIntervals.length ? `${draft.badIntervals.length}int_` : "";
      runName = `qc_${pTag}${cTag}${iTag}${hex}`;
    }

    return {
      target: `${ctx.case}/${ctx.recording}`,
      run_name: runName,
      parent_run: ctx.runName || "baseline",
      overrides,
      reason,
      expected_recording_fingerprint: ctx.fingerprint || null,
    };
  }

  async function applyDraft() {
    if (submitting || isJobBusy()) return;
    const { ctx, key, draft } = currentDraft();
    if (!ctx || !key) return;
    if (!draft.badChannels.length && !draft.badIntervals.length) {
      setStatus("error", () => t("Stage at least one bad contact or bad interval before applying."));
      render();
      return;
    }

    const payload = buildBranchPayload(ctx, draft);
    const startEpoch = ctx.epoch;
    const targetCase = ctx.case;
    const targetRec = ctx.recording;
    submitting = true;
    setStatus("loading", () => t("Applying staged QC as one branch…"));
    render();

    const ok = await submitBranchJob(
      payload,
      async (out) => {
        submitting = false;
        drafts.delete(key);
        branchNameVal = "";
        const cur = context();
        if (!cur || cur.epoch !== startEpoch || cur.case !== targetCase || cur.recording !== targetRec) {
          if (toast) {
            toast(() => t("Applied QC branch '{run}' on {caseName}/{recording}", {
              run: out.run_name,
              caseName: targetCase,
              recording: targetRec,
            }));
          }
          render();
          onVisualChange();
          return;
        }
        setStatus("info", () => t("Applied QC draft as branch '{run}'.", { run: out.run_name }));
        await onBranchApplied(out, { caseSlug: targetCase, recording: targetRec, startEpoch });
        render();
        onVisualChange();
      },
      (errMessage) => {
        submitting = false;
        const cur = context();
        if (cur && scopeKeyFor(cur) === key) {
          setStatus("error", () => t("QC branch apply failed: {message}", { message: errMessage || t("Unknown error") }));
          render();
        }
      }
    );
    if (!ok) {
      submitting = false;
      render();
    }
  }

  async function exportChannelsTsv() {
    if (exporting) return;
    const { ctx, key, draft } = currentDraft();
    if (!ctx || !key) return;
    const reqId = ++exportReqSeq;
    const startEpoch = ctx.epoch;
    const includeDraft = exportIncludeDraft && (draft.badChannels.length > 0 || draft.badIntervals.length > 0);
    exporting = true;
    setStatus("loading", () => t("Exporting BIDS channels.tsv…"));
    render();
    try {
      const res = await postJSON("/api/export-bids-channels", {
        case: ctx.case,
        recording: ctx.recording,
        run_name: ctx.qcState?.has_applied_run ? ctx.runName : null,
        recording_fingerprint: ctx.fingerprint || null,
        include_draft: includeDraft,
        bad_channels: includeDraft
          ? draft.badChannels.map((c) => ({ channel_id: c.channel_id, reason: c.reason }))
          : [],
        bad_intervals: includeDraft
          ? draft.badIntervals.map((iv) => ({
              start: iv.start,
              end: iv.end,
              scope: iv.scope || "acquired",
              channels: iv.global ? [] : [...iv.channels],
              reason: iv.reason,
            }))
          : [],
      });
      const cur = context();
      if (reqId !== exportReqSeq || !cur || cur.epoch !== startEpoch || scopeKeyFor(cur) !== key) return;
      lastExport = {
        scopeKey: key,
        url: res.tsv_url,
        filename: res.filename || "channels.tsv",
        mode: res.mode || (includeDraft ? "draft" : "applied"),
        counts: res.counts || {},
        hasDraft: Boolean(res.has_draft_items),
      };
      setStatus("info", () =>
        lastExport.mode === "draft"
          ? t("Exported draft channels.tsv ({bad} bad, {good} good, {na} n/a).", {
              bad: lastExport.counts.bad ?? 0,
              good: lastExport.counts.good ?? 0,
              na: lastExport.counts.na ?? 0,
            })
          : t("Exported applied channels.tsv ({bad} bad, {good} good, {na} n/a).", {
              bad: lastExport.counts.bad ?? 0,
              good: lastExport.counts.good ?? 0,
              na: lastExport.counts.na ?? 0,
            })
      );
      if (toast) toast(() => t("Ready to download {filename}", { filename: lastExport.filename }), 2500);
    } catch (err) {
      const cur = context();
      if (reqId !== exportReqSeq || !cur || cur.epoch !== startEpoch || scopeKeyFor(cur) !== key) return;
      setStatus("error", () => t("channels.tsv export failed: {message}", { message: err.message }));
    } finally {
      if (reqId === exportReqSeq) exporting = false;
      render();
    }
  }

  function isTraceStagedBad(tr) {
    const { ctx, draft } = currentDraft();
    if (!ctx || !draft.badChannels.length) return false;
    const stagedIds = new Set(draft.badChannels.map((c) => c.channel_id));
    const rawIds = Array.isArray(tr.raw_channel_ids) && tr.raw_channel_ids.length ? tr.raw_channel_ids : [tr.channel_id];
    return rawIds.some((id) => stagedIds.has(id));
  }

  function traceStagedBadNames(tr) {
    const { ctx, draft } = currentDraft();
    if (!ctx || !draft.badChannels.length) return [];
    const byId = new Map(draft.badChannels.map((c) => [c.channel_id, c.channel_name]));
    const rawIds = Array.isArray(tr.raw_channel_ids) && tr.raw_channel_ids.length ? tr.raw_channel_ids : [tr.channel_id];
    return rawIds.filter((id) => byId.has(id)).map((id) => byId.get(id));
  }

  function visualSignature() {
    const { ctx, key, draft } = currentDraft();
    if (!ctx || !key) return "";
    const chSig = draft.badChannels.map((c) => c.channel_id).join(",");
    const ivSig = draft.badIntervals.map((iv) => `${iv.start}-${iv.end}:${iv.global ? "*" : iv.channels.join("+")}`).join(";");
    return `${key}|${chSig}|${ivSig}`;
  }

  function drawCanvasOverlays(ctx2d, { traces, xOf, yOfRow, rowH, padL, padT, pw, ph }) {
    const { ctx, draft } = currentDraft();
    if (!ctx || !draft.badIntervals.length) return;
    const rawIdsFor = (tr) => (Array.isArray(tr.raw_channel_ids) && tr.raw_channel_ids.length ? tr.raw_channel_ids : [tr.channel_id]);

    ctx2d.save();
    for (const iv of draft.badIntervals) {
      const lx = Math.max(padL, xOf(iv.start));
      const rx = Math.min(padL + pw, xOf(iv.end));
      if (rx <= padL || lx >= padL + pw || rx <= lx) continue;
      const bw = Math.max(3, rx - lx);

      if (iv.global) {
        ctx2d.fillStyle = "rgba(217, 119, 6, 0.14)";
        ctx2d.fillRect(lx, padT, bw, ph);
        ctx2d.strokeStyle = "#d97706";
        ctx2d.setLineDash([4, 3]);
        ctx2d.lineWidth = 1.4;
        ctx2d.strokeRect(lx + 0.5, padT + 0.5, bw - 1, ph - 1);
        ctx2d.setLineDash([]);
        ctx2d.fillStyle = "#b45309";
        ctx2d.font = "700 9.5px ui-monospace, Menlo, monospace";
        ctx2d.textAlign = "left";
        ctx2d.fillText("BAD (draft · global)", lx + 4, padT + 11);
      } else {
        const targetSet = new Set(iv.channels);
        traces.forEach((tr, i) => {
          if (!rawIdsFor(tr).some((id) => targetSet.has(id))) return;
          const ry = yOfRow(i);
          if (ry + rowH < padT || ry > padT + ph) return;
          ctx2d.fillStyle = "rgba(217, 119, 6, 0.22)";
          ctx2d.fillRect(lx, ry + 1, bw, Math.max(2, rowH - 2));
          ctx2d.strokeStyle = "#d97706";
          ctx2d.setLineDash([3, 2]);
          ctx2d.lineWidth = 1.3;
          ctx2d.strokeRect(lx + 0.5, ry + 1.5, bw - 1, Math.max(2, rowH - 3));
          ctx2d.setLineDash([]);
        });
      }
    }
    ctx2d.restore();
  }

  function populateChannelMenu(container, trace, onAfterToggle) {
    if (!container) return;
    container.replaceChildren();
    const { ctx, draft } = currentDraft();
    if (!ctx || !trace) {
      container.classList.add("hidden");
      return;
    }
    const rawIds = Array.isArray(trace.raw_channel_ids) && trace.raw_channel_ids.length ? trace.raw_channel_ids : [trace.channel_id];
    const rawNames = Array.isArray(trace.raw_channel_names) && trace.raw_channel_names.length ? trace.raw_channel_names : [trace.channel_name];
    const validPairs = [];
    for (let i = 0; i < rawIds.length; i++) {
      const ch = findRawChannel(ctx, rawIds[i]) || findRawChannel(ctx, rawNames[i]);
      if (ch && !validPairs.some((p) => p.id === ch.id)) validPairs.push(ch);
    }
    if (!validPairs.length) {
      container.classList.add("hidden");
      return;
    }
    container.classList.remove("hidden");
    const stagedSet = new Set(draft.badChannels.map((c) => c.channel_id));
    validPairs.forEach((ch) => {
      const isStaged = stagedSet.has(ch.id);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.dataset.qcStageContact = ch.id;
      btn.className = isStaged ? "qc-menu-staged" : "";
      btn.textContent = isStaged
        ? t("Unstage Bad Contact: {channel}", { channel: ch.name })
        : t("Stage Bad Contact: {channel} (Draft)", { channel: ch.name });
      btn.addEventListener("click", () => {
        stageBadChannel(ch.id, "", { toggle: true });
        if (onAfterToggle) onAfterToggle();
      });
      container.append(btn);
    });
  }

  function el(parent, tag, cls = "", text = "") {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text) node.textContent = text;
    if (parent) parent.append(node);
    return node;
  }

  function render() {
    if (!host) return;
    const { ctx, key, draft } = currentDraft();
    if (!ctx || !key) {
      host.replaceChildren();
      host.classList.add("hidden");
      return;
    }
    host.classList.remove("hidden");

    const chCount = draft.badChannels.length;
    const intCount = draft.badIntervals.length;
    const totalStaged = chCount + intCount;
    const appliedBadChIds = ctx.qcState?.applied_bad_channel_ids || [];
    const sourceBadChIds = ctx.qcState?.source_bad_channel_ids || [];
    const appliedIntList = ctx.qcState?.applied_bad_intervals || [];
    const appliedChCount = new Set([...appliedBadChIds, ...sourceBadChIds]).size;
    const appliedIntCount = appliedIntList.length;
    const busy = submitting || isJobBusy();

    host.replaceChildren();

    // Always-visible compact bar
    const bar = el(host, "div", "qc-draft-bar");
    const left = el(bar, "div", "row-inline qc-draft-bar-left");

    const toggleBtn = el(left, "button", `btn btn-xs ${totalStaged ? "qc-draft-has-items" : ""}`);
    toggleBtn.type = "button";
    toggleBtn.id = "qcDraftToggleBtn";
    toggleBtn.setAttribute("aria-expanded", expanded ? "true" : "false");
    toggleBtn.textContent = expanded ? t("QC Draft ▾") : t("QC Draft ▸");
    toggleBtn.addEventListener("click", () => {
      expanded = !expanded;
      render();
      requestAnimationFrame(() => onVisualChange());
    });

    const draftBadge = el(
      left,
      "span",
      `qc-pill ${totalStaged ? "qc-pill-draft" : "qc-pill-empty"}`,
      totalStaged
        ? t("Draft (unapplied): {channels} ch · {intervals} int", { channels: chCount, intervals: intCount })
        : t("Draft: 0 staged")
    );
    draftBadge.id = "qcDraftCountBadge";

    const appliedBadge = el(
      left,
      "span",
      "qc-pill qc-pill-applied",
      ctx.qcState?.has_applied_run
        ? t("Applied ({run}): {channels} bad ch · {intervals} int", {
            run: ctx.runName || "baseline",
            channels: appliedChCount,
            intervals: appliedIntCount,
          })
        : t("Unmeasured (no applied run) · {channels} source bad", { channels: sourceBadChIds.length })
    );
    appliedBadge.id = "qcAppliedCountBadge";

    const right = el(bar, "div", "row-inline qc-draft-bar-right");

    const undoBtn = el(right, "button", "btn btn-xs btn-ghost", t("Undo"));
    undoBtn.type = "button";
    undoBtn.id = "qcDraftUndoBtn";
    undoBtn.disabled = !draft.undoStack.length || submitting;
    undoBtn.addEventListener("click", undo);

    const clearBtn = el(right, "button", "btn btn-xs btn-ghost", t("Clear"));
    clearBtn.type = "button";
    clearBtn.id = "qcDraftClearBtn";
    clearBtn.disabled = !totalStaged || submitting;
    clearBtn.addEventListener("click", clearDraft);

    const applyBtn = el(
      right,
      "button",
      "btn btn-xs btn-accent",
      submitting ? t("Applying QC branch…") : t("Apply as 1 Branch")
    );
    applyBtn.type = "button";
    applyBtn.id = "qcDraftApplyBtn";
    applyBtn.disabled = !totalStaged || busy;
    applyBtn.addEventListener("click", applyDraft);

    const expBtn = el(
      right,
      "button",
      "btn btn-xs",
      exporting ? t("Exporting…") : t("Download channels.tsv")
    );
    expBtn.type = "button";
    expBtn.id = "qcDraftExportBtn";
    expBtn.disabled = exporting;
    expBtn.addEventListener("click", exportChannelsTsv);

    // Inline status / export download banner (visible even when panel collapsed)
    if (statusMessage || (lastExport && lastExport.scopeKey === key)) {
      const msgRow = el(host, "div", `qc-draft-status ${statusTone ? `is-${statusTone}` : ""}`);
      msgRow.id = "qcDraftStatus";
      msgRow.setAttribute("role", statusTone === "error" ? "alert" : "status");
      if (statusMessage) {
        el(msgRow, "span", "", statusMessage());
      }
      if (lastExport && lastExport.scopeKey === key) {
        const dlWrap = el(msgRow, "span", "row-inline qc-draft-dl");
        dlWrap.id = "qcDraftExportLinks";
        const a = el(dlWrap, "a", "btn btn-xs", `↓ ${lastExport.filename}`);
        a.href = lastExport.url;
        a.setAttribute("download", lastExport.filename);
        a.dataset.exportMode = lastExport.mode;
        el(
          dlWrap,
          "span",
          "mono-meta",
          lastExport.mode === "draft"
            ? t("[Draft · unapplied]")
            : t("[Applied]")
        );
      }
    }

    if (!expanded) {
      syncCanvasHeight();
      return;
    }

    // Expanded Drawer
    const panel = el(host, "div", "qc-draft-panel");
    panel.id = "qcDraftPanel";

    const scopeLine = el(panel, "div", "qc-draft-scope hint");
    scopeLine.textContent = t("QC scope: {caseName} / {recording} · parent run: {run} · Staging edits never recompute or modify raw recordings.", {
      caseName: ctx.case,
      recording: ctx.recording,
      run: ctx.runName || "baseline",
    });

    const grid = el(panel, "div", "qc-draft-grid");

    // Column 1: Raw Contacts
    const colCh = el(grid, "div", "qc-draft-col");
    el(colCh, "div", "qc-draft-heading", t("Stage Bad Raw Contacts"));
    const chForm = el(colCh, "div", "row-inline qc-draft-form");

    const chSel = el(chForm, "select");
    chSel.id = "qcDraftChannelSelect";
    chSel.setAttribute("aria-label", t("Raw recording contact"));
    const rawList = rawChannelsFor(ctx);
    const stagedIdSet = new Set(draft.badChannels.map((c) => c.channel_id));
    const srcSet = new Set(sourceBadChIds);
    const appSet = new Set(appliedBadChIds);
    rawList.forEach((ch) => {
      const opt = document.createElement("option");
      opt.value = ch.id;
      const tags = [];
      if (stagedIdSet.has(ch.id)) tags.push(t("staged"));
      if (appSet.has(ch.id)) tags.push(t("applied bad"));
      if (srcSet.has(ch.id)) tags.push(t("source bad"));
      if (ch.unit !== "V") tags.push(t("unverified units"));
      if (ch.is_auxiliary) tags.push("AUX");
      opt.textContent = tags.length ? `${ch.name} [${tags.join(", ")}]` : ch.name;
      chSel.append(opt);
    });
    if (chSelectVal && rawList.some((c) => c.id === chSelectVal)) {
      chSel.value = chSelectVal;
    } else if (rawList.length) {
      chSelectVal = rawList[0].id;
      chSel.value = chSelectVal;
    }
    chSel.addEventListener("change", () => {
      chSelectVal = chSel.value;
    });

    const chReason = el(chForm, "input");
    chReason.type = "text";
    chReason.id = "qcDraftChReason";
    chReason.placeholder = t("Reason (optional)");
    chReason.value = chReasonVal;
    chReason.addEventListener("input", () => {
      chReasonVal = chReason.value;
    });

    const addChBtn = el(chForm, "button", "btn btn-xs", t("Toggle Bad Contact"));
    addChBtn.type = "button";
    addChBtn.id = "qcDraftAddChBtn";
    addChBtn.disabled = !rawList.length || submitting;
    addChBtn.addEventListener("click", () => {
      const ok = stageBadChannel(chSel.value, chReasonVal, { toggle: true });
      if (ok) chReasonVal = "";
    });

    const chChips = el(colCh, "div", "qc-draft-list");
    chChips.id = "qcDraftChannelList";
    if (!draft.badChannels.length) {
      el(chChips, "span", "hint", t("No bad raw contacts staged yet."));
    } else {
      draft.badChannels.forEach((c) => {
        const chip = el(chChips, "span", "qc-chip qc-chip-draft");
        chip.dataset.qcChannelId = c.channel_id;
        const lbl = c.reason ? `${c.channel_name} (${c.reason})` : c.channel_name;
        el(chip, "span", "", lbl);
        const rm = el(chip, "button", "qc-chip-rm", "×");
        rm.type = "button";
        rm.title = t("Remove {channel}", { channel: c.channel_name });
        rm.setAttribute("aria-label", t("Remove {channel}", { channel: c.channel_name }));
        rm.disabled = submitting;
        rm.addEventListener("click", () => removeBadChannel(c.channel_id));
      });
    }

    // Column 2: Bad Intervals (Global or Scoped)
    const colInt = el(grid, "div", "qc-draft-col");
    el(colInt, "div", "qc-draft-heading", t("Stage Bad Intervals (Global or Scoped)"));
    const intForm = el(colInt, "form", "row-inline qc-draft-form");
    intForm.id = "qcDraftIntervalForm";

    const sIn = el(intForm, "input");
    sIn.type = "number";
    sIn.id = "qcDraftIntStart";
    sIn.step = "any";
    sIn.min = "0";
    sIn.placeholder = t("Start (s)");
    sIn.value = intStartVal;
    sIn.addEventListener("input", () => {
      intStartVal = sIn.value;
    });

    const eIn = el(intForm, "input");
    eIn.type = "number";
    eIn.id = "qcDraftIntEnd";
    eIn.step = "any";
    eIn.min = "0";
    eIn.placeholder = t("End (s)");
    eIn.value = intEndVal;
    eIn.addEventListener("input", () => {
      intEndVal = eIn.value;
    });

    const scopeSel = el(intForm, "select");
    scopeSel.id = "qcDraftIntScope";
    const optGlobal = document.createElement("option");
    optGlobal.value = "global";
    optGlobal.textContent = t("Global (all channels)");
    const optScoped = document.createElement("option");
    optScoped.value = "scoped";
    optScoped.textContent = t("Scoped (raw contact)");
    scopeSel.append(optGlobal, optScoped);
    scopeSel.value = intScopeVal;

    const intChSel = el(intForm, "select");
    intChSel.id = "qcDraftIntChannel";
    intChSel.setAttribute("aria-label", t("Scoped raw contact"));
    rawList.forEach((ch) => {
      const opt = document.createElement("option");
      opt.value = ch.id;
      opt.textContent = ch.name;
      intChSel.append(opt);
    });
    if (intChannelVal && rawList.some((c) => c.id === intChannelVal)) {
      intChSel.value = intChannelVal;
    } else if (rawList.length) {
      intChannelVal = rawList[0].id;
      intChSel.value = intChannelVal;
    }
    intChSel.hidden = intScopeVal !== "scoped";
    intChSel.addEventListener("change", () => {
      intChannelVal = intChSel.value;
    });
    scopeSel.addEventListener("change", () => {
      intScopeVal = scopeSel.value;
      intChSel.hidden = intScopeVal !== "scoped";
    });

    const intReason = el(intForm, "input");
    intReason.type = "text";
    intReason.id = "qcDraftIntReason";
    intReason.placeholder = t("Reason (optional)");
    intReason.value = intReasonVal;
    intReason.addEventListener("input", () => {
      intReasonVal = intReason.value;
    });

    const addIntBtn = el(intForm, "button", "btn btn-xs", t("Stage Interval"));
    addIntBtn.type = "submit";
    addIntBtn.id = "qcDraftAddIntBtn";
    addIntBtn.disabled = submitting;

    intForm.addEventListener("submit", (ev) => {
      ev.preventDefault();
      const ok = stageBadInterval({
        start: sIn.value,
        end: eIn.value,
        scopeMode: scopeSel.value,
        channelTokens: scopeSel.value === "scoped" ? [intChSel.value] : [],
        reason: intReason.value,
      });
      if (ok) {
        intStartVal = "";
        intEndVal = "";
        intReasonVal = "";
        render();
      }
    });

    const intListEl = el(colInt, "div", "qc-draft-list");
    intListEl.id = "qcDraftIntervalList";
    if (!draft.badIntervals.length) {
      el(intListEl, "span", "hint", t("No bad intervals staged yet."));
    } else {
      draft.badIntervals.forEach((iv, idx) => {
        const chip = el(intListEl, "span", "qc-chip qc-chip-draft");
        chip.dataset.qcIntervalIndex = String(idx);
        const scopeLbl = iv.global
          ? t("Global")
          : t("Scoped: {channels}", { channels: iv.channelNames.join(", ") });
        const txt = `[${fmtSec(iv.start)}s, ${fmtSec(iv.end)}s) · ${scopeLbl}${iv.reason ? ` · ${iv.reason}` : ""}`;
        el(chip, "span", "", txt);
        const rm = el(chip, "button", "qc-chip-rm", "×");
        rm.type = "button";
        rm.title = t("Remove interval");
        rm.setAttribute("aria-label", t("Remove interval"));
        rm.disabled = submitting;
        rm.addEventListener("click", () => removeBadInterval(idx));
      });
    }

    // Footer: Branch name, Applied summary, and channels.tsv mode toggle
    const foot = el(panel, "div", "qc-draft-footer row-between");

    const footLeft = el(foot, "div", "row-inline");
    const brLbl = el(footLeft, "label", "qc-inline-lbl");
    el(brLbl, "span", "", t("Branch name"));
    const brIn = el(brLbl, "input");
    brIn.type = "text";
    brIn.id = "qcDraftBranchName";
    brIn.placeholder = t("auto (single branch)");
    brIn.value = branchNameVal;
    brIn.disabled = submitting;
    brIn.addEventListener("input", () => {
      branchNameVal = brIn.value;
    });

    const draftChkLbl = el(footLeft, "label", "chk-mini");
    const draftChk = el(draftChkLbl, "input");
    draftChk.type = "checkbox";
    draftChk.id = "qcDraftExportIncludeDraft";
    draftChk.checked = exportIncludeDraft;
    draftChk.addEventListener("change", () => {
      exportIncludeDraft = draftChk.checked;
    });
    el(draftChkLbl, "span", "", t("Include staged draft in channels.tsv"));

    const footRight = el(foot, "div", "hint qc-applied-summary");
    if (appliedChCount || appliedIntCount) {
      const byId = new Map(rawList.map((c) => [c.id, c.name]));
      const names = [...new Set([...sourceBadChIds, ...appliedBadChIds])].map((id) => byId.get(id) || id);
      footRight.textContent = t("Already applied/source: {channels} · {intervals} interval(s)", {
        channels: names.length ? names.join(", ") : t("none"),
        intervals: appliedIntCount,
      });
    } else {
      footRight.textContent = t("No existing bad exclusions on active run.");
    }
    syncCanvasHeight();
  }

  function sync() {
    const ctx = context();
    const nextKey = scopeKeyFor(ctx);
    if (nextKey !== activeKey) {
      activeKey = nextKey;
      exportReqSeq++;
      exporting = false;
      clearTransientMessages();
      intStartVal = "";
      intEndVal = "";
      intReasonVal = "";
      chSelectVal = "";
      intChannelVal = "";
      chReasonVal = "";
      branchNameVal = "";
    }
    render();
  }

  function onContextSwitch() {
    exportReqSeq++;
    exporting = false;
    clearTransientMessages();
    if (host) {
      host.replaceChildren();
      host.classList.add("hidden");
    }
  }

  document.addEventListener("brainlens-languagechange", () => render());

  return {
    sync,
    render,
    onContextSwitch,
    stageBadChannel,
    removeBadChannel,
    stageBadInterval,
    stageFromSelection,
    removeBadInterval,
    undo,
    clearDraft,
    applyDraft,
    exportChannelsTsv,
    isTraceStagedBad,
    traceStagedBadNames,
    visualSignature,
    drawCanvasOverlays,
    populateChannelMenu,
    getState: () => {
      const { ctx, key, draft } = currentDraft();
      return {
        scopeKey: key,
        case: ctx?.case || null,
        recording: ctx?.recording || null,
        parentRun: ctx?.runName || null,
        badChannels: draft.badChannels.map((c) => ({ ...c })),
        badIntervals: draft.badIntervals.map((iv) => ({ ...iv, channels: [...iv.channels], channelNames: [...iv.channelNames] })),
        submitting,
        exporting,
      };
    },
  };
};
