"use strict";
/* Analog voltage trigger-onset extraction into recording-wide local review annotations. */
window.createTriggerEvents = function ({ host, context, postJSON, onSaved }) {
  const tr = (en, zh) => (window.brainlensI18n && window.brainlensI18n.language === "zh-CN") ? zh : en;
  const ownerKeyFor = ctx => (ctx ? JSON.stringify([ctx.case, ctx.recording, ctx.fingerprint]) : "");
  const isAnalogVoltageChannel = ch => {
    if (!ch || ch.unit !== "V") return false;
    if (String(ch.kind || "").toLowerCase() === "stim") return false;
    const names = [ch.name, ch.original_label]
      .filter(Boolean)
      .map(value => String(value).trim().toLowerCase());
    return !names.some(name => (
      name === "status" || name === "bdf status" || name === "bdf_status" || /^sti[\s_-]*0*\d+$/.test(name)
    ));
  };

  function fmtSec(value) {
    const num = Number(value);
    if (!Number.isFinite(num) || num === 0) return "0";
    return Number(num.toFixed(6)).toString();
  }

  function add(parent, tag, className = "", text = undefined) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    parent.append(node);
    return node;
  }

  // Build compact expandable panel inside the provided empty Reader host div.
  host.replaceChildren();
  host.hidden = true;

  const panel = add(host, "details", "review-annotations trigger-events-panel");
  const summary = add(panel, "summary");
  const summaryTitle = add(summary, "span");
  const summaryBadge = add(summary, "span", "mono-meta");
  summaryBadge.setAttribute("aria-live", "polite");

  const body = add(panel, "div");
  const intro = add(body, "p", "hint");
  const statusEl = add(body, "div", "hint review-ann-status");
  statusEl.setAttribute("role", "status");
  statusEl.setAttribute("aria-live", "polite");

  const form = add(body, "form", "review-ann-form");
  form.noValidate = true;

  const channelRow = add(form, "label");
  const channelText = add(channelRow, "span");
  const channelSelect = add(channelRow, "select");
  channelSelect.required = true;

  const thresholdRow = add(form, "label");
  const thresholdText = add(thresholdRow, "span");
  const thresholdInput = add(thresholdRow, "input");
  thresholdInput.type = "number";
  thresholdInput.step = "any";
  thresholdInput.required = true;

  const startRow = add(form, "label");
  const startText = add(startRow, "span");
  const startInput = add(startRow, "input");
  startInput.type = "number";
  startInput.min = "0";
  startInput.step = "any";
  startInput.required = true;

  const endRow = add(form, "label");
  const endText = add(endRow, "span");
  const endInput = add(endRow, "input");
  endInput.type = "number";
  endInput.min = "0";
  endInput.step = "any";
  endInput.required = true;

  const labelRow = add(form, "label");
  const labelText = add(labelRow, "span");
  const labelInput = add(labelRow, "input");
  labelInput.type = "text";
  labelInput.maxLength = 256;
  labelInput.required = true;

  const actionRow = add(form, "div", "row-inline");
  const visibleBtn = add(actionRow, "button", "btn btn-xs btn-ghost");
  visibleBtn.type = "button";
  const previewBtn = add(actionRow, "button", "btn btn-xs");
  previewBtn.type = "submit";
  const saveBtn = add(actionRow, "button", "btn btn-xs btn-accent");
  saveBtn.type = "button";
  saveBtn.disabled = true;

  const previewBox = add(body, "div");
  previewBox.hidden = true;
  const previewSummary = add(previewBox, "div", "hint");
  const previewMeta = add(previewBox, "div", "mono-meta");
  const previewList = add(previewBox, "ol", "mono-meta");
  previewList.style.maxHeight = "9.5rem";
  previewList.style.overflowY = "auto";
  previewList.style.margin = "4px 0 0";
  previewList.style.paddingLeft = "20px";

  let owner = "";
  let optionsKey = "";
  let serial = 0;
  let loadingPreview = false;
  let saving = false;
  let preview = null; // { paramsKey, payload, data }
  let statusSpec = null; // { kind: "info"|"ok"|"error", render: () => string }

  const isBusy = () => loadingPreview || saving;

  function setStatus(renderFn, kind = "info") {
    statusSpec = renderFn ? { kind, render: renderFn } : null;
    if (!statusSpec) {
      statusEl.textContent = "";
      statusEl.className = "hint review-ann-status";
      return;
    }
    statusEl.textContent = statusSpec.render();
    statusEl.className = `hint review-ann-status ${kind === "error" ? "is-error" : kind === "ok" ? "is-ok" : ""}`.trim();
  }

  function eligibleChannels(ctx) {
    return ctx ? (ctx.channels || []).filter(isAnalogVoltageChannel) : [];
  }

  function fillChannelOptions(ctx, forceReset = false) {
    const list = eligibleChannels(ctx);
    const nextKey = list.map(ch => `${ch.id}:${ch.name}:${ch.source_sfreq ?? ""}`).join("\n");
    const prevValue = forceReset ? "" : channelSelect.value;
    if (nextKey !== optionsKey || forceReset) {
      optionsKey = nextKey;
    }
    channelSelect.replaceChildren();
    const placeholder = new Option(
      list.length
        ? tr("Select analog channel…", "选择模拟通道…")
        : tr("No analog voltage channels", "无可用模拟电压通道"),
      "",
    );
    channelSelect.append(placeholder);
    for (const ch of list) {
      const rate = Number.isFinite(Number(ch.source_sfreq)) && Number(ch.source_sfreq) > 0
        ? ` (${fmtSec(ch.source_sfreq)} Hz)`
        : "";
      channelSelect.append(new Option(`${ch.name}${rate}`, ch.name));
    }
    if (prevValue && list.some(ch => ch.name === prevValue)) {
      channelSelect.value = prevValue;
    } else {
      channelSelect.value = "";
    }
  }

  function fillBoundsFromContext(ctx) {
    if (!ctx) return;
    const duration = Number(ctx.duration);
    const start = Number.isFinite(Number(ctx.start)) ? Math.max(0, Number(ctx.start)) : 0;
    const win = Number.isFinite(Number(ctx.seconds)) && Number(ctx.seconds) > 0 ? Number(ctx.seconds) : 10;
    const end = Number.isFinite(duration) && duration > 0 ? Math.min(duration, start + win) : start + win;
    startInput.value = fmtSec(start);
    endInput.value = fmtSec(end);
  }

  function readParams(ctx) {
    if (!ctx) return null;
    const channel = channelSelect.value.trim();
    const thresholdRaw = thresholdInput.value.trim();
    const startRaw = startInput.value.trim();
    const endRaw = endInput.value.trim();
    const label = labelInput.value.trim();
    const thresholdUv = thresholdRaw === "" ? NaN : Number(thresholdRaw);
    const start = startRaw === "" ? NaN : Number(startRaw);
    const end = endRaw === "" ? NaN : Number(endRaw);
    return {
      case: ctx.case,
      recording: ctx.recording,
      fingerprint: ctx.fingerprint,
      channel,
      threshold_uv: thresholdUv,
      start,
      end,
      label,
    };
  }

  function paramsKeyFor(params) {
    if (!params) return "";
    return JSON.stringify([
      params.case,
      params.recording,
      params.fingerprint,
      params.channel,
      Number.isFinite(params.threshold_uv) ? params.threshold_uv : null,
      Number.isFinite(params.start) ? params.start : null,
      Number.isFinite(params.end) ? params.end : null,
      params.label,
    ]);
  }

  function validateParams(ctx, params) {
    if (!eligibleChannels(ctx).length) {
      return tr("No eligible acquired analog voltage channel in this recording.", "本段录制没有可用的原始采集模拟电压通道。");
    }
    if (!params.channel) {
      return tr("Select an acquired analog voltage trigger channel.", "请选择一个原始采集模拟电压触发通道。");
    }
    if (!Number.isFinite(params.threshold_uv)) {
      return tr("Enter a finite voltage threshold in µV.", "请输入有效的阈值（µV）。");
    }
    const duration = Number(ctx.duration);
    if (!Number.isFinite(params.start) || !Number.isFinite(params.end) || params.start < 0 || !(params.end > params.start)) {
      return tr("Enter valid recording-clock bounds with end > start ≥ 0 s.", "请输入有效的录制时钟范围（结束 > 起始 ≥ 0 秒）。");
    }
    if (Number.isFinite(duration) && params.end > duration + 1e-9) {
      return tr(
        `Window end exceeds recording duration (${fmtSec(duration)} s).`,
        `结束时间超出录制时长（${fmtSec(duration)} 秒）。`,
      );
    }
    if (!params.label || params.label.toLowerCase() === "n/a") {
      return tr("Enter a valid annotation label (not empty or 'n/a').", "请输入有效的标注标签（不能为空或 n/a）。");
    }
    return null;
  }

  function canSaveCurrent(ctx) {
    if (isBusy() || !ctx || !preview || !preview.data) return false;
    if (!preview.data.preview_digest || !(preview.data.count > 0)) return false;
    const currentKey = paramsKeyFor(readParams(ctx));
    return currentKey !== "" && currentKey === preview.paramsKey;
  }

  function renderPreview() {
    const ctx = context();
    const busyNow = isBusy();
    const hasPreview = Boolean(preview && preview.data && ctx && preview.paramsKey === paramsKeyFor(readParams(ctx)));
    saveBtn.disabled = !canSaveCurrent(ctx);
    previewBtn.disabled = busyNow || !ctx || !eligibleChannels(ctx).length;
    visibleBtn.disabled = busyNow || !ctx;
    [channelSelect, thresholdInput, startInput, endInput, labelInput].forEach(el => {
      el.disabled = saving;
    });

    if (!hasPreview) {
      previewBox.hidden = true;
      previewSummary.textContent = "";
      previewMeta.textContent = "";
      previewList.replaceChildren();
      summaryBadge.textContent = "";
      return;
    }

    const data = preview.data;
    const onsets = Array.isArray(data.onsets_seconds) ? data.onsets_seconds : [];
    summaryBadge.textContent = String(data.count);
    previewBox.hidden = false;
    previewSummary.textContent = data.count > 0
      ? tr(
          `Preview: ${data.count} rising-edge onset(s) on ${data.channel.name} ≥ ${fmtSec(data.threshold_uv)} µV in [${fmtSec(data.window.start_seconds)}, ${fmtSec(data.window.end_seconds)}) s. Will save as recording-wide local annotations ("${data.label}").`,
          `预览：在 ${data.channel.name} 的 [${fmtSec(data.window.start_seconds)}, ${fmtSec(data.window.end_seconds)}) 秒内检测到 ${data.count} 个 ≥ ${fmtSec(data.threshold_uv)} µV 的上升沿。将以整条录制范围的本地标注“${data.label}”保存。`,
        )
      : tr(
          `Preview: 0 rising-edge onsets on ${data.channel.name} ≥ ${fmtSec(data.threshold_uv)} µV in [${fmtSec(data.window.start_seconds)}, ${fmtSec(data.window.end_seconds)}) s.`,
          `预览：在 ${data.channel.name} 的 [${fmtSec(data.window.start_seconds)}, ${fmtSec(data.window.end_seconds)}) 秒内未检测到 ≥ ${fmtSec(data.threshold_uv)} µV 的上升沿。`,
        );

    const rateNote = Number.isFinite(Number(data.channel?.sfreq_hz))
      ? tr(`Native rate ${fmtSec(data.channel.sfreq_hz)} Hz`, `原生采样率 ${fmtSec(data.channel.sfreq_hz)} Hz`)
      : "";
    const gapNote = Array.isArray(data.gaps_in_window) && data.gaps_in_window.length
      ? tr(` · ${data.gaps_in_window.length} gap(s) in window`, ` · 窗口内含 ${data.gaps_in_window.length} 段中断`)
      : "";
    previewMeta.textContent = `${rateNote}${gapNote}`;

    previewList.replaceChildren();
    for (const onset of onsets) {
      add(previewList, "li", "", `${fmtSec(onset)} s`);
    }
  }

  function renderText() {
    summaryTitle.textContent = tr("Trigger onsets", "触发起点提取");
    intro.textContent = tr(
      "Detect rising edges (≥ threshold after a strictly lower sample on the same continuous piece) on an acquired analog voltage channel. Saved as recording-wide local review annotations.",
      "在选定的原始采集模拟电压通道上提取上升沿（同一连续片段内严格低于阈值后的首个 ≥ 阈值采样点），并以整条录制范围的本地复核标注保存。",
    );
    channelText.textContent = tr("Analog channel", "模拟通道");
    thresholdText.textContent = tr("Threshold (µV)", "阈值（µV）");
    startText.textContent = tr("Start (s)", "起始时间（秒）");
    endText.textContent = tr("End (s)", "结束时间（秒）");
    labelText.textContent = tr("Label", "标签");
    labelInput.placeholder = tr("e.g. stim_onset, trigger", "例如：stim_onset、刺激触发");
    visibleBtn.textContent = tr("Visible window", "当前窗口");
    previewBtn.textContent = tr("Preview", "预览");
    saveBtn.textContent = tr("Save annotations", "保存标注");
    if (statusSpec) {
      setStatus(statusSpec.render, statusSpec.kind);
    }
    renderPreview();
  }

  function invalidatePreview() {
    if (saving) return;
    serial += 1;
    loadingPreview = false;
    preview = null;
    setStatus(null);
    renderPreview();
  }

  async function runPreview(event) {
    if (event) event.preventDefault();
    const ctx = context();
    if (!ctx || isBusy()) return;
    const params = readParams(ctx);
    const problem = validateParams(ctx, params);
    if (problem) {
      preview = null;
      setStatus(() => problem, "error");
      renderPreview();
      return;
    }

    const reqSeq = ++serial;
    const reqOwner = ownerKeyFor(ctx);
    const reqParamsKey = paramsKeyFor(params);
    preview = null;
    loadingPreview = true;
    setStatus(() => tr("Previewing trigger onsets…", "正在预览触发起点…"), "info");
    renderPreview();

    try {
      const data = await postJSON("/api/trigger-events/preview", params);
      const nowCtx = context();
      if (
        reqSeq !== serial ||
        reqOwner !== ownerKeyFor(nowCtx) ||
        reqParamsKey !== paramsKeyFor(readParams(nowCtx))
      ) {
        return;
      }
      if (
        data?.case !== ctx.case ||
        data?.recording !== ctx.recording ||
        data?.recording_fingerprint !== ctx.fingerprint
      ) {
        setStatus(() => tr("The recording changed. Preview again.", "录制已变化，请重新预览。"), "error");
        return;
      }
      preview = { paramsKey: reqParamsKey, payload: params, data };
      setStatus(null);
    } catch (error) {
      if (reqSeq !== serial || reqOwner !== ownerKeyFor(context())) return;
      preview = null;
      const msg = error?.message || String(error);
      setStatus(() => msg, "error");
    } finally {
      if (reqSeq === serial) {
        loadingPreview = false;
        renderPreview();
      }
    }
  }

  async function runSave() {
    const ctx = context();
    if (!canSaveCurrent(ctx)) return;
    const activePreview = preview;
    const reqSeq = ++serial;
    const reqOwner = ownerKeyFor(ctx);
    const reqParamsKey = activePreview.paramsKey;

    saving = true;
    setStatus(() => tr("Saving local annotations…", "正在保存本地标注…"), "info");
    renderPreview();

    try {
      const data = await postJSON("/api/trigger-events/save", {
        ...activePreview.payload,
        preview_digest: activePreview.data.preview_digest,
      });
      const nowCtx = context();
      if (
        reqSeq !== serial ||
        reqOwner !== ownerKeyFor(nowCtx) ||
        reqParamsKey !== paramsKeyFor(readParams(nowCtx))
      ) {
        return;
      }
      if (
        data?.case !== ctx.case ||
        data?.recording !== ctx.recording ||
        data?.recording_fingerprint !== ctx.fingerprint
      ) {
        preview = null;
        setStatus(() => tr("The recording changed. Reload and preview again.", "录制已变化，请刷新后重新预览。"), "error");
        return;
      }
      const saved = Number(data.saved || 0);
      const skipped = Number(data.skipped_duplicates || 0);
      preview = null;
      if (saved === 0 && skipped > 0) {
        setStatus(
          () => tr(
            `All ${skipped} trigger onset(s) were already saved (0 added).`,
            `全部 ${skipped} 个触发起点均已保存（新增 0 条）。`,
          ),
          "ok",
        );
      } else if (skipped > 0) {
        setStatus(
          () => tr(
            `Saved ${saved} recording-wide annotation(s) (${skipped} duplicate(s) skipped).`,
            `已保存 ${saved} 条整条录制标注（跳过 ${skipped} 条重复）。`,
          ),
          "ok",
        );
      } else {
        setStatus(
          () => tr(
            `Saved ${saved} recording-wide annotation(s).`,
            `已保存 ${saved} 条整条录制标注。`,
          ),
          "ok",
        );
      }
      if (typeof onSaved === "function") {
        onSaved(data);
      }
    } catch (error) {
      if (reqSeq !== serial || reqOwner !== ownerKeyFor(context())) return;
      const msg = error?.message || String(error);
      setStatus(() => msg, "error");
    } finally {
      if (reqSeq === serial) {
        saving = false;
        renderPreview();
      }
    }
  }

  form.addEventListener("submit", runPreview);
  saveBtn.addEventListener("click", runSave);
  visibleBtn.addEventListener("click", () => {
    const ctx = context();
    if (!ctx || saving) return;
    fillBoundsFromContext(ctx);
    invalidatePreview();
  });

  [channelSelect, thresholdInput, startInput, endInput, labelInput].forEach(control => {
    control.addEventListener("input", invalidatePreview);
    control.addEventListener("change", invalidatePreview);
  });

  function reset() {
    serial += 1;
    owner = "";
    optionsKey = "";
    loadingPreview = false;
    saving = false;
    preview = null;
    statusSpec = null;
    panel.open = false;
    host.hidden = true;
    channelSelect.replaceChildren();
    thresholdInput.value = "";
    startInput.value = "";
    endInput.value = "";
    labelInput.value = "";
    setStatus(null);
    renderPreview();
  }

  function sync() {
    const ctx = context();
    if (!ctx) {
      reset();
      return;
    }
    host.hidden = false;
    const nextOwner = ownerKeyFor(ctx);
    if (nextOwner !== owner) {
      serial += 1;
      owner = nextOwner;
      loadingPreview = false;
      saving = false;
      preview = null;
      statusSpec = null;
      fillChannelOptions(ctx, true);
      fillBoundsFromContext(ctx);
      setStatus(null);
    } else {
      fillChannelOptions(ctx, false);
    }
    renderText();
  }

  renderText();
  return { sync, reset };
};
