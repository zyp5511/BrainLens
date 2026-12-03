"use strict";
/* Recording-scoped free-label annotations (BIDS events.tsv exchange), independent of clinical judgments. */
window.createReviewAnnotations = function ({ getJSON, postJSON, t, context, selection, jump, onChange }) {
  const $ = id => document.getElementById(id);
  const panel = $("reviewAnnotationsPanel");
  const countEl = $("reviewAnnCount");
  const statusEl = $("annStatus");
  const form = $("annForm");
  const labelInput = $("annLabelInput");
  const onsetInput = $("annOnsetInput");
  const durInput = $("annDurationInput");
  const chSelect = $("annChannelSelect");
  const saveBtn = $("annSaveBtn");
  const cancelBtn = $("annCancelBtn");
  const newBtn = $("annNewBtn");
  const importBtn = $("annImportBtn");
  const exportBtn = $("annExportBtn");
  const importFile = $("annImportFile");
  const importBox = $("annImportBox");
  const importText = $("annImportText");
  const chooseFileBtn = $("annChooseFileBtn");
  const importSubmitBtn = $("annImportSubmitBtn");
  const importCancelBtn = $("annImportCancelBtn");
  const exportWrap = $("annExportLinkWrap");
  const listEl = $("annList");
  const labelNavEl = $("annLabelNav");
  const labelFilterEl = $("annLabelFilter");
  const labelPrevBtn = $("annLabelPrevBtn");
  const labelNextBtn = $("annLabelNextBtn");
  const labelPosEl = $("annLabelPos");

  const isZh = () => typeof window !== "undefined" && window.brainlensI18n?.language === "zh-CN";
  const tr = (en, zh, params = null) => {
    const tpl = isZh() ? zh : en;
    return params ? tpl.replace(/\{(\w+)\}/g, (_, k) => String(params[k] ?? "")) : tpl;
  };
  const setAttr = (el, name, value) => {
    if (!el || typeof el.setAttribute !== "function") return;
    if (value == null) {
      if (typeof el.removeAttribute === "function") el.removeAttribute(name);
    } else {
      el.setAttribute(name, String(value));
    }
  };

  let owner = "";
  let serial = 0;
  let busy = false;
  let editingId = null;
  let loadedData = null; // { case, recording, recording_fingerprint, revision, annotations, source_markers, channels, duration_seconds }
  let statusSpec = null; // { kind: "info"|"error"|"ok", render: () => string }
  let exportInfo = null; // { url, filename, count }
  let selectedGroupKey = "";
  let activeOccIndex = -1;
  let activeOccId = null;

  const keyFor = ctx => (ctx ? JSON.stringify([ctx.case, ctx.recording, ctx.fingerprint]) : "");
  const isCurrent = (seq, expectedKey) => seq === serial && expectedKey === keyFor(context());

  function channelKeyFor(item) {
    if (!item) return "";
    if (item.channel) return String(item.channel);
    if (Array.isArray(item.channels) && item.channels.length) return item.channels.map(String).join(",");
    return "";
  }

  function jumpChannelFor(item) {
    if (!item) return null;
    if (item.channel) return item.channel;
    if (Array.isArray(item.channels) && item.channels.length === 1 && item.channels[0]) {
      return item.channels[0];
    }
    return null;
  }

  function compareOccurrences(a, b) {
    const onsetDiff = Number(a.item.onset) - Number(b.item.onset);
    if (onsetDiff !== 0) return onsetDiff;
    const durDiff = Number(a.item.duration || 0) - Number(b.item.duration || 0);
    if (durDiff !== 0) return durDiff;
    const chA = channelKeyFor(a.item);
    const chB = channelKeyFor(b.item);
    if (chA !== chB) return chA < chB ? -1 : 1;
    const idA = String(a.item.id ?? "");
    const idB = String(b.item.id ?? "");
    if (idA !== idB) return idA < idB ? -1 : 1;
    return a.idx - b.idx;
  }

  function sortItemsStably(items) {
    return (items || [])
      .map((item, idx) => ({ item, idx }))
      .sort(compareOccurrences)
      .map(entry => entry.item);
  }

  function buildLabelGroups(data) {
    const byKey = new Map();
    const groups = [];
    const addOrigin = (origin, items) => {
      const originMap = new Map();
      (items || []).forEach((item, idx) => {
        const label = String(item.trial_type ?? "");
        let bucket = originMap.get(label);
        if (!bucket) {
          bucket = [];
          originMap.set(label, bucket);
        }
        bucket.push({ item, idx });
      });
      const labels = Array.from(originMap.keys()).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
      for (const label of labels) {
        const key = JSON.stringify([origin, label]);
        const sorted = originMap.get(label).sort(compareOccurrences).map(entry => entry.item);
        const group = { key, origin, label, items: sorted };
        byKey.set(key, group);
        groups.push(group);
      }
    };
    if (data) {
      addOrigin("local", data.annotations);
      addOrigin("source", data.source_markers);
    }
    return { groups, byKey };
  }

  function clearLabelNav() {
    selectedGroupKey = "";
    activeOccIndex = -1;
    activeOccId = null;
    renderLabelNav();
  }

  function reconcileLabelNav(groupState = buildLabelGroups(loadedData)) {
    const { byKey } = groupState;
    if (!selectedGroupKey) {
      activeOccIndex = -1;
      activeOccId = null;
      return null;
    }
    const group = byKey.get(selectedGroupKey);
    if (!group || !group.items.length) {
      selectedGroupKey = "";
      activeOccIndex = -1;
      activeOccId = null;
      return null;
    }
    let idx = activeOccId != null ? group.items.findIndex(item => item.id === activeOccId) : -1;
    if (idx < 0) {
      idx = Math.min(Math.max(0, activeOccIndex), group.items.length - 1);
    }
    activeOccIndex = idx;
    activeOccId = group.items[idx].id;
    return group;
  }

  function syncLabelNavDisabled(groupState = buildLabelGroups(loadedData)) {
    const { groups, byKey } = groupState;
    const activeGroup = selectedGroupKey ? byKey.get(selectedGroupKey) : null;
    const total = activeGroup ? activeGroup.items.length : 0;
    if (labelFilterEl) labelFilterEl.disabled = busy || !loadedData || groups.length === 0;
    if (labelPrevBtn) labelPrevBtn.disabled = busy || !activeGroup || total === 0 || activeOccIndex <= 0;
    if (labelNextBtn) labelNextBtn.disabled = busy || !activeGroup || total === 0 || activeOccIndex < 0 || activeOccIndex >= total - 1;
  }

  function renderLabelNav(groupState = buildLabelGroups(loadedData)) {
    const { groups } = groupState;
    const activeGroup = reconcileLabelNav(groupState);
    const prevLabel = tr("Previous occurrence", "上一处");
    const nextLabel = tr("Next occurrence", "下一处");
    setAttr(labelNavEl, "aria-label", tr("Label navigation", "按标签导航"));
    setAttr(labelFilterEl, "aria-label", tr("Filter by exact label", "按精确标签筛选"));
    if (labelPrevBtn) {
      labelPrevBtn.title = prevLabel;
      setAttr(labelPrevBtn, "aria-label", prevLabel);
    }
    if (labelNextBtn) {
      labelNextBtn.title = nextLabel;
      setAttr(labelNextBtn, "aria-label", nextLabel);
    }

    if (labelFilterEl) {
      labelFilterEl.replaceChildren();
      if (!loadedData || groups.length === 0) {
        const emptyOpt = document.createElement("option");
        emptyOpt.value = "";
        emptyOpt.textContent = tr("No labels", "无标签");
        labelFilterEl.append(emptyOpt);
        labelFilterEl.value = "";
      } else {
        const allOpt = document.createElement("option");
        allOpt.value = "";
        allOpt.textContent = tr("All labels", "全部标签");
        labelFilterEl.append(allOpt);
        for (const group of groups) {
          const opt = document.createElement("option");
          opt.value = group.key;
          const originTag = group.origin === "source" ? tr("Source", "采集") : tr("Local", "本地");
          opt.textContent = `${originTag} · ${group.label} (${group.items.length})`;
          if (opt.dataset) {
            opt.dataset.origin = group.origin;
            opt.dataset.label = group.label;
            opt.dataset.count = String(group.items.length);
          }
          labelFilterEl.append(opt);
        }
        labelFilterEl.value = activeGroup ? activeGroup.key : "";
      }
    }

    if (labelPosEl) {
      if (activeGroup && activeOccIndex >= 0) {
        const current = activeOccIndex + 1;
        const total = activeGroup.items.length;
        labelPosEl.textContent = `${current} / ${total}`;
        setAttr(labelPosEl, "aria-label", tr("Occurrence {current} of {total}", "第 {current} / {total} 处", { current, total }));
      } else if (!loadedData || groups.length === 0) {
        labelPosEl.textContent = "0 / 0";
        setAttr(labelPosEl, "aria-label", tr("No occurrences", "无匹配项"));
      } else {
        labelPosEl.textContent = "—";
        setAttr(labelPosEl, "aria-label", tr("All labels shown", "已显示全部标签"));
      }
    }

    syncLabelNavDisabled(groupState);
    return activeGroup;
  }

  function jumpToOccurrence(item) {
    if (!item || !context()) return;
    jump(Number(item.onset), jumpChannelFor(item));
  }

  function selectLabelGroup(nextKey) {
    if (busy || !loadedData || !context()) return;
    const groupState = buildLabelGroups(loadedData);
    if (!nextKey || !groupState.byKey.has(nextKey)) {
      selectedGroupKey = "";
      activeOccIndex = -1;
      activeOccId = null;
      renderList();
      return;
    }
    const group = groupState.byKey.get(nextKey);
    selectedGroupKey = group.key;
    activeOccIndex = group.items.length ? 0 : -1;
    activeOccId = group.items.length ? group.items[0].id : null;
    renderList();
    if (activeOccIndex >= 0) {
      jumpToOccurrence(group.items[activeOccIndex]);
    }
  }

  function stepLabelOccurrence(delta) {
    if (busy || !loadedData || !context() || !selectedGroupKey) return;
    const groupState = buildLabelGroups(loadedData);
    const activeGroup = reconcileLabelNav(groupState);
    if (!activeGroup || !activeGroup.items.length) {
      renderList();
      return;
    }
    const nextIdx = activeOccIndex + delta;
    if (nextIdx < 0 || nextIdx >= activeGroup.items.length) return;
    activeOccIndex = nextIdx;
    activeOccId = activeGroup.items[nextIdx].id;
    renderList();
    jumpToOccurrence(activeGroup.items[nextIdx]);
  }

  function fmtSec(v) {
    const num = Number(v);
    if (!Number.isFinite(num)) return "0";
    if (num === 0) return "0";
    return Number(num.toFixed(6)).toString();
  }

  function setStatus(renderFn, kind = "info") {
    statusSpec = renderFn ? { kind, render: renderFn } : null;
    if (!statusEl) return;
    if (!statusSpec) {
      statusEl.textContent = "";
      statusEl.className = "hint review-ann-status";
      return;
    }
    statusEl.textContent = statusSpec.render();
    statusEl.className = `hint review-ann-status ${kind === "error" ? "is-error" : kind === "ok" ? "is-ok" : ""}`.trim();
  }

  function setBusy(nextBusy) {
    busy = Boolean(nextBusy);
    [newBtn, importBtn, exportBtn, saveBtn, cancelBtn, chooseFileBtn, importSubmitBtn, importCancelBtn].forEach(btn => {
      if (btn) btn.disabled = busy;
    });
    listEl?.querySelectorAll("button").forEach(btn => { btn.disabled = busy; });
    syncLabelNavDisabled();
  }

  function closeEditors() {
    editingId = null;
    if (form) form.hidden = true;
    if (importBox) importBox.hidden = true;
  }

  function populateChannels(channels, selected = "") {
    if (!chSelect) return;
    chSelect.replaceChildren();
    chSelect.append(new Option(t("All channels (recording-wide)"), ""));
    for (const ch of channels || []) {
      chSelect.append(new Option(ch.name, ch.name));
    }
    chSelect.value = selected || "";
  }

  function renderExportBanner() {
    if (!exportWrap) return;
    exportWrap.replaceChildren();
    if (!exportInfo) {
      exportWrap.hidden = true;
      return;
    }
    exportWrap.hidden = false;
    const link = document.createElement("a");
    link.href = exportInfo.url;
    link.download = exportInfo.filename;
    link.className = "btn btn-xs";
    link.textContent = t("Download {filename}", { filename: exportInfo.filename });
    exportWrap.append(link);
  }

  function renderCount() {
    if (!countEl) return;
    if (!loadedData) {
      countEl.textContent = "";
      return;
    }
    const localCount = (loadedData.annotations || []).length;
    const srcCount = (loadedData.source_markers || []).length;
    countEl.textContent = srcCount > 0 ? `${localCount} + ${srcCount}` : String(localCount);
  }

  function renderList() {
    const groupState = buildLabelGroups(loadedData);
    const activeGroup = renderLabelNav(groupState);
    if (!listEl) return;
    listEl.replaceChildren();
    renderCount();
    renderExportBanner();
    if (!loadedData) return;

    if (activeGroup) {
      const readonly = activeGroup.origin === "source";
      const head = document.createElement("div");
      head.className = "review-ann-section";
      head.textContent = readonly
        ? tr("Acquisition markers · {label} ({count})", "采集标记 · {label}（{count}）", {
          label: activeGroup.label,
          count: activeGroup.items.length,
        })
        : tr("Local annotations · {label} ({count})", "本地标注 · {label}（{count}）", {
          label: activeGroup.label,
          count: activeGroup.items.length,
        });
      listEl.append(head);
      activeGroup.items.forEach((item, idx) => {
        listEl.append(buildItemRow(item, readonly, { active: idx === activeOccIndex, groupIdx: idx }));
      });
      return;
    }

    const locals = sortItemsStably(loadedData.annotations || []);
    const sources = sortItemsStably(loadedData.source_markers || []);

    if (!locals.length && !sources.length) {
      const empty = document.createElement("div");
      empty.className = "hint review-ann-empty";
      empty.textContent = t("No local annotations yet. Add one or import a BIDS events.tsv.");
      listEl.append(empty);
      return;
    }

    if (locals.length) {
      const head = document.createElement("div");
      head.className = "review-ann-section";
      head.textContent = t("Local annotations ({count})", { count: locals.length });
      listEl.append(head);
      for (const item of locals) {
        listEl.append(buildItemRow(item, false));
      }
    } else {
      const empty = document.createElement("div");
      empty.className = "hint review-ann-empty";
      empty.textContent = t("No local annotations yet. Add one or import a BIDS events.tsv.");
      listEl.append(empty);
    }

    if (sources.length) {
      const head = document.createElement("div");
      head.className = "review-ann-section";
      head.textContent = t("Acquisition markers ({count})", { count: sources.length });
      listEl.append(head);
      for (const marker of sources) {
        listEl.append(buildItemRow(marker, true));
      }
    }
  }

  function buildItemRow(item, readonly, navMeta = null) {
    const isActive = Boolean(navMeta?.active);
    const row = document.createElement("div");
    row.className = `review-ann-item ${readonly ? "is-source" : "is-local"}${isActive ? " is-active" : ""}`;
    row.dataset.annId = item.id;
    row.dataset.origin = readonly ? "source" : "local";
    if (isActive) {
      row.dataset.active = "true";
      if (row.style) row.style.outline = "1.5px solid var(--accent)";
    }

    const main = document.createElement("button");
    main.type = "button";
    main.className = "review-ann-jump";
    if (isActive) setAttr(main, "aria-current", "true");
    const title = document.createElement("strong");
    title.textContent = item.trial_type;
    const meta = document.createElement("span");
    meta.className = "mono-meta";
    const timeText = Number(item.duration) === 0
      ? t("{onset}s · point", { onset: fmtSec(item.onset) })
      : `${fmtSec(item.onset)}–${fmtSec(item.end_seconds)}s (${fmtSec(item.duration)}s)`;
    const chLabel = item.channel || (Array.isArray(item.channels) && item.channels.length ? item.channels.join(",") : "");
    meta.textContent = chLabel ? `${timeText} · ${chLabel}` : timeText;
    main.append(title, meta);
    main.addEventListener("click", () => {
      if (navMeta && typeof navMeta.groupIdx === "number" && selectedGroupKey) {
        activeOccIndex = navMeta.groupIdx;
        activeOccId = item.id;
        renderList();
      }
      jumpToOccurrence(item);
    });
    row.append(main);

    if (readonly) {
      const badge = document.createElement("span");
      badge.className = "review-ann-badge";
      badge.textContent = t("Source");
      row.append(badge);
    } else {
      const actions = document.createElement("div");
      actions.className = "review-ann-item-actions";
      const editBtn = document.createElement("button");
      editBtn.type = "button";
      editBtn.className = "btn btn-xs btn-ghost";
      editBtn.textContent = t("Edit");
      editBtn.disabled = busy;
      editBtn.addEventListener("click", () => openForm(item));

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn btn-xs btn-ghost";
      delBtn.textContent = t("Delete");
      delBtn.disabled = busy;
      delBtn.addEventListener("click", () => removeAnnotation(item.id));

      actions.append(editBtn, delBtn);
      row.append(actions);
    }
    return row;
  }

  function openForm(item = null, prefill = null) {
    const ctx = context();
    if (!ctx) return;
    if (panel) panel.open = true;
    if (importBox) importBox.hidden = true;
    editingId = item ? item.id : null;
    populateChannels(loadedData?.channels || ctx.channels || [], item ? (item.channel || "") : (prefill?.channel || ""));
    labelInput.value = item ? item.trial_type : (prefill?.trial_type || "");
    onsetInput.value = item ? fmtSec(item.onset) : (prefill && Number.isFinite(prefill.onset) ? fmtSec(prefill.onset) : "0");
    durInput.value = item ? fmtSec(item.duration) : (prefill && Number.isFinite(prefill.duration) ? fmtSec(prefill.duration) : "0");
    saveBtn.textContent = editingId ? t("Update") : t("Save");
    form.hidden = false;
    labelInput.focus();
  }

  function openImport() {
    const ctx = context();
    if (!ctx) return;
    if (panel) panel.open = true;
    if (form) form.hidden = true;
    editingId = null;
    importBox.hidden = false;
    importText.focus();
  }

  function reset() {
    serial++;
    owner = "";
    loadedData = null;
    exportInfo = null;
    setBusy(false);
    closeEditors();
    setStatus(null);
    clearLabelNav();
    if (listEl) listEl.replaceChildren();
    if (countEl) countEl.textContent = "";
    if (exportWrap) { exportWrap.replaceChildren(); exportWrap.hidden = true; }
    if (panel) panel.hidden = true;
    onChange?.();
  }

  async function sync(force = false) {
    const ctx = context();
    const nextKey = keyFor(ctx);
    if (!ctx) {
      if (owner || loadedData || selectedGroupKey || (panel && !panel.hidden)) reset();
      return;
    }
    if (panel) panel.hidden = false;
    if (!force && nextKey === owner && loadedData) return;

    const seq = ++serial;
    const contextChanged = nextKey !== owner;
    owner = nextKey;
    loadedData = null;
    exportInfo = null;
    closeEditors();
    if (contextChanged) {
      clearLabelNav();
    } else {
      syncLabelNavDisabled();
    }
    if (listEl) listEl.replaceChildren();
    if (countEl) countEl.textContent = "";
    if (exportWrap) { exportWrap.replaceChildren(); exportWrap.hidden = true; }
    setStatus(() => t("Loading annotations…"), "info");
    onChange?.();
    try {
      const data = await getJSON("/api/review-annotations", {
        case: ctx.case,
        recording: ctx.recording,
        recording_fingerprint: ctx.fingerprint,
      });
      if (!isCurrent(seq, nextKey)) return;
      loadedData = data;
      populateChannels(data.channels || ctx.channels || []);
      setStatus(null);
      renderList();
      onChange?.();
    } catch (err) {
      if (!isCurrent(seq, nextKey)) return;
      loadedData = null;
      clearLabelNav();
      setStatus(() => err.message, "error");
      onChange?.();
    }
  }

  async function submitForm(evt) {
    evt.preventDefault();
    const ctx = context();
    const expectedKey = keyFor(ctx);
    if (!ctx || busy) return;
    const onset = Number(onsetInput.value);
    const duration = Number(durInput.value);
    const trial_type = labelInput.value;
    const channel = chSelect.value || null;
    const seq = ++serial;
    setBusy(true);
    setStatus(() => (editingId ? t("Updating annotation…") : t("Saving annotation…")), "info");
    try {
      const endpoint = editingId ? "/api/review-annotations/update" : "/api/review-annotations";
      const body = {
        case: ctx.case,
        recording: ctx.recording,
        recording_fingerprint: ctx.fingerprint,
        onset,
        duration,
        trial_type,
        channel,
        ...(editingId ? { id: editingId } : {}),
        ...(loadedData?.revision != null ? { expected_revision: loadedData.revision } : {}),
      };
      const data = await postJSON(endpoint, body);
      if (!isCurrent(seq, expectedKey)) return;
      const wasEdit = Boolean(editingId);
      loadedData = data;
      exportInfo = null;
      closeEditors();
      setStatus(() => (wasEdit ? t("Annotation updated.") : t("Annotation saved.")), "ok");
      renderList();
      onChange?.();
    } catch (err) {
      if (!isCurrent(seq, expectedKey)) return;
      setStatus(() => err.message, "error");
    } finally {
      if (isCurrent(seq, expectedKey)) setBusy(false);
    }
  }

  async function removeAnnotation(id) {
    const ctx = context();
    const expectedKey = keyFor(ctx);
    if (!ctx || busy) return;
    const seq = ++serial;
    setBusy(true);
    setStatus(() => t("Deleting annotation…"), "info");
    try {
      const data = await postJSON("/api/review-annotations/delete", {
        case: ctx.case,
        recording: ctx.recording,
        recording_fingerprint: ctx.fingerprint,
        id,
        ...(loadedData?.revision != null ? { expected_revision: loadedData.revision } : {}),
      });
      if (!isCurrent(seq, expectedKey)) return;
      loadedData = data;
      exportInfo = null;
      if (editingId === id) closeEditors();
      setStatus(() => t("Annotation deleted."), "ok");
      renderList();
      onChange?.();
    } catch (err) {
      if (!isCurrent(seq, expectedKey)) return;
      setStatus(() => err.message, "error");
    } finally {
      if (isCurrent(seq, expectedKey)) setBusy(false);
    }
  }

  async function submitImport(rawText) {
    const ctx = context();
    const expectedKey = keyFor(ctx);
    if (!ctx || busy) return;
    const seq = ++serial;
    setBusy(true);
    setStatus(() => t("Importing events.tsv…"), "info");
    try {
      const data = await postJSON("/api/review-annotations/import", {
        case: ctx.case,
        recording: ctx.recording,
        recording_fingerprint: ctx.fingerprint,
        tsv_text: rawText,
        ...(loadedData?.revision != null ? { expected_revision: loadedData.revision } : {}),
      });
      if (!isCurrent(seq, expectedKey)) return;
      loadedData = data;
      exportInfo = null;
      importText.value = "";
      importBox.hidden = true;
      const imported = Number(data.imported || 0);
      const skipped = Number(data.skipped_duplicates || 0);
      setStatus(
        () => (skipped > 0
          ? t("Imported {imported} annotations ({skipped} duplicates skipped).", { imported, skipped })
          : t("Imported {imported} annotations.", { imported })),
        "ok",
      );
      renderList();
      onChange?.();
    } catch (err) {
      if (!isCurrent(seq, expectedKey)) return;
      setStatus(() => err.message, "error");
    } finally {
      if (isCurrent(seq, expectedKey)) setBusy(false);
    }
  }

  async function runExport() {
    const ctx = context();
    const expectedKey = keyFor(ctx);
    if (!ctx || busy) return;
    const seq = ++serial;
    setBusy(true);
    setStatus(() => t("Exporting events.tsv…"), "info");
    try {
      const data = await postJSON("/api/review-annotations/export", {
        case: ctx.case,
        recording: ctx.recording,
        recording_fingerprint: ctx.fingerprint,
      });
      if (!isCurrent(seq, expectedKey)) return;
      exportInfo = { url: data.tsv_url, filename: data.filename, count: data.count };
      renderExportBanner();
      setStatus(() => t("Exported {count} annotations to {filename}.", { count: data.count, filename: data.filename }), "ok");
      if (data.tsv_url) {
        const a = document.createElement("a");
        a.href = data.tsv_url;
        a.download = data.filename;
        document.body.appendChild(a);
        a.click();
        a.remove();
      }
    } catch (err) {
      if (!isCurrent(seq, expectedKey)) return;
      setStatus(() => err.message, "error");
    } finally {
      if (isCurrent(seq, expectedKey)) setBusy(false);
    }
  }

  function prefillFromSelection() {
    const ctx = context();
    if (!ctx) return;
    const sel = selection?.();
    if (!sel || !Number.isFinite(sel.onset) || !Number.isFinite(sel.duration)) {
      openForm(null);
      return;
    }
    openForm(null, { onset: sel.onset, duration: sel.duration, channel: sel.channel || "" });
    if (sel.montageNote) {
      setStatus(() => t("Channel left recording-wide because display is in derived/bipolar montage."), "info");
    }
  }

  function renderLanguage() {
    if (statusSpec) setStatus(statusSpec.render, statusSpec.kind);
    if (form && !form.hidden) {
      const prevCh = chSelect.value;
      populateChannels(loadedData?.channels || context()?.channels || [], prevCh);
      saveBtn.textContent = editingId ? t("Update") : t("Save");
    }
    renderList();
  }

  function sourceMarkersFor(recordingSpec) {
    if (!recordingSpec || !Array.isArray(recordingSpec.markers)) return [];
    const byId = new Map((recordingSpec.channels || []).map(c => [c.id, c.name]));
    return recordingSpec.markers.map((m, i) => {
      const chs = (m.channels || []).map(tok => byId.get(tok) || tok);
      const start = Number(m.start || 0);
      const end = Number(m.end != null ? m.end : start);
      return {
        id: `src_${i}`,
        onset: start,
        duration: Math.max(0, end - start),
        end_seconds: end,
        trial_type: String(m.label || ""),
        channel: chs.length === 1 ? chs[0] : null,
        channels: chs,
        readonly: true,
      };
    });
  }

  function activeLocalAnnotations(data, blinded) {
    if (blinded || !loadedData || !data) return [];
    if (
      loadedData.case !== data.case ||
      loadedData.recording !== data.recording ||
      loadedData.recording_fingerprint !== data.recording_fingerprint
    ) {
      return [];
    }
    return loadedData.annotations || [];
  }

  function drawTag(ctx, x, y, text, bg, fg, minX, maxX) {
    ctx.font = "600 9.5px ui-monospace, Menlo, monospace";
    const clipped = text.length > 26 ? `${text.slice(0, 25)}…` : text;
    const tw = ctx.measureText(clipped).width;
    const bw = Math.min(maxX - minX, tw + 8);
    const bx = Math.max(minX, Math.min(maxX - bw, x));
    ctx.fillStyle = bg;
    ctx.beginPath();
    ctx.roundRect(bx, y, bw, 13, 3);
    ctx.fill();
    ctx.fillStyle = fg;
    ctx.textAlign = "left";
    ctx.fillText(clipped, bx + 4, y + 9.5, bw - 6);
    return bx + bw + 3;
  }

  function drawWaveformOverlays(ctx, opts) {
    const { data, traces, padL, padT, pw, ph, rowH, t0, t1, xOf, yOfRow, theme, blinded, recordingSpec } = opts;
    if (!data || !pw || !ph) return;
    const sources = sourceMarkersFor(recordingSpec);
    const locals = activeLocalAnnotations(data, blinded);
    if (!sources.length && !locals.length) return;

    const visStart = Math.min(t0, t1);
    const visEnd = Math.max(t0, t1);
    const plotRight = padL + pw;
    const isAcquiredDisplay = data.montage === "acquired";
    const acquiredRowById = new Map();
    const acquiredRowByName = new Map();
    if (isAcquiredDisplay) {
      traces.forEach((tr, idx) => {
        if (tr.channel_space === "acquired") {
          acquiredRowById.set(tr.channel_id, idx);
          acquiredRowByName.set(tr.channel_name, idx);
        }
      });
    }

    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, pw, ph);
    ctx.clip();

    const srcStroke = theme === "dark" ? "#c084fc" : "#7c3aed";
    const srcFill = theme === "dark" ? "rgba(192, 132, 252, 0.14)" : "rgba(124, 58, 237, 0.10)";
    const srcPillBg = theme === "dark" ? "rgba(88, 28, 135, 0.90)" : "rgba(124, 58, 237, 0.88)";

    const locStroke = theme === "dark" ? "#2dd4bf" : "#0f766e";
    const locFill = theme === "dark" ? "rgba(45, 212, 191, 0.17)" : "rgba(13, 148, 136, 0.13)";
    const locPillBg = theme === "dark" ? "rgba(17, 94, 89, 0.92)" : "rgba(15, 118, 110, 0.90)";

    let railSrcNextX = padL + 2;
    let railLocNextX = padL + 2;

    for (const marker of sources) {
      if (marker.end_seconds < visStart || marker.onset > visEnd) continue;
      const xa = xOf(marker.onset);
      const xb = xOf(marker.end_seconds);
      const isPoint = marker.duration <= 0;
      const matchedRows = isAcquiredDisplay && marker.channels.length
        ? marker.channels.map(ch => acquiredRowByName.get(ch)).filter(idx => idx !== undefined)
        : [];

      if (matchedRows.length) {
        for (const ri of matchedRows) {
          const ry = yOfRow(ri) + 1;
          if (ry + rowH < padT || ry > padT + ph) continue;
          if (isPoint) {
            ctx.strokeStyle = srcStroke;
            ctx.lineWidth = 1.4;
            ctx.setLineDash([3, 2]);
            ctx.beginPath();
            ctx.moveTo(xa, ry);
            ctx.lineTo(xa, ry + rowH - 2);
            ctx.stroke();
            ctx.setLineDash([]);
          } else {
            ctx.fillStyle = srcFill;
            ctx.fillRect(xa, ry, Math.max(3, xb - xa), rowH - 2);
            ctx.strokeStyle = srcStroke;
            ctx.lineWidth = 1.1;
            ctx.setLineDash([3, 2]);
            ctx.strokeRect(xa, ry, Math.max(3, xb - xa), rowH - 2);
            ctx.setLineDash([]);
          }
        }
      } else {
        if (!isPoint) {
          ctx.fillStyle = srcFill;
          ctx.fillRect(xa, padT, Math.max(2, xb - xa), ph);
        }
        ctx.strokeStyle = srcStroke;
        ctx.lineWidth = 1.2;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(xa, padT);
        ctx.lineTo(xa, padT + ph);
        if (!isPoint) {
          ctx.moveTo(xb, padT);
          ctx.lineTo(xb, padT + ph);
        }
        ctx.stroke();
        ctx.setLineDash([]);
      }

      const tagText = marker.channel && !matchedRows.length
        ? `[${marker.channel}] ${marker.trial_type}`
        : marker.trial_type;
      const tagX = Math.max(railSrcNextX, Math.max(padL + 2, xa + 2));
      if (tagX < plotRight - 18) {
        railSrcNextX = drawTag(ctx, tagX, padT + 2, tagText, srcPillBg, "#ffffff", padL + 2, plotRight - 2);
      }
    }

    for (const ann of locals) {
      if (ann.end_seconds < visStart || ann.onset > visEnd) continue;
      const xa = xOf(ann.onset);
      const xb = xOf(ann.end_seconds);
      const isPoint = Number(ann.duration) <= 0;
      let rowIdx = undefined;
      if (ann.channel && isAcquiredDisplay) {
        rowIdx = (ann.channel_id && acquiredRowById.get(ann.channel_id)) ?? acquiredRowByName.get(ann.channel);
      }

      if (rowIdx !== undefined) {
        const ry = yOfRow(rowIdx) + 2;
        const rh = Math.max(6, rowH - 4);
        if (ry + rh >= padT && ry <= padT + ph) {
          if (isPoint) {
            ctx.strokeStyle = locStroke;
            ctx.lineWidth = 1.8;
            ctx.beginPath();
            ctx.moveTo(xa, ry);
            ctx.lineTo(xa, ry + rh);
            ctx.stroke();
            ctx.fillStyle = locStroke;
            ctx.beginPath();
            ctx.moveTo(xa, ry);
            ctx.lineTo(xa + 4, ry + 4);
            ctx.lineTo(xa, ry + 8);
            ctx.lineTo(xa - 4, ry + 4);
            ctx.closePath();
            ctx.fill();
          } else {
            ctx.fillStyle = locFill;
            ctx.fillRect(xa, ry, Math.max(4, xb - xa), rh);
            ctx.strokeStyle = locStroke;
            ctx.lineWidth = 1.5;
            ctx.strokeRect(xa, ry, Math.max(4, xb - xa), rh);
          }
          drawTag(ctx, Math.max(padL + 2, xa + 3), ry + 1, ann.trial_type, locPillBg, "#ffffff", padL + 2, plotRight - 2);
        }
      } else {
        if (!isPoint) {
          ctx.fillStyle = locFill;
          ctx.fillRect(xa, padT, Math.max(3, xb - xa), ph);
        }
        ctx.strokeStyle = locStroke;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(xa, padT);
        ctx.lineTo(xa, padT + ph);
        if (!isPoint) {
          ctx.moveTo(xb, padT);
          ctx.lineTo(xb, padT + ph);
        }
        ctx.stroke();
        if (isPoint) {
          ctx.fillStyle = locStroke;
          ctx.beginPath();
          ctx.moveTo(xa, padT + 16);
          ctx.lineTo(xa + 4, padT + 20);
          ctx.lineTo(xa, padT + 24);
          ctx.lineTo(xa - 4, padT + 20);
          ctx.closePath();
          ctx.fill();
        }
        const tagText = ann.channel ? `[${ann.channel}] ${ann.trial_type}` : ann.trial_type;
        const railY = sources.some(m => m.end_seconds >= visStart && m.onset <= visEnd) ? padT + 17 : padT + 2;
        const tagX = Math.max(railLocNextX, Math.max(padL + 2, xa + 2));
        if (tagX < plotRight - 18) {
          railLocNextX = drawTag(ctx, tagX, railY, tagText, locPillBg, "#ffffff", padL + 2, plotRight - 2);
        }
      }
    }
    ctx.restore();
  }

  function drawMinimapOverlays(ctx, opts) {
    const { padL, pw, h, dur, xOf, theme, blinded, recordingSpec, data } = opts;
    if (!pw || !dur) return;
    const sources = sourceMarkersFor(recordingSpec);
    const locals = activeLocalAnnotations(data || (loadedData && {
      case: loadedData.case,
      recording: loadedData.recording,
      recording_fingerprint: loadedData.recording_fingerprint,
    }), blinded);
    if (!sources.length && !locals.length) return;

    const srcColor = theme === "dark" ? "#c084fc" : "#7c3aed";
    const locColor = theme === "dark" ? "#2dd4bf" : "#0f766e";
    const maxRight = padL + pw;

    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, 0, pw, h);
    ctx.clip();

    let nextLblX = padL + 2;
    ctx.font = "600 8.5px ui-monospace, Menlo, monospace";
    ctx.textAlign = "left";

    for (const marker of sources) {
      const xa = xOf(marker.onset);
      const xb = xOf(marker.end_seconds);
      ctx.fillStyle = srcColor;
      if (marker.duration > 0) {
        ctx.fillRect(xa, 2, Math.max(2, xb - xa), 4);
      } else {
        ctx.fillRect(xa - 1, 2, 2, 7);
      }
      if (xa >= nextLblX && xa < maxRight - 24) {
        const short = marker.trial_type.slice(0, 12);
        ctx.fillText(short, xa + 3, 9.5);
        nextLblX = xa + 3 + ctx.measureText(short).width + 6;
      }
    }

    let nextLocalLabelX = padL + 2;
    for (const ann of locals) {
      const xa = xOf(ann.onset);
      const xb = xOf(ann.end_seconds);
      ctx.fillStyle = locColor;
      if (Number(ann.duration) > 0) {
        ctx.fillRect(xa, 7, Math.max(2.5, xb - xa), 4.5);
      } else {
        ctx.fillRect(xa - 1, 6, 2, 8);
      }
      if (xa >= nextLocalLabelX && xa < maxRight - 24) {
        const short = ann.trial_type.slice(0, 12);
        ctx.fillText(short, xa + 3, Math.min(h - 1, 21));
        nextLocalLabelX = xa + 3 + ctx.measureText(short).width + 6;
      }
    }
    ctx.restore();
  }

  newBtn?.addEventListener("click", () => openForm(null));
  cancelBtn?.addEventListener("click", () => { closeEditors(); setStatus(null); });
  form?.addEventListener("submit", submitForm);
  importBtn?.addEventListener("click", openImport);
  importCancelBtn?.addEventListener("click", () => { importBox.hidden = true; setStatus(null); });
  chooseFileBtn?.addEventListener("click", () => importFile?.click());
  importFile?.addEventListener("change", async () => {
    const file = importFile.files?.[0];
    importFile.value = "";
    if (!file) return;
    try {
      const txt = await file.text();
      importText.value = txt;
      await submitImport(txt);
    } catch (err) {
      setStatus(() => err.message, "error");
    }
  });
  importSubmitBtn?.addEventListener("click", () => submitImport(importText.value));
  exportBtn?.addEventListener("click", runExport);
  labelFilterEl?.addEventListener("change", () => selectLabelGroup(labelFilterEl.value));
  labelPrevBtn?.addEventListener("click", () => stepLabelOccurrence(-1));
  labelNextBtn?.addEventListener("click", () => stepLabelOccurrence(1));
  renderLabelNav();

  return {
    sync,
    reset,
    prefillFromSelection,
    renderLanguage,
    drawWaveformOverlays,
    drawMinimapOverlays,
    getState: () => loadedData,
  };
};
