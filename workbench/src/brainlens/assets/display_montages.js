// Reader display montages: common average reference, custom bipolar pairs, the standard 10-20
// longitudinal montage and polarity. The server re-references the full-rate acquired signal and
// decimates afterwards; this module only keeps the request state and the JSON import/export dialog.
function createDisplayMontages({ state, reload, toast, getJSON }) {
  const { t } = window.brainlensI18n;
  const byId = (id) => document.getElementById(id);
  const CUSTOM = "custom_bipolar";
  const AVERAGE = "average";
  const LONGITUDINAL = "longitudinal_bipolar";
  const KINDS = [AVERAGE, CUSTOM, LONGITUDINAL];
  // Custom montages belong to one recording: a saved file is only reused for the same fingerprint.
  const customByRecording = new Map();
  const poolByRecording = new Map();
  let derivedLock = false;
  let pending = null;

  const st = () => state();
  const fingerprint = () => st().active?.recording_spec?.fingerprint || "";
  const select = () => byId("montageSelect");
  const option = (kind) => select().querySelector(`option[value="${kind}"]`);

  function requestParams() {
    const s = st();
    const key = fingerprint();
    const params = { polarity: s.polarity === "negative_up" ? "negative_up" : "positive_up" };
    if (s.montage === CUSTOM) params.montage_json = customByRecording.get(key) || null;
    if (s.montage === AVERAGE && poolByRecording.has(key)) params.reference_pool = poolByRecording.get(key).join(",");
    return params;
  }

  // The toggle follows the request; the badge follows the rendered response so it never leads the screen.
  function sync(data) {
    const options = data.montage_options || {};
    for (const kind of KINDS) {
      const el = option(kind);
      if (!el) continue;
      const reason = derivedLock ? t("unavailable for a derived run reference") : options[kind]?.reason;
      el.disabled = derivedLock || !options[kind]?.available;
      el.title = el.disabled ? (reason ? t("Display montage unavailable: {reason}", { reason }) : "") : "";
    }
    byId("polarityChk").checked = st().polarity === "negative_up";
    const badge = byId("polarityBadge");
    const negative = data.polarity === "negative_up";
    badge.classList.toggle("hidden", !negative);
    badge.textContent = negative ? t("Polarity: negative up (−↑)") : "";
  }

  function syncOptions(effectiveReferenceMode) {
    derivedLock = effectiveReferenceMode !== "original";
    if (derivedLock && KINDS.includes(st().montage)) {
      st().montage = "acquired";
      select().value = "acquired";
    }
  }

  // A custom montage is bound to one recording's channel identities; another recording shows Acquired.
  function recordingChanged() {
    if (st().montage === CUSTOM && !customByRecording.get(fingerprint())) {
      st().montage = "acquired";
      select().value = "acquired";
      toast(() => t("Custom montage belongs to another recording; showing Acquired"), 3200);
    }
  }

  function templateText() {
    const channels = (st().active?.recording_spec?.channels || []).filter((ch) => ch.unit === "V" && !ch.is_auxiliary);
    const [a, b] = channels.map((ch) => ch.name);
    return JSON.stringify({
      format: "brainlens-display-montage", version: 1, kind: CUSTOM, name: t("My montage"),
      pairs: [{ name: a && b ? `${a}-${b}` : "", anode: a || "", cathode: b || "" }],
    }, null, 2);
  }

  // Choosing "Custom bipolar…" without a saved montage asks for one first; Cancel keeps the current montage.
  function willSelect(value) {
    if (value !== CUSTOM || customByRecording.get(fingerprint())) return Promise.resolve(value);
    return openDialog();
  }

  function openDialog() {
    const dialog = byId("montageDialog");
    const area = byId("montageJson");
    const key = fingerprint();
    const rendered = st().mcData?.montage_details;
    const current = [CUSTOM, AVERAGE].includes(rendered?.kind) ? rendered.document : null;
    area.value = current ? JSON.stringify(current, null, 2) : (customByRecording.get(key) || templateText());
    setError("");
    byId("montageSummary").textContent = "";
    return new Promise((resolve) => {
      pending = { resolve, key };
      dialog.showModal();
      area.focus();
    });
  }

  function setError(message) {
    const el = byId("montageError");
    el.textContent = message || "";
    el.classList.toggle("hidden", !message);
  }

  function validateShape(text) {
    let doc;
    try {
      doc = JSON.parse(text);
    } catch (err) {
      throw new Error(t("Montage JSON is not valid: {message}", { message: err.message }));
    }
    if (Array.isArray(doc)) doc = { kind: CUSTOM, pairs: doc };
    if (!doc || typeof doc !== "object" || doc.format !== undefined && doc.format !== "brainlens-display-montage") {
      throw new Error(t("Expected a display montage document (format \"brainlens-display-montage\")."));
    }
    if ((doc.kind || CUSTOM) === CUSTOM) {
      if (!Array.isArray(doc.pairs) || !doc.pairs.length) throw new Error(t("A bipolar montage needs a non-empty \"pairs\" list."));
      doc.pairs.forEach((pair, index) => {
        if (!pair || typeof pair !== "object" || typeof pair.anode !== "string" || typeof pair.cathode !== "string") {
          throw new Error(t("Pair {index}: anode and cathode must be channel names.", { index: index + 1 }));
        }
      });
    } else if (doc.kind !== AVERAGE || !Array.isArray(doc.reference_channels) || !doc.reference_channels.length) {
      throw new Error(t("An average montage needs a non-empty \"reference_channels\" list."));
    }
    return doc;
  }

  async function resolveDocument(doc, s) {
    if (doc.recording && ((doc.recording.fingerprint && doc.recording.fingerprint !== fingerprint())
        || (doc.recording.id && doc.recording.id !== s.active?.recording_spec?.id))) {
      throw new Error(t("Custom montage belongs to another recording; showing Acquired"));
    }
    const bipolar = (doc.kind || CUSTOM) === CUSTOM;
    return getJSON("/api/multichannel", {
      case: s.caseSlug, recording: s.recording, run_name: s.runName,
      montage: bipolar ? CUSTOM : AVERAGE, page_size: 1, duration_seconds: 0.25,
      montage_json: bipolar ? JSON.stringify(doc) : null,
      reference_pool: bipolar ? null : doc.reference_channels.join(","),
    });
  }

  // The server binds every name to an acquired channel identity; show its verdict next to the editor.
  async function apply() {
    const dialog = byId("montageDialog");
    const text = byId("montageJson").value;
    const key = fingerprint();
    const s = st();
    let doc;
    try {
      doc = validateShape(text);
    } catch (err) {
      setError(err.message);
      return;
    }
    byId("montageApplyBtn").disabled = true;
    setError("");
    try {
      const bipolar = (doc.kind || CUSTOM) === CUSTOM;
      const data = await resolveDocument(doc, s);
      if (!pending || pending.key !== key || key !== fingerprint()) return;
      const rows = data.montage_details?.rows || [];
      byId("montageSummary").textContent = t("{count} channel combination(s): {rows}", {
        count: rows.length,
        rows: rows.slice(0, 12).map((row) => (row.pair ? `${row.label} (${row.pair[0]} − ${row.pair[1]})` : row.label)).join(", ") + (rows.length > 12 ? "…" : ""),
      });
      if (bipolar) customByRecording.set(key, JSON.stringify(data.montage_details.document));
      else poolByRecording.set(key, doc.reference_channels);
      const resolve = pending.resolve;
      pending = null;
      s.montage = bipolar ? CUSTOM : AVERAGE;
      s.calKey = "";
      dialog.close();
      // Both callers reload once the choice is settled.
      resolve(s.montage);
    } catch (err) {
      setError(err.message);
    } finally {
      byId("montageApplyBtn").disabled = false;
    }
  }

  async function exportJson() {
    const text = byId("montageJson").value.trim();
    if (!text) {
      setError(t("Enter or import a montage before exporting."));
      return;
    }
    const request = pending;
    let documentToSave;
    try {
      const data = await resolveDocument(validateShape(text), st());
      if (!request || request !== pending || request.key !== fingerprint()) return;
      documentToSave = data.montage_details.document;
    } catch (err) {
      if (pending === request) setError(err.message);
      return;
    }
    const blob = new Blob([JSON.stringify(documentToSave, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `brainlens-montage-${st().recording || "recording"}.json`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    toast(() => t("Exported montage JSON"));
  }

  function bind() {
    byId("montageDialog").addEventListener("close", () => {
      if (pending) {
        const resolve = pending.resolve;
        pending = null;
        resolve(null);
      }
    });
    byId("montageApplyBtn").addEventListener("click", apply);
    byId("montageForm").addEventListener("submit", (e) => { e.preventDefault(); apply(); });
    byId("montageCancelBtn").addEventListener("click", () => byId("montageDialog").close());
    byId("montageExportBtn").addEventListener("click", exportJson);
    byId("montageFile").addEventListener("change", async (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      try {
        byId("montageJson").value = await file.text();
        setError("");
      } catch (err) {
        setError(err.message);
      }
      e.target.value = "";
    });
    byId("montageJsonBtn").addEventListener("click", async () => {
      const next = await openDialog();
      if (!next) return;
      st().montage = next;
      st().calKey = "";
      select().value = next;
      await reload();
    });
    byId("polarityChk").addEventListener("change", async (e) => {
      st().polarity = e.target.checked ? "negative_up" : "positive_up";
      st().calKey = "";
      await reload();
    });
  }

  function render() {
    const badge = byId("polarityBadge");
    if (!badge.classList.contains("hidden")) badge.textContent = t("Polarity: negative up (−↑)");
    if (st().mcData) sync(st().mcData);
  }

  const isPairRow = (name) => {
    const trace = (st().mcData?.traces || []).find((row) => row.channel_name === name);
    return Boolean(trace && trace.pair);
  };

  return { requestParams, sync, syncOptions, recordingChanged, willSelect, bind, render, isPairRow };
}
