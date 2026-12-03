"use strict";

window.createImagingPanel = function ({element, context, getJSON, postJSON, openContact}) {
  const tr = (en, zh) => window.brainlensI18n.language === "zh-CN" ? zh : en;
  const node = (tag, text) => {
    const result = document.createElement(tag);
    if (text !== undefined) result.textContent = text;
    return result;
  };
  const panel = node("details"), title = node("summary"), toolbar = node("div");
  const source = node("p"), status = node("p"), planes = node("div"), metrics = node("details");
  const surface = node("section");
  const register = node("button"), open = node("button"), contacts = node("select"), blend = node("input");
  const contactLabel = node("label"), contactText = node("span"), blendLabel = node("label"), blendText = node("span");
  panel.id = "imagingPanel";
  toolbar.className = "long-toolbar";
  planes.style.cssText = "display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,190px),1fr));gap:8px";
  status.setAttribute("role", "status");
  source.className = status.className = "hint";
  for (const b of [register, open]) { b.type = "button"; b.className = "btn btn-xs"; }
  contactLabel.append(contactText, contacts);
  blend.type = "range"; blend.min = "0"; blend.max = "100"; blend.value = "35";
  blendLabel.append(blendText, blend);
  toolbar.append(register, contactLabel, blendLabel, open);
  panel.append(title, toolbar, source, status, surface, planes, metrics);
  element.replaceChildren(panel);
  let key = "", language = "", info = null, pendingContact = null, slice = null, rendered = [];
  let infoRequest = 0, sliceRequest = 0;
  const getKey = c => c && JSON.stringify([c.case, c.recording, c.fingerprint]);
  const current = () => key && getKey(context()) === key;
  const query = () => ({case: context().case, recording: context().recording});
  const contactFor = label => {
    if (!info?.available || !label) return null;
    if (Object.hasOwn(info.contacts, label)) return label;
    const matches = Object.keys(info.contacts).filter(k => info.contacts[k].channel === label);
    return matches.length === 1 ? matches[0] : null;
  };
  const pos = x => x.map(n => n.toFixed(1)).join(", ");
  function names() {
    title.textContent = tr("MRI / CT and implanted contacts", "MRI / CT 与植入触点");
    register.textContent = tr("Load local registration", "载入本地配准结果");
    contactText.textContent = tr("Contact ", "触点 ");
    blendText.textContent = tr("CT opacity ", "CT 不透明度 ");
    open.textContent = tr("Open waveform", "打开波形");
  }
  function clearSlice() {
    ++sliceRequest;
    slice = null;
    rendered = [];
    planes.replaceChildren();
    open.disabled = true;
  }
  function updateInfo() {
    const ready = Boolean(info?.available);
    const mapping = info?.recorded_surface;
    surface.replaceChildren();
    surface.hidden = !mapping;
    if (mapping) {
      const space = mapping.template ? tr("Template coordinates", "模板坐标") : tr("Recorded coordinates", "录制坐标");
      surface.append(node("strong", tr("Contact-to-surface coordinates", "触点到表面的坐标变换")),
        node("p", space + " · " + mapping.contact_coordinate_system + " (" + mapping.contact_units + ") → " +
          mapping.coordinate_system + " (" + (mapping.units || tr("units unspecified", "单位未说明")) + ")"));
      const matrix = mapping.alignment?.matrix;
      if (matrix) surface.append(node("pre", matrix.map(row => row.join("  ")).join("\n")));
      else surface.append(node("p", tr("No explicit matrix supplied.", "未提供显式矩阵。")));
    }
    contactLabel.hidden = blendLabel.hidden = metrics.hidden = open.hidden = !ready;
    if (!ready) { source.textContent = ""; metrics.replaceChildren(); return; }
    const space = info.reference.template ? tr("Template", "模板") :
      info.synthetic ? tr("Synthetic", "合成") : tr("Patient-native", "患者原生");
    source.textContent = space
      + " · " + info.reference.frame + " · RAS mm · " + info.source;
    contacts.replaceChildren(...Object.keys(info.contacts).map(name => {
      const option = node("option", name); option.value = name; return option;
    }));
    const table = node("table"), head = node("tr");
    head.append(node("th", tr("Contact", "触点")), node("th", tr("Error (mm)", "误差（mm）")), node("th", tr("Status", "状态")));
    table.append(head);
    const labels = {checked: tr("Checked", "已核对"), outside_image: tr("Outside image", "影像外"),
      above_declared_tolerance: tr("Above declared tolerance", "超过预设误差"),
      missing_contact: tr("Missing contact", "缺少触点"), no_manual_reference: tr("No manual reference", "无人工参考")};
    for (const row of info.landmarks.rows) {
      const line = node("tr");
      line.append(node("td", row.contact), node("td", row.error_mm == null ? "—" : row.error_mm.toFixed(2)),
                  node("td", labels[row.status] || row.status));
      table.append(line);
    }
    const summary = node("summary", tr("Contact checks", "触点核对") + " · " +
      tr("Manual references ", "人工参考 ") + info.landmarks.reference_count + " · " +
      tr("Failed ", "失败 ") + info.landmarks.failure_count +
      (info.landmarks.reference_tolerance_mm == null ? "" : " · ≤ " + info.landmarks.reference_tolerance_mm + " mm"));
    metrics.replaceChildren(summary, table);
  }
  function clear() {
    ++infoRequest;
    clearSlice();
    info = pendingContact = null;
    contacts.replaceChildren();
    register.disabled = false;
    status.textContent = "";
    updateInfo();
  }
  async function load(registerNow = false) {
    if (!current() || !panel.open) return;
    const request = ++infoRequest;
    clearSlice();
    register.disabled = true;
    status.textContent = tr("Loading registration…", "正在读取配准结果…");
    try {
      const result = registerNow ? await postJSON("/api/imaging/register", query()) : await getJSON("/api/imaging", query());
      if (request !== infoRequest || !current()) return;
      if (result.recording_fingerprint !== context().fingerprint) throw new Error(tr("Recording changed.", "录制已改变。"));
      info = result;
      updateInfo();
      if (!info.available) {
        status.textContent = tr("Place a .imaging.json manifest beside this recording, then load it.",
                                "将 .imaging.json 配准文件放在此录制旁，然后载入。");
        return;
      }
      const labels = Object.keys(info.contacts);
      const initial = contactFor(pendingContact || context().channel) ||
        labels.find(k => info.contacts[k].mri.inside && info.contacts[k].ct.inside) || labels[0];
      pendingContact = null;
      await showSlices({contact: initial});
    } catch (err) {
      if (request !== infoRequest || !current()) return;
      info = null;
      updateInfo();
      status.textContent = err.message;
    } finally {
      if (request === infoRequest) register.disabled = false;
    }
  }

  const decode = encoded => {
    const image = new Image();
    image.src = "data:image/png;base64," + encoded;
    return image.decode().then(() => image);
  };
  function paint() {
    for (const {plane, canvas, mri, ct} of rendered) {
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "black"; ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(mri, 0, 0);
      ctx.globalAlpha = Number(blend.value) / 100;
      ctx.drawImage(ct, 0, 0);
      ctx.globalAlpha = 1;
      const [x, y] = plane.crosshair;
      ctx.strokeStyle = "#00e096"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x + .5, 0); ctx.lineTo(x + .5, canvas.height);
      ctx.moveTo(0, y + .5); ctx.lineTo(canvas.width, y + .5); ctx.stroke();
    }
  }
  function worldAt(plane, x, y) {
    const xyz = slice.world_mm.slice(), [h, v] = plane.axes;
    xyz[h] = plane.origin_uv_mm[0] + x * plane.pixel_mm;
    xyz[v] = plane.origin_uv_mm[1] - y * plane.pixel_mm;
    return xyz;
  }
  async function showSlices(selector) {
    if (!current() || !info?.available || !panel.open) return;
    clearSlice();
    const request = sliceRequest;
    contacts.value = selector.contact || "";
    status.textContent = tr("Loading slices…", "正在读取切片…");
    try {
      const result = await getJSON("/api/imaging/slices", {...query(), registration_id: info.registration_id, ...selector});
      if (request !== sliceRequest || !current() || result.registration_id !== info.registration_id) return;
      const decoded = await Promise.all(result.planes.map(async plane => ({
        plane, canvas: node("canvas"), mri: await decode(plane.mri_png), ct: await decode(plane.ct_png),
      })));
      if (request !== sliceRequest || !current() || !panel.open) return;
      slice = result;
      rendered = decoded;
      const planeNames = {axial: tr("Axial", "轴位"), coronal: tr("Coronal", "冠状位"), sagittal: tr("Sagittal", "矢状位")};
      for (const {plane, canvas} of rendered) {
        const figure = node("figure");
        figure.style.margin = "0";
        figure.append(node("figcaption", planeNames[plane.plane] + " · " + plane.edges.left + " → " +
          plane.edges.right + " · " + plane.edges.top + " ↓ " + plane.edges.bottom), canvas);
        canvas.width = plane.width; canvas.height = plane.height;
        canvas.style.cssText = "width:100%;height:auto;cursor:crosshair";
        canvas.tabIndex = 0;
        canvas.setAttribute("aria-label", planeNames[plane.plane] + " · " +
          tr("Click or use arrow keys to move the crosshair", "点击或使用方向键移动十字线"));
        const move = (x, y) => {
          if (!slice || request !== sliceRequest || !current()) return;
          const xyz = worldAt(plane, x, y);
          showSlices({x: xyz[0], y: xyz[1], z: xyz[2]});
        };
        canvas.addEventListener("click", e => {
          const rect = canvas.getBoundingClientRect();
          move((e.clientX - rect.left) / rect.width * plane.width - .5,
               (e.clientY - rect.top) / rect.height * plane.height - .5);
        });
        canvas.addEventListener("keydown", e => {
          if (!["ArrowLeft","ArrowRight","ArrowUp","ArrowDown"].includes(e.key)) return;
          e.preventDefault(); e.stopPropagation();
          move(plane.crosshair[0] + Number(e.key === "ArrowRight") - Number(e.key === "ArrowLeft"),
               plane.crosshair[1] + Number(e.key === "ArrowDown") - Number(e.key === "ArrowUp"));
          const index = result.planes.indexOf(plane);
          // The replacement canvas receives focus when this slice request resolves.
          focusNext = index;
        });
        planes.append(figure);
      }
      paint();
      if (focusNext !== null) { rendered[focusNext]?.canvas.focus({preventScroll:true}); focusNext = null; }
      open.disabled = !info.contacts[result.contact]?.channel;
      const warning = ["mri", "ct"].filter(name => result.readouts[name].intensity === null);
      status.textContent = (result.contact ? result.contact + " · " : "") + "RAS " + pos(result.world_mm) + " mm" +
        (warning.length ? " · " + tr("Outside/unsampled", "影像外或未采样") + " " + warning.join(", ").toUpperCase() : "");
    } catch (err) {
      if (request === sliceRequest && current()) status.textContent = err.message;
    }
  }
  let focusNext = null;
  function selectContact(label) {
    pendingContact = label;
    if (!current() || !panel.open || !info?.available) return;
    const contact = contactFor(label);
    if (contact && slice?.contact !== contact) showSlices({contact});
  }
  function sync() {
    const c = context(), next = getKey(c) || "", lang = window.brainlensI18n.language;
    if (next !== key) { key = next; focusNext = null; clear(); }
    else if (language === lang) return;
    language = lang;
    names();
    panel.hidden = !c;
    if (c && panel.open) load();
  }
  panel.addEventListener("toggle", () => { if (panel.open) load(); else { ++infoRequest; clearSlice(); } });
  register.addEventListener("click", () => load(true));
  blend.addEventListener("input", paint);
  contacts.addEventListener("change", () => showSlices({contact: contacts.value}));
  open.addEventListener("click", () => {
    const ch = slice && info?.contacts[slice.contact]?.channel;
    if (current() && ch) openContact(ch);
  });
  names(); updateInfo();
  panel.hidden = true;
  function reset() {
    key = "";
    clear();
    panel.hidden = true;
  }
  return {sync, reset, selectContact};
};
