// AvtoDrom web — light vanilla JS (no external deps, works offline).

function formatBytes(b) {
  return b >= 1e9
    ? (b / 1e9).toFixed(1).replace(".", ",") + " ГБ"
    : Math.max(1, Math.round(b / 1e6)) + " МБ";
}

// ---- Upload tabs (dashboard) ----
(function initTabs() {
  const tabs = document.querySelectorAll(".tab");
  if (!tabs.length) return;
  const modeInput = document.getElementById("mode");
  const panes = document.querySelectorAll(".pane");
  tabs.forEach((t) => {
    t.setAttribute("aria-selected", t.classList.contains("active") ? "true" : "false");
    t.addEventListener("click", () => {
      tabs.forEach((x) => {
        x.classList.remove("active");
        x.setAttribute("aria-selected", "false");
      });
      t.classList.add("active");
      t.setAttribute("aria-selected", "true");
      const mode = t.dataset.mode;
      if (modeInput) modeInput.value = mode;
      panes.forEach((p) =>
        p.classList.toggle("hidden", p.dataset.pane !== mode)
      );
    });
  });
})();

// ---- Dashboard jobs auto-refresh ----
(function initJobsRefresh() {
  const holder = document.getElementById("jobs-table");
  if (!holder) return;
  setInterval(async () => {
    try {
      const r = await fetch("/jobs/partial", { cache: "no-store" });
      if (r.ok) holder.innerHTML = await r.text();
    } catch (e) {}
  }, 4000);
})();

// ---- Drag & drop upload (dashboard) ----
(function initUpload() {
  const dz = document.getElementById("dropzone");
  const input = document.getElementById("file-input");
  const label = document.getElementById("dz-file");
  if (!dz || !input) return;
  const VIDEO_RE = /\.(mp4|avi|mkv|mov|webm|m4v|flv|wmv)$/i;
  // macOS leaves "._name.mp4" companions (4 KB, no video) on flash drives:
  // they look like videos by name, so drop them before anything else sees them.
  const isMacJunk = (f) => f.name.startsWith("._");
  let skippedJunk = 0;
  const dropJunk = (list) => {
    const all = [...list];
    const keep = all.filter((f) => !isMacJunk(f));
    skippedJunk = all.length - keep.length;
    if (!skippedJunk) return list;
    const dt = new DataTransfer();
    keep.forEach((f) => dt.items.add(f));
    return dt.files;
  };
  const show = () => {
    if (!input.files || !input.files.length) return;
    label.classList.remove("dz-err");
    const files = [...input.files];
    const total = files.reduce((s, f) => s + f.size, 0);
    if (files.length === 1) {
      label.textContent = "✓ " + files[0].name + " · " + formatBytes(files[0].size);
    } else {
      const names = files.slice(0, 3).map((f) => f.name).join(", ");
      label.textContent = "✓ Частей: " + files.length + " · " + formatBytes(total) +
        " · " + names + (files.length > 3 ? "…" : "") +
        " — будут склеены по времени";
    }
    if (skippedJunk) {
      label.textContent += " (пропущено служебных файлов Mac «._…»: " + skippedJunk + ")";
    }
  };
  dz.addEventListener("click", () => input.click());
  dz.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); }
  });
  input.addEventListener("change", () => {
    const clean = dropJunk(input.files);
    if (clean !== input.files) input.files = clean;
    show();
  });
  ["dragenter", "dragover"].forEach((ev) =>
    dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("drag"); })
  );
  ["dragleave", "drop"].forEach((ev) =>
    dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("drag"); })
  );
  dz.addEventListener("drop", (e) => {
    if (e.dataTransfer && e.dataTransfer.files.length) {
      const dropped = dropJunk(e.dataTransfer.files);
      const bad = [...dropped].find((f) => !VIDEO_RE.test(f.name));
      if (bad) {
        label.classList.add("dz-err");
        label.textContent = "«" + bad.name + "» не похож на видео. Поддерживаются MP4, AVI, MKV, MOV, WEBM.";
        return;
      }
      if (!dropped.length) return;
      input.files = dropped;
      show();
    }
  });
})();

// ---- Upload submit: validation + real progress for big files ----
(function initUploadSubmit() {
  const form = document.getElementById("upload-form");
  if (!form) return;
  const modeInput = document.getElementById("mode");

  form.addEventListener("submit", function (e) {
    const btn = form.querySelector("button[type=submit]");
    const mode = modeInput ? modeInput.value : "file";

    // Client-side checks: an empty URL / path would round-trip to a server error.
    if (mode === "url") {
      const inp = form.querySelector('input[name="url"]');
      const err = document.getElementById("url-err");
      if (!inp || !/^https?:\/\//i.test(inp.value.trim())) {
        e.preventDefault();
        if (err) err.hidden = false;
        return;
      }
      if (err) err.hidden = true;
    }
    if (mode === "server_path") {
      const inp = form.querySelector('input[name="server_path"]');
      const err = document.getElementById("server-path-err");
      // Absolute path: /unix, ~/home, C:\ or C:/ (Windows), \\server\share (network).
      const pathVal = inp ? inp.value.trim().replace(/^["']+|["']+$/g, "") : "";
      if (!inp || !/^(\/|~|[A-Za-z]:[\\/]|\\\\)/.test(pathVal)) {
        e.preventDefault();
        if (err) err.hidden = false;
        return;
      }
      if (err) err.hidden = true;
    }

    if (mode !== "file") {
      // setTimeout so disabling the button doesn't cancel the native submit.
      if (btn) { btn.textContent = "Отправляем…"; setTimeout(function () { btn.disabled = true; }, 0); }
      return;
    }

    const fi = document.getElementById("file-input");
    const dzFile = document.getElementById("dz-file");
    if (!fi || !fi.files || !fi.files.length) {
      e.preventDefault();
      if (dzFile) {
        dzFile.classList.add("dz-err");
        dzFile.textContent = "Сначала выберите видеофайл.";
      }
      return;
    }

    // XHR upload with a real progress bar (a multi-GB CCTV file takes minutes).
    const bar = document.getElementById("upload-progress");
    const fill = bar ? bar.querySelector(".bar-fill") : null;
    const txt = document.getElementById("upload-progress-text");
    if (!(window.FormData && window.XMLHttpRequest && fill && txt)) {
      if (btn) { btn.textContent = "Загрузка…"; setTimeout(function () { btn.disabled = true; }, 0); }
      return; // native submit fallback
    }
    e.preventDefault();
    const origLabel = btn ? btn.textContent : "";
    const fail = (message) => {
      bar.hidden = true;
      txt.hidden = false;
      txt.textContent = message || "Не удалось загрузить файл. Проверьте соединение и попробуйте ещё раз.";
      if (btn) { btn.disabled = false; btn.textContent = origLabel; }
    };
    try {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", form.action);
      bar.hidden = false;
      txt.hidden = false;
      txt.textContent = "Загрузка начинается…";
      if (btn) { btn.disabled = true; btn.textContent = "Загрузка…"; }
      xhr.upload.onprogress = (ev) => {
        if (!ev.lengthComputable) return;
        const pct = Math.round((ev.loaded / ev.total) * 100);
        fill.style.width = pct + "%";
        txt.textContent = "Загружено " + pct + "% · " + formatBytes(ev.loaded) +
          " из " + formatBytes(ev.total) + " · не закрывайте вкладку";
      };
      xhr.onerror = () => fail();
      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 400) {
          window.location = xhr.responseURL || "/";
        } else {
          let detail = "";
          try { detail = JSON.parse(xhr.responseText || "{}").detail || ""; } catch (e) {}
          fail(detail ? "Ошибка загрузки: " + detail : "Сервер не смог принять видео (код " + xhr.status + "). Попробуйте ещё раз.");
        }
      };
      xhr.send(new FormData(form));
    } catch (err) {
      form.submit();
    }
  });
})();

// ---- Two-line editor (configure page): green START + red FINISH ----
window.initLineEditor = function () {
  const img = document.getElementById("frame");
  const canvas = document.getElementById("overlay");
  if (!img || !canvas) return;
  const ctx = canvas.getContext("2d");
  const readout = document.getElementById("line-readout");
  const startBtn = document.getElementById("start-btn");
  const startHint = document.getElementById("start-hint");
  const frameHint = document.getElementById("frame-hint");
  const COLORS = { start: "#2ecc71", finish: "#ff5252" };
  const pts = { start: [], finish: [] };
  const field = (id) => document.getElementById(id);
  const coarse = window.matchMedia && matchMedia("(pointer: coarse)").matches;
  const DOT_R = coarse ? 8 : 6;
  let autoAdvanced = false; // one-shot: switch to finish after start completes
  // Re-run of a processed job: the lines of the previous run are prefilled, so
  // the operator can just press "Запустить обработку" (or redraw).
  let prefilled = false;
  try {
    const src = document.getElementById("line-form");
    const raw = src && src.dataset.prevLines;
    if (raw) {
      const prev = JSON.parse(raw);
      const pair = (arr) => Array.isArray(arr) && arr.length === 2
        ? arr.map((p) => [Number(p[0]), Number(p[1])]) : [];
      pts.start = pair(prev.start);
      pts.finish = pair(prev.finish);
      prefilled = pts.start.length === 2 && pts.finish.length === 2;
    }
  } catch (e) { prefilled = false; }

  function active() {
    const r = document.querySelector('input[name="which"]:checked');
    return r ? r.value : "start";
  }
  function sizeCanvas() {
    canvas.width = img.clientWidth;
    canvas.height = img.clientHeight;
    draw();
    if (prefilled) {
      commit();
      autoAdvanced = true;
      if (frameHint) frameHint.style.opacity = 0;
    }
  }
  function toNatural(px, py) {
    return [Math.round(px * img.naturalWidth / img.clientWidth),
            Math.round(py * img.naturalHeight / img.clientHeight)];
  }
  function toDisplay(nx, ny) {
    return [nx * img.clientWidth / img.naturalWidth,
            ny * img.clientHeight / img.naturalHeight];
  }
  function drawLine(arr, color) {
    arr.forEach((p) => {
      const [dx, dy] = toDisplay(p[0], p[1]);
      ctx.fillStyle = color;
      ctx.beginPath(); ctx.arc(dx, dy, DOT_R, 0, 7); ctx.fill();
      // white halo so points stay visible on any frame
      ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.stroke();
    });
    if (arr.length === 2) {
      ctx.strokeStyle = color; ctx.lineWidth = 3;
      const [a, b] = arr.map((p) => toDisplay(p[0], p[1]));
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    }
  }
  function draw() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    drawLine(pts.start, COLORS.start);
    drawLine(pts.finish, COLORS.finish);
  }
  function commit() {
    if (pts.start.length === 2) {
      field("sx1").value = pts.start[0][0]; field("sy1").value = pts.start[0][1];
      field("sx2").value = pts.start[1][0]; field("sy2").value = pts.start[1][1];
    }
    if (pts.finish.length === 2) {
      field("fx1").value = pts.finish[0][0]; field("fy1").value = pts.finish[0][1];
      field("fx2").value = pts.finish[1][0]; field("fy2").value = pts.finish[1][1];
    }
    const ready = pts.start.length === 2 && pts.finish.length === 2;
    if (startBtn) startBtn.disabled = !ready;
    if (startHint) startHint.hidden = ready;
    if (readout) {
      let text;
      if (ready) text = prefilled
        ? "✓ Линии прошлого запуска подставлены — можно запускать или перерисовать"
        : "✓ Обе линии заданы — можно запускать";
      else if (pts.start.length < 2) text = "Шаг 1 из 2: линия старта — точек " + pts.start.length + " из 2";
      else text = "Шаг 2 из 2: линия финиша — точек " + pts.finish.length + " из 2";
      readout.textContent = text; // text only: polling-safe, no nested HTML
      readout.classList.toggle("chip-ok", ready);
    }
  }
  canvas.addEventListener("click", (e) => {
    const rect = canvas.getBoundingClientRect();
    const p = toNatural(e.clientX - rect.left, e.clientY - rect.top);
    const a = active();
    if (pts[a].length >= 2) pts[a] = [];
    pts[a].push(p);
    prefilled = false; // the operator is redrawing
    if (frameHint) frameHint.style.opacity = 0;
    if (!autoAdvanced && pts.start.length === 2 && pts.finish.length === 0) {
      const fr = document.querySelector('input[name="which"][value="finish"]');
      if (fr) { fr.checked = true; autoAdvanced = true; }
    }
    draw(); commit();
  });
  // Rubber-band preview: after the first click, a dashed segment follows the cursor.
  canvas.addEventListener("mousemove", (e) => {
    const a = pts[active()];
    if (a.length !== 1) return;
    const rect = canvas.getBoundingClientRect();
    draw();
    const [dx, dy] = toDisplay(a[0][0], a[0][1]);
    ctx.save();
    ctx.setLineDash([6, 6]); ctx.lineWidth = 2; ctx.globalAlpha = 0.7;
    ctx.strokeStyle = COLORS[active()];
    ctx.beginPath(); ctx.moveTo(dx, dy);
    ctx.lineTo(e.clientX - rect.left, e.clientY - rect.top); ctx.stroke();
    ctx.restore();
  });
  canvas.addEventListener("mouseleave", draw);

  const resetBtn = document.getElementById("reset-line");
  if (resetBtn) resetBtn.addEventListener("click", () => {
    prefilled = false;
    pts[active()] = []; draw(); commit();
  });

  // Double-submit guard (setTimeout so the native submit still fires).
  const lineForm = document.getElementById("line-form");
  if (lineForm) lineForm.addEventListener("submit", () => {
    if (startBtn) {
      startBtn.textContent = "Запускаем…";
      setTimeout(() => { startBtn.disabled = true; }, 0);
    }
  });

  if (img.complete) sizeCanvas(); else img.addEventListener("load", sizeCanvas);
  window.addEventListener("resize", sizeCanvas);
};

// ---- Video player: jump to a lap's timecode ----
window.seekVideo = function (sec) {
  const v = document.getElementById("player");
  if (!v) return;
  const reduced = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;
  const go = function () {
    try {
      v.currentTime = Math.max(0, sec);
      if (v.play) v.play().catch(function () {});
      v.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "center" });
    } catch (e) {}
  };
  // Metadata must be loaded before currentTime can be set reliably.
  if (v.readyState >= 1) go();
  else v.addEventListener("loadedmetadata", go, { once: true });
};

// ---- Assembly editor (multi-part recordings): stable IDs, persisted order,
// drag/drop, preview, stale-revision protection and an explicit
// acknowledgement for missing video.
window.initAssembleEditor = function () {
  const block = document.getElementById("assemble-block");
  if (!block) return;
  const jobId = block.dataset.job;
  let dirty = false;
  let saving = false;

  // Part times are naive camera-local datetimes serialized as "UTC" epochs,
  // so formatting back through toISOString restores the camera clock as-is.
  const fmtClock = (epoch) => {
    const iso = new Date(epoch * 1000).toISOString();
    return iso.slice(8, 10) + "." + iso.slice(5, 7) + "." + iso.slice(0, 4) + " " + iso.slice(11, 19);
  };
  const fmtHM = (epoch, withDate) => {
    const iso = new Date(epoch * 1000).toISOString();
    return (withDate ? iso.slice(8, 10) + "." + iso.slice(5, 7) + " " : "") + iso.slice(11, 16);
  };
  const fmtDur = (value) => {
    let sec = Math.round(Math.abs(value));
    const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
    if (h) return h + " ч " + String(m).padStart(2, "0") + " мин";
    if (m) return m + " мин " + String(s).padStart(2, "0") + " с";
    return s + " с";
  };
  const esc = (str) => String(str).replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));

  function wire() {
    const state = block.querySelector(".assemble-state");
    const list = block.querySelector("#parts-list");
    if (!state || !list) return;
    const analyzing = state.dataset.analyzing === "yes";
    const gapTol = parseFloat(state.dataset.tol) || 10;
    const overlapTol = parseFloat(state.dataset.overlapTol) || 2;
    const orderInput = block.querySelector("#order");
    const summary = block.querySelector("#chain-summary");
    const form = block.querySelector("#assemble-form");
    const submit = block.querySelector("#assemble-submit");
    const ackRow = block.querySelector("#ack-row");
    const ack = block.querySelector("#acknowledge-issues");
    const saveState = block.querySelector("#order-save-state");
    const gapValue = block.querySelector("#gap-summary-value");
    const firstValue = block.querySelector("#first-summary-value");
    const lastValue = block.querySelector("#last-summary-value");
    const timeline = block.querySelector("#timeline");
    const missingReport = block.querySelector("#missing-report");
    const expectedStartInput = block.querySelector('input[name="expected_start"]');
    const expectedEndInput = block.querySelector('input[name="expected_end"]');
    const cameraConflict = form && form.dataset.cameraConflict === "yes";
    const clearNotes = () => list.querySelectorAll("[data-note]").forEach((n) => n.remove());
    const rows = () => [...list.querySelectorAll(".part-row")];

    function setRevision(rev) {
      if (!rev) return;
      state.dataset.rev = rev;
      block.querySelectorAll("[data-rev-field]").forEach((input) => { input.value = rev; });
    }

    function setSubmitState(blocking, needsAck) {
      if (!form || !submit) return;
      form.dataset.blocking = blocking ? "yes" : "no";
      form.dataset.needsAck = needsAck ? "yes" : "no";
      if (ackRow) ackRow.classList.toggle("hidden", blocking || !needsAck);
      submit.disabled = analyzing || blocking || (needsAck && !(ack && ack.checked)) || dirty || saving;
    }

    const expectedEpoch = (input) => {
      if (!input || !input.value) return NaN;
      return new Date(input.value + (input.value.endsWith("Z") ? "" : "Z")).getTime() / 1000;
    };

    // Items in LIST order (the concat order), with numbers = list position.
    function items(currentRows) {
      return currentRows.map((row, i) => ({
        i, row, id: row.dataset.id, name: row.dataset.name || "",
        start: parseFloat(row.dataset.start), dur: parseFloat(row.dataset.dur),
      }));
    }

    // ---- Timeline: parts by TIME (not list order), gaps hatched red ----
    function renderTimeline(currentRows) {
      if (!timeline) return;
      const all = items(currentRows);
      const timed = all.filter((x) => !Number.isNaN(x.start) && !Number.isNaN(x.dur));
      const untimed = all.filter((x) => Number.isNaN(x.start) || Number.isNaN(x.dur));
      const expS = expectedEpoch(expectedStartInput), expE = expectedEpoch(expectedEndInput);
      if (!timed.length) {
        timeline.innerHTML = '<p class="hint">Время частей не распознано — шкала недоступна. Исправьте время в строках ниже.</p>';
        return;
      }
      let lo = Math.min(...timed.map((x) => x.start));
      let hi = Math.max(...timed.map((x) => x.start + x.dur));
      if (!Number.isNaN(expS)) lo = Math.min(lo, expS);
      if (!Number.isNaN(expE)) hi = Math.max(hi, expE);
      if (hi - lo < 600) hi = lo + 600;
      const span = hi - lo;
      const pct = (t) => ((t - lo) / span) * 100;
      const steps = [300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200, 86400];
      const step = steps.find((v) => span / v <= 12) || 86400;
      const multiDay = span > 86400 || fmtHM(lo, true).slice(0, 5) !== fmtHM(hi, true).slice(0, 5);

      let html = '<div class="timeline-inner"><div class="tl-axis">';
      for (let t = Math.ceil(lo / step) * step; t <= hi; t += step) {
        html += '<span class="tl-tick" style="left:' + pct(t).toFixed(3) + '%"><i></i>' + fmtHM(t, multiDay) + "</span>";
      }
      html += '</div><div class="tl-track">';
      if (!Number.isNaN(expS) && !Number.isNaN(expE) && expE > expS) {
        html += '<div class="tl-expected" style="left:' + pct(expS).toFixed(3) + '%;width:' +
          (pct(expE) - pct(expS)).toFixed(3) + '%" title="Ожидаемый период ' + fmtClock(expS) + " – " + fmtClock(expE) + '"></div>';
      }
      const sorted = [...timed].sort((a, b) => a.start - b.start);
      const gapDiv = (from, to, label) => '<div class="tl-gap" style="left:' + pct(from).toFixed(3) + '%;width:' +
        Math.max(0.3, pct(to) - pct(from)).toFixed(3) + '%" title="' + esc(label) + '"></div>';
      if (!Number.isNaN(expS) && sorted[0].start - expS > gapTol) {
        html += gapDiv(expS, sorted[0].start, "Нет записи до первой части: " + fmtDur(sorted[0].start - expS));
      }
      for (let k = 1; k < sorted.length; k++) {
        const a = sorted[k - 1], b = sorted[k];
        const aEnd = a.start + a.dur, delta = b.start - aEnd;
        if (delta > gapTol) {
          html += gapDiv(aEnd, b.start, "Нет записи " + fmtClock(aEnd) + " – " + fmtClock(b.start) + " (" + fmtDur(delta) + ")");
        } else if (delta < -overlapTol) {
          html += '<div class="tl-overlap" style="left:' + pct(b.start).toFixed(3) + '%;width:' +
            Math.max(0.3, pct(Math.min(aEnd, b.start + b.dur)) - pct(b.start)).toFixed(3) +
            '%" title="Перекрытие ' + fmtDur(delta) + '"></div>';
        }
      }
      const lastItem = sorted[sorted.length - 1];
      if (!Number.isNaN(expE) && expE - (lastItem.start + lastItem.dur) > gapTol) {
        html += gapDiv(lastItem.start + lastItem.dur, expE, "Нет записи после последней части: " + fmtDur(expE - lastItem.start - lastItem.dur));
      }
      timed.forEach((x) => {
        const w = Math.max(0.6, pct(x.start + x.dur) - pct(x.start));
        html += '<button type="button" class="tl-block" data-tl-id="' + esc(x.id) + '" style="left:' + pct(x.start).toFixed(3) +
          '%;width:' + w.toFixed(3) + '%" title="' + (x.i + 1) + ". " + esc(x.name) + " · " + fmtClock(x.start) + " – " +
          fmtClock(x.start + x.dur) + " · " + fmtDur(x.dur) + '"><span>' + (x.i + 1) + "</span></button>";
      });
      html += "</div></div>";
      if (untimed.length) {
        html += '<p class="tl-untimed">Не на шкале (время не распознано): ' +
          untimed.map((x) => (x.i + 1) + ". " + esc(x.name)).join(", ") + "</p>";
      }
      timeline.innerHTML = html;
    }

    // ---- Missing report: every hole with exact range, in time order ----
    function renderMissing(currentRows) {
      if (!missingReport) return;
      const all = items(currentRows);
      const timed = all.filter((x) => !Number.isNaN(x.start) && !Number.isNaN(x.dur)).sort((a, b) => a.start - b.start);
      const untimed = all.filter((x) => Number.isNaN(x.start) || Number.isNaN(x.dur));
      const expS = expectedEpoch(expectedStartInput), expE = expectedEpoch(expectedEndInput);
      const holes = [];
      if (timed.length && !Number.isNaN(expS) && timed[0].start - expS > gapTol) {
        holes.push({ from: expS, to: timed[0].start, label: "до первой части" });
      }
      for (let k = 1; k < timed.length; k++) {
        const a = timed[k - 1], b = timed[k], aEnd = a.start + a.dur;
        if (b.start - aEnd > gapTol) {
          holes.push({ from: aEnd, to: b.start, label: "между частями " + (a.i + 1) + " и " + (b.i + 1) });
        }
      }
      if (timed.length) {
        const last = timed[timed.length - 1], lastEnd = last.start + last.dur;
        if (!Number.isNaN(expE) && expE - lastEnd > gapTol) {
          holes.push({ from: lastEnd, to: expE, label: "после последней части" });
        }
      }
      let html;
      if (holes.length || untimed.length) {
        html = "<b>Чего не хватает</b><ul>";
        holes.forEach((h) => {
          html += "<li><b>" + fmtClock(h.from) + " – " + fmtClock(h.to) + "</b> · " + fmtDur(h.to - h.from) + " · " + h.label + "</li>";
        });
        untimed.forEach((x) => { html += "<li>время не распознано: " + esc(x.name) + " — исправьте вручную в строке части</li>"; });
        html += "</ul>";
        missingReport.classList.remove("ok");
      } else if (timed.length) {
        html = "<b>Пропусков нет</b> — цепочка непрерывна от первого до последнего кадра.";
        missingReport.classList.add("ok");
      } else {
        html = "<b>Время частей не определено.</b> Укажите его вручную в строках ниже.";
        missingReport.classList.remove("ok");
      }
      missingReport.innerHTML = html;
    }

    function refresh() {
      clearNotes();
      const currentRows = rows();
      currentRows.forEach((row, i) => {
        const num = row.querySelector(".part-num");
        if (num) num.textContent = i + 1;
        const up = row.querySelector("[data-dir=up]");
        const down = row.querySelector("[data-dir=down]");
        if (up) up.disabled = analyzing || i === 0;
        if (down) down.disabled = analyzing || i === currentRows.length - 1;
      });
      if (orderInput) orderInput.value = currentRows.map((row) => row.dataset.id).join(",");

      let blocking = cameraConflict;
      let needsAck = false;
      let gapSeconds = 0;
      let problems = 0;
      for (let i = 1; i < currentRows.length; i++) {
        const previous = currentRows[i - 1], current = currentRows[i];
        const note = document.createElement("li");
        note.className = "chain-note";
        note.setAttribute("data-note", "");
        const as = parseFloat(previous.dataset.start);
        const ad = parseFloat(previous.dataset.dur);
        const bs = parseFloat(current.dataset.start);
        if (Number.isNaN(as) || Number.isNaN(bs) || Number.isNaN(ad)) {
          note.classList.add("unknown");
          note.textContent = "Время не распознано — проверьте порядок вручную";
          needsAck = true; problems++;
        } else {
          const delta = bs - (as + ad);
          if (bs < as) {
            note.classList.add("order-err");
            note.textContent = "Нарушен порядок времени — эта часть начинается раньше предыдущей. Нажмите «Сортировать по времени».";
            blocking = true; problems++;
          } else if (delta > gapTol) {
            note.classList.add("gap");
            note.textContent = "Не хватает записи: разрыв " + fmtDur(delta) +
              " (" + fmtClock(as + ad) + " – " + fmtClock(bs) + ")";
            gapSeconds += delta; needsAck = true; problems++;
          } else if (delta < -overlapTol) {
            note.classList.add("overlap");
            note.textContent = "Части перекрываются на " + fmtDur(delta) +
              " — повторный участок нельзя безопасно считать дважды";
            blocking = true; problems++;
          } else {
            note.classList.add("ok");
            note.textContent = "Стык ровный";
          }
        }
        previous.after(note);
      }

      const firstStart = currentRows.length ? parseFloat(currentRows[0].dataset.start) : NaN;
      const lastStart = currentRows.length ? parseFloat(currentRows[currentRows.length - 1].dataset.start) : NaN;
      const lastDuration = currentRows.length ? parseFloat(currentRows[currentRows.length - 1].dataset.dur) : NaN;
      const expectedStart = expectedEpoch(expectedStartInput);
      const expectedEnd = expectedEpoch(expectedEndInput);
      if (firstValue) firstValue.textContent = Number.isNaN(firstStart) ? "—" : fmtClock(firstStart);
      if (lastValue) lastValue.textContent = (Number.isNaN(lastStart) || Number.isNaN(lastDuration)) ? "—" : fmtClock(lastStart + lastDuration);
      if (!Number.isNaN(expectedStart)) {
        if (Number.isNaN(firstStart)) needsAck = true;
        else if (firstStart - expectedStart > gapTol) {
          gapSeconds += firstStart - expectedStart; needsAck = true;
        }
      }
      if (!Number.isNaN(expectedEnd)) {
        if (Number.isNaN(lastStart) || Number.isNaN(lastDuration)) needsAck = true;
        else if (expectedEnd - (lastStart + lastDuration) > gapTol) {
          gapSeconds += expectedEnd - (lastStart + lastDuration); needsAck = true;
        }
      }

      if (gapValue) gapValue.textContent = gapSeconds ? fmtDur(gapSeconds) : "0 с";
      if (summary) {
        summary.hidden = problems === 0 && !needsAck && !cameraConflict;
        summary.classList.toggle("notice-danger", blocking);
        summary.classList.toggle("notice-warn", !blocking);
        if (blocking) {
          summary.innerHTML = "<b>Сборка заблокирована.</b> Исправьте порядок, перекрытие или смешение камер.";
        } else if (problems || needsAck) {
          summary.innerHTML = "<b>В цепочке есть пропуски или неизвестные таймкоды.</b> Добавьте файл либо явно подтвердите продолжение.";
        }
      }
      renderTimeline(currentRows);
      renderMissing(currentRows);
      setSubmitState(blocking, needsAck);
    }

    async function saveOrder() {
      if (analyzing || !orderInput) return;
      dirty = true; saving = true;
      if (saveState) { saveState.textContent = "Сохраняю порядок…"; saveState.classList.remove("err"); }
      refresh();
      const body = new FormData();
      body.set("order", orderInput.value);
      body.set("rev", state.dataset.rev || "");
      try {
        const response = await fetch(`/jobs/${jobId}/parts/order`, { method: "POST", body });
        const payload = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(payload.detail || "Не удалось сохранить порядок");
        setRevision(payload.rev);
        if (saveState) saveState.textContent = "✓ Порядок сохранён";
        dirty = false; saving = false;
        refresh();
      } catch (error) {
        saving = false;
        if (saveState) {
          saveState.textContent = error.message + ". Обновите страницу.";
          saveState.classList.add("err");
        }
        // Keep dirty=true so polling and assembly cannot replace/submit a
        // timeline that the backend did not accept.
        refresh();
      }
    }

    // Timeline block <-> row interaction.
    const rowById = (id) => list.querySelector('.part-row[data-id="' + CSS.escape(id) + '"]');
    if (timeline) {
      timeline.addEventListener("mouseover", (event) => {
        const b = event.target.closest(".tl-block");
        if (!b) return;
        const row = rowById(b.dataset.tlId);
        if (row) row.classList.add("highlight");
      });
      timeline.addEventListener("mouseout", (event) => {
        const b = event.target.closest(".tl-block");
        if (!b) return;
        const row = rowById(b.dataset.tlId);
        if (row) row.classList.remove("highlight");
      });
      timeline.addEventListener("click", (event) => {
        const b = event.target.closest(".tl-block");
        if (!b) return;
        const row = rowById(b.dataset.tlId);
        if (!row) return;
        row.scrollIntoView({ behavior: "smooth", block: "center" });
        row.classList.add("highlight");
        setTimeout(() => row.classList.remove("highlight"), 1600);
      });
    }
    list.addEventListener("mouseover", (event) => {
      const row = event.target.closest(".part-row");
      if (!row || !timeline) return;
      timeline.querySelectorAll(".tl-block.active").forEach((b) => b.classList.remove("active"));
      const b = timeline.querySelector('.tl-block[data-tl-id="' + CSS.escape(row.dataset.id) + '"]');
      if (b) b.classList.add("active");
    });
    list.addEventListener("mouseleave", () => {
      if (timeline) timeline.querySelectorAll(".tl-block.active").forEach((b) => b.classList.remove("active"));
    });

    list.addEventListener("click", (event) => {
      const preview = event.target.closest("[data-preview-id]");
      if (preview) {
        const dialog = block.querySelector("#part-preview-dialog");
        const video = block.querySelector("#part-preview-video");
        const title = block.querySelector("#part-preview-title");
        if (dialog && video) {
          video.src = `/jobs/${jobId}/parts/${encodeURIComponent(preview.dataset.previewId)}/video`;
          if (title) title.textContent = preview.dataset.previewName || "Просмотр части";
          if (dialog.showModal) dialog.showModal(); else dialog.setAttribute("open", "");
        }
        return;
      }
      const button = event.target.closest(".order-btn");
      if (!button || analyzing) return;
      const row = button.closest(".part-row");
      clearNotes();
      const currentRows = rows();
      const index = currentRows.indexOf(row);
      if (button.dataset.dir === "up" && index > 0) {
        list.insertBefore(row, currentRows[index - 1]);
      } else if (button.dataset.dir === "down" && index < currentRows.length - 1) {
        list.insertBefore(currentRows[index + 1], row);
      }
      dirty = true; refresh(); saveOrder();
    });

    list.addEventListener("dragstart", (event) => {
      const row = event.target.closest(".part-row");
      if (!row || analyzing) { event.preventDefault(); return; }
      clearNotes();
      row.classList.add("dragging");
      if (event.dataTransfer) event.dataTransfer.effectAllowed = "move";
    });
    list.addEventListener("dragover", (event) => {
      const target = event.target.closest(".part-row");
      const dragged = list.querySelector(".dragging");
      if (!target || !dragged || target === dragged) return;
      event.preventDefault();
      list.querySelectorAll(".drag-over").forEach((row) => row.classList.remove("drag-over"));
      target.classList.add("drag-over");
      const rect = target.getBoundingClientRect();
      list.insertBefore(dragged, event.clientY < rect.top + rect.height / 2 ? target : target.nextSibling);
    });
    list.addEventListener("dragend", () => {
      list.querySelectorAll(".dragging,.drag-over").forEach((row) => row.classList.remove("dragging", "drag-over"));
      if (!analyzing) { dirty = true; refresh(); saveOrder(); }
    });

    const autoSort = block.querySelector("#auto-sort");
    if (autoSort) autoSort.addEventListener("click", () => {
      clearNotes();
      const sorted = rows().map((row, index) => ({ row, index, time: parseFloat(row.dataset.start) }))
        .sort((a, b) => {
          if (Number.isNaN(a.time) && Number.isNaN(b.time)) return a.index - b.index;
          if (Number.isNaN(a.time)) return 1;
          if (Number.isNaN(b.time)) return -1;
          return a.time - b.time;
        });
      sorted.forEach(({ row }) => list.appendChild(row));
      dirty = true; refresh(); saveOrder();
    });

    // Expected-window inputs: re-render the timeline / report live while typing.
    [expectedStartInput, expectedEndInput].forEach((input) => {
      if (input) input.addEventListener("input", refresh);
    });

    if (ack) ack.addEventListener("change", refresh);
    if (form) form.addEventListener("submit", (event) => {
      refresh();
      if (submit && submit.disabled) { event.preventDefault(); return; }
      if (submit) { submit.textContent = "Запускаю проверку…"; setTimeout(() => { submit.disabled = true; }, 0); }
    });

    block.querySelectorAll(".remove-part-form").forEach((removeForm) => {
      removeForm.addEventListener("submit", (event) => {
        if (!window.confirm("Исключить эту часть из цепочки? Исходный файл удалён не будет.")) event.preventDefault();
      });
    });

    const dialog = block.querySelector("#part-preview-dialog");
    const closePreview = () => {
      const video = block.querySelector("#part-preview-video");
      if (video) { video.pause(); video.removeAttribute("src"); video.load(); }
      if (dialog && dialog.close) dialog.close(); else if (dialog) dialog.removeAttribute("open");
    };
    const closeButton = block.querySelector("[data-preview-close]");
    if (closeButton) closeButton.addEventListener("click", closePreview);
    if (dialog) dialog.addEventListener("click", (event) => {
      if (event.target === dialog) closePreview();
    });

    refresh();
  }

  wire();
  setInterval(async () => {
    try {
      const response = await fetch(`/jobs/${jobId}/assemble/partial`, { cache: "no-store" });
      if (!response.ok) return;
      const html = await response.text();
      const temp = document.createElement("div");
      temp.innerHTML = html;
      const incoming = temp.querySelector(".assemble-state");
      const current = block.querySelector(".assemble-state");
      if (incoming && incoming.dataset.next) { window.location = incoming.dataset.next; return; }
      if (!incoming || !current) return;
      const stateChanged = incoming.dataset.state !== current.dataset.state;
      const assembling = incoming.dataset.state === "assembling";
      // While ffmpeg runs (or on any status flip) the editor is server-locked,
      // so swap unconditionally - that's what animates the progress bar. In
      // the editable state keep the rev check so reordering isn't clobbered.
      if (stateChanged || assembling) {
        block.innerHTML = html;
        wire();
      } else if (incoming.dataset.rev !== current.dataset.rev && !dirty && !saving) {
        block.innerHTML = html;
        wire();
      }
    } catch (error) {}
  }, 3000);
};

// ---- Job page polling ----
window.initJobPolling = function () {
  const block = document.getElementById("status-block");
  if (!block) return;
  if (block.dataset.done === "yes") return;
  const jobId = block.dataset.job;
  // Mirror progress into the tab title so a backgrounded tab stays informative.
  const updateTitle = () => {
    if (block.querySelector("#job-final")) {
      document.title = (block.querySelector(".s-failed") ? "Ошибка" : "Готово") + " · Avtodrom Smart";
      return true; // completed or failed
    }
    const el = block.querySelector("[data-pct]");
    if (el) document.title = el.dataset.pct + "% · Обработка · Avtodrom Smart";
    return false;
  };
  updateTitle();
  const timer = setInterval(async () => {
    try {
      const r = await fetch(`/jobs/${jobId}/status`, { cache: "no-store" });
      if (!r.ok) return;
      block.innerHTML = await r.text();
      if (updateTitle()) clearInterval(timer);
    } catch (e) {}
  }, 3000);
};
