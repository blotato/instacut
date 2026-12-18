// instacut editor.
//
// How editing works (same idea as Descript): nothing is ever deleted. We keep a
// list of time ranges to play ("keep"). It is rebuilt from three layers, in order:
//   1. speech (VAD ranges + transcript words), padded by the pace -> silences are cut
//   2. retakes found by the analyser                       -> cut
//   3. the user's own edits: {start, end, keep: true|false}, applied last
// Cut words stay visible with a strikethrough, so any cut can be undone.
// The player plays the original file and jumps over everything not kept.

const $ = (s) => document.querySelector(s);
const GRID = 100;               // keep-mask resolution: 10 ms
const MIN_PIECE = 0.12;         // drop kept slivers shorter than this (s)
const MIN_GAP = 0.10;           // fill cut slivers shorter than this: they sound like glitches
const PAUSE_MIN = 0.35;         // show a pause marker for gaps at least this long (s)

// In the app window, Python is reached through pywebview. In dev mode
// (`instacut --dev`, page opened with ?dev) the same calls go over HTTP.
const params = new URLSearchParams(location.search);
const DEV = params.has("dev");
const httpApi = new Proxy({}, {
  get: (_, name) => async (...args) => {
    const r = await fetch("/api/" + name, { method: "POST", body: JSON.stringify(args) });
    const j = await r.json();
    if (j.error) throw new Error(j.error);
    return j.result;
  },
});
const ready = new Promise((res) => {
  if (DEV || window.pywebview?.api) res();
  else window.addEventListener("pywebviewready", res, { once: true });
});
const api = () => (DEV ? httpApi : window.pywebview.api);

const app = {
  data: null,           // analysis from Python
  words: [],            // transcript words {text, start, end}
  opts: { pace: "fast", silences: true, retakes: true, normalize: true },
  edits: [],            // user edits {start, end, keep}
  undoStack: [],
  redoStack: [],
  mask: null,           // Uint8Array, 1 = kept, per 10 ms
  keep: [],             // [[start, end], ...] derived from mask
  mode: "edited",       // or "original"
  selection: null,      // {start, end}
  exportPath: null,

  // ------------------------------------------------------------ open & analyse
  async open(path) {
    await ready;
    show("start");
    $("#dropzone").hidden = true;
    $("#working").hidden = false;
    $("#start-error").hidden = true;
    $("#working-title").textContent = "Cutting…";
    $("#working-sub").textContent = "Listening for silences and retakes";
    const slow = setTimeout(() => {
      $("#working-sub").textContent = "First run: getting the speech model ready. This only happens once.";
    }, 2500);
    try {
      const data = await api().analyze(path);
      clearTimeout(slow);
      this.load(data);
    } catch (e) {
      clearTimeout(slow);
      $("#working").hidden = true;
      $("#dropzone").hidden = false;
      $("#start-error").textContent = String(e?.message || e);
      $("#start-error").hidden = false;
    }
  },

  load(data) {
    this.data = data;
    this.opts = { pace: data.default_pace, silences: true, retakes: true, normalize: true };
    this.syncControls();
    this.words = [];
    this.edits = [];
    this.undoStack = [];
    this.redoStack = [];
    this.selection = null;
    $("#filename").textContent = data.name;
    const v = $("#video");
    v.src = data.url;
    v.load();
    show("editor");
    this.recompute();
    v.addEventListener("loadedmetadata", () => { if (this.keep.length) v.currentTime = this.keep[0][0]; }, { once: true });
    $("#transcript").innerHTML = '<div class="skeleton">' + "<div></div>".repeat(9) + "</div>";
    requestAnimationFrame(() => timeline.resize());
    api().transcribe().then((words) => {
      this.words = words;
      transcript.render();
      this.recompute();
    }).catch((e) => { $("#transcript").textContent = "Couldn't transcribe: " + (e?.message || e); });
  },

  async choose() {
    await ready;
    const path = await api().choose_file();
    if (path) this.open(path);
  },

  // ------------------------------------------------------------ the edit model
  recompute() {
    const d = this.data, n = Math.ceil(d.duration * GRID) + 1;
    const m = new Uint8Array(n);
    const fill = (s, e, val) => m.fill(val, Math.max(0, Math.round(s * GRID)), Math.min(n, Math.round(e * GRID)));
    if (this.opts.silences) {
      const [before, after] = d.pace_pad[this.opts.pace];
      for (const [s, e] of d.speech) fill(s - before, e + after, 1);
      // The VAD can end a range just before a soft last syllable. Once the
      // transcript is in, also keep the second half of every word, so word
      // endings are never clipped. Starts stay with the VAD, which is tighter.
      for (const w of this.words) fill((w.start + w.end) / 2, w.end + after, 1);
    } else {
      m.fill(1);
    }
    if (this.opts.retakes) for (const r of d.retakes) fill(r.start, r.end, 0);
    for (const ed of this.edits) fill(ed.start, ed.end, ed.keep ? 1 : 0);

    // Fill tiny cut gaps between two kept parts.
    for (let i = 1, gapStart = -1; i < n; i++) {
      if (!m[i] && m[i - 1]) gapStart = i;
      if (m[i] && !m[i - 1] && gapStart > 0 && (i - gapStart) / GRID < MIN_GAP) m.fill(1, gapStart, i);
    }

    const keep = [];
    let start = -1;
    for (let i = 0; i <= n; i++) {
      const on = i < n && m[i];
      if (on && start < 0) start = i;
      if (!on && start >= 0) {
        if ((i - start) / GRID >= MIN_PIECE) keep.push([start / GRID, Math.min(i / GRID, d.duration)]);
        else m.fill(0, start, i);
        start = -1;
      }
    }
    this.mask = m;
    this.keep = keep;
    this.refresh();
  },

  isKept(t) {
    const i = Math.round(t * GRID);
    return !!(this.mask && this.mask[Math.min(Math.max(i, 0), this.mask.length - 1)]);
  },

  inRetake(t) {
    return this.data.retakes.some((r) => t >= r.start && t < r.end);
  },

  // Push a change so it can be undone.
  change(fn) {
    this.undoStack.push(JSON.stringify({ edits: this.edits, opts: this.opts }));
    this.redoStack = [];
    fn();
    this.recompute();
    this.syncControls();
  },
  undo() { this.swap(this.undoStack, this.redoStack); },
  redo() { this.swap(this.redoStack, this.undoStack); },
  swap(from, to) {
    if (!from.length) return;
    to.push(JSON.stringify({ edits: this.edits, opts: this.opts }));
    const s = JSON.parse(from.pop());
    this.edits = s.edits;
    this.opts = s.opts;
    this.recompute();
    this.syncControls();
  },

  cutSelection(keep = false) {
    const sel = this.selection;
    if (!sel) return;
    this.change(() => this.edits.push({ start: sel.start, end: sel.end, keep }));
    clearSelection();
  },

  // ------------------------------------------------------------ time helpers
  keptDuration() { return this.keep.reduce((a, [s, e]) => a + e - s, 0); },

  editedTime(t) {
    let acc = 0;
    for (const [s, e] of this.keep) {
      if (t >= e) acc += e - s;
      else { if (t > s) acc += t - s; break; }
    }
    return acc;
  },

  // Where playback should be at time t: t itself if kept, else the next kept start.
  nextKept(t) {
    for (const [s, e] of this.keep) if (t < e - 0.03) return Math.max(t, s);
    return null;
  },

  // ------------------------------------------------------------ UI refresh
  refresh() {
    if (!this.data) return;
    const d = this.data, kept = this.keptDuration(), removed = d.duration - kept;
    const pauses = this.keep.length ? this.keep.length - 1 : 0;
    $("#stats").innerHTML =
      `<span class="chip"><b>${fmt(d.duration)}</b> → <b>${fmt(kept)}</b></span>` +
      `<span class="chip accent">−${fmt(removed)} cut</span>` +
      `<span class="chip">${pauses} jumps · ${d.retakes.length} retakes · ${d.timings.total.toFixed(2)}s</span>`;
    $("#undo").disabled = !this.undoStack.length;
    $("#redo").disabled = !this.redoStack.length;
    $("#export").disabled = !this.keep.length;
    transcript.update();
    timeline.draw();
    player.updateTime();
  },

  syncControls() {
    for (const b of document.querySelectorAll("#pace button")) b.classList.toggle("on", b.dataset.v === this.opts.pace);
    $("#opt-silences").checked = this.opts.silences;
    $("#opt-retakes").checked = this.opts.retakes;
    $("#opt-normalize").checked = this.opts.normalize;
    player.setGain(this.opts.normalize ? this.data.gain_db : 0);
    $("#pace").style.opacity = this.opts.silences ? 1 : 0.4;
  },

  // ------------------------------------------------------------ export
  async export() {
    player.pause();
    const dst = await api().choose_export_path();
    if (!dst) return;
    this.exportPath = dst;
    $("#m-name").textContent = dst.split("/").pop();
    $("#m-bar").style.width = "0%";
    $("#m-pct").textContent = "0%";
    $("#m-progress").hidden = false;
    $("#m-done").hidden = true;
    $("#m-error").hidden = true;
    $("#modal").hidden = false;
    await api().export(dst, this.keep, this.opts.normalize);
    const poll = setInterval(async () => {
      const st = await api().export_status();
      if (st.error) { clearInterval(poll); this.onExportError(st.error); }
      else if (st.done) { clearInterval(poll); this.onExportDone(st.path); }
      else this.onExportProgress(st.progress);
    }, 150);
  },
  onExportProgress(p) {
    $("#m-bar").style.width = (p * 100).toFixed(1) + "%";
    $("#m-pct").textContent = Math.round(p * 100) + "%";
  },
  onExportDone(path) {
    $("#m-progress").hidden = true;
    $("#m-done").hidden = false;
    $("#m-done-name").textContent = path.split("/").pop();
  },
  onExportError(msg) {
    $("#m-progress").hidden = true;
    $("#m-error").hidden = false;
    $("#m-error-text").textContent = msg;
  },
};
window.app = app;

// ============================================================== player
const player = {
  v: $("#video"),
  lastWord: -1,
  jumpTo: null,         // where our last skip went
  jumpAt: 0,            // and when (ms)

  toggle() { this.v.paused ? this.play() : this.pause(); },

  // Loudness normalisation in preview: Web Audio gain + a limiter, the same
  // gain that export bakes in. Set up on first play (browsers need a click).
  audio: null,
  gainDb: 0,
  setGain(db) {
    this.gainDb = db;
    if (this.audio) this.audio.gain.gain.value = Math.pow(10, db / 20);
  },
  initAudio() {
    if (this.audio) { this.audio.ctx.resume(); return; }
    try {
      const ctx = new AudioContext();
      const src = ctx.createMediaElementSource(this.v);
      const gain = ctx.createGain();
      const limiter = ctx.createDynamicsCompressor();
      limiter.threshold.value = -1; limiter.knee.value = 0; limiter.ratio.value = 20;
      limiter.attack.value = 0.003; limiter.release.value = 0.05;
      src.connect(gain).connect(limiter).connect(ctx.destination);
      this.audio = { ctx, gain };
      this.setGain(this.gainDb);
    } catch (e) { console.warn("normalise preview unavailable", e); }
  },

  play() {
    this.initAudio();
    if (app.mode === "edited") {
      const t = app.nextKept(this.v.currentTime);
      if (t === null && app.keep.length) this.v.currentTime = app.keep[0][0];
    }
    this.v.play();
  },
  pause() { this.v.pause(); },
  seek(t) { this.jumpTo = null; this.v.currentTime = Math.max(0, Math.min(t, app.data.duration)); this.tick(true); },

  // Jump over cut ranges while playing the edit.
  skip() {
    const v = this.v;
    if (app.data && app.mode === "edited" && !v.paused && !v.seeking) {
      const t = v.currentTime;
      // Right after a skip, WebKit can still report the old time for a frame or
      // two. Acting on it would skip again and jump backwards.
      const stale = this.jumpTo !== null && t < this.jumpTo - 0.05 && performance.now() - this.jumpAt < 600;
      if (!stale) {
        const next = app.nextKept(t);
        if (next === null) { v.pause(); }
        else if (next > t + 0.02) { this.jumpTo = next; this.jumpAt = performance.now(); v.currentTime = next; }
      }
    }
  },

  // Runs every frame: skip, move the playhead, highlight the current word.
  tick(force = false) {
    const v = this.v;
    this.skip();
    if (app.data && (force || !v.paused)) {
      timeline.draw();
      this.updateTime();
      transcript.highlight(v.currentTime);
    }
  },

  updateTime() {
    if (!app.data) return;
    const t = this.v.currentTime;
    $("#time").innerHTML = app.mode === "edited"
      ? `<b>${fmt(app.editedTime(t))}</b> / ${fmt(app.keptDuration())}`
      : `<b>${fmt(t)}</b> / ${fmt(app.data.duration)}`;
  },
};

// Skip checks run every frame. Frames stop when the window is hidden, so a
// timer and timeupdate keep cutting even then.
function loop() { player.tick(); requestAnimationFrame(loop); }
requestAnimationFrame(loop);
setInterval(() => player.skip(), 25);
player.v.addEventListener("timeupdate", () => player.skip());

for (const ev of ["play", "pause", "ended"]) {
  player.v.addEventListener(ev, () => $("#editor").classList.toggle("playing", !player.v.paused));
}
player.v.addEventListener("seeked", () => player.tick(true));

// ============================================================== transcript
const transcript = {
  el: $("#transcript"),
  spans: [],       // every .w and .pause element, in time order
  wordEls: [],

  render() {
    const words = app.words, el = this.el;
    el.innerHTML = "";
    this.spans = [];
    this.wordEls = [];
    if (!words.length) { el.innerHTML = '<p class="muted">No speech found.</p>'; return; }

    let p = document.createElement("p");
    el.appendChild(p);
    const addPause = (s, e) => {
      if (e - s < PAUSE_MIN) return;
      const span = document.createElement("span");
      span.className = "pause";
      span.dataset.s = s; span.dataset.e = e;
      span.textContent = (e - s).toFixed(1) + "s";
      span.contentEditable = "false";
      p.appendChild(span);
      p.appendChild(document.createTextNode(" "));
      this.spans.push(span);
    };

    addPause(0, words[0].start);
    words.forEach((w, i) => {
      const mid = (x) => (x.start + x.end) / 2;
      const inR = (x, r) => mid(x) >= r.start && mid(x) < r.end;
      if (app.data.retakes.some((r) => inR(w, r) && !(i > 0 && inR(words[i - 1], r)))) {
        const b = document.createElement("span");
        b.className = "badge"; b.textContent = "Retake";
        p.appendChild(b);
      }
      const span = document.createElement("span");
      span.className = "w" + (app.inRetake((w.start + w.end) / 2) ? " retake" : "");
      span.dataset.s = w.start; span.dataset.e = w.end; span.dataset.i = i;
      span.textContent = w.text;
      p.appendChild(span);
      p.appendChild(document.createTextNode(" "));
      this.spans.push(span);
      this.wordEls.push(span);

      const next = words[i + 1];
      const gap = (next ? next.start : app.data.duration) - w.end;
      if (gap >= PAUSE_MIN) addPause(w.end, next ? next.start : app.data.duration);
      if (next && (gap > 2 || (/[.?!]$/.test(w.text) && gap > 1))) {
        p = document.createElement("p");
        el.appendChild(p);
      }
    });
    this.update();
  },

  // Strike through whatever is not kept.
  update() {
    for (const s of this.spans) {
      const a = +s.dataset.s, b = +s.dataset.e;
      s.classList.toggle("cut", !app.isKept((a + b) / 2));
    }
  },

  highlight(t) {
    const ws = app.words;
    let lo = 0, hi = ws.length - 1, found = -1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (ws[mid].start <= t) { found = mid; lo = mid + 1; } else hi = mid - 1;
    }
    if (found >= 0 && t > ws[found].end + 0.25) found = -1;
    if (found === player.lastWord) return;
    this.wordEls[player.lastWord]?.classList.remove("now");
    player.lastWord = found;
    const el = this.wordEls[found];
    if (el) {
      el.classList.add("now");
      if (!player.v.paused) el.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
  },

  // Turn the browser's text selection into a time range.
  selectionRange() {
    const sel = window.getSelection();
    if (!sel || sel.isCollapsed || !this.el.contains(sel.anchorNode)) return null;
    let s = Infinity, e = -Infinity;
    for (const span of this.spans) {
      if (sel.containsNode(span, true)) { s = Math.min(s, +span.dataset.s); e = Math.max(e, +span.dataset.e); }
    }
    return s < e ? { start: s, end: e } : null;
  },
};

transcript.el.addEventListener("mouseup", (ev) => {
  setTimeout(() => {
    const range = transcript.selectionRange();
    if (range) {
      const r = window.getSelection().getRangeAt(0).getBoundingClientRect();
      setSelection(range, r.left + r.width / 2, r.top);
      return;
    }
    clearSelection();
    const t = ev.target;
    if (t.classList.contains("pause")) {
      const s = +t.dataset.s, e = +t.dataset.e;
      const keep = t.classList.contains("cut");
      app.change(() => app.edits.push({ start: s, end: e, keep }));
    } else if (t.classList.contains("w")) {
      player.seek(+t.dataset.s);
    }
  });
});

// ============================================================== timeline
const timeline = {
  c: $("#timeline"),
  dpr: 1,
  drag: null,

  resize() {
    this.dpr = window.devicePixelRatio || 1;
    const r = this.c.getBoundingClientRect();
    this.c.width = Math.round(r.width * this.dpr);
    this.c.height = Math.round(r.height * this.dpr);
    this.draw();
  },

  x2t(x) {
    const r = this.c.getBoundingClientRect(), pad = 14;
    return Math.max(0, Math.min(1, (x - r.left - pad) / (r.width - 2 * pad))) * app.data.duration;
  },

  draw() {
    const d = app.data;
    if (!d) return;
    const ctx = this.c.getContext("2d"), dpr = this.dpr;
    const W = this.c.width / dpr, H = this.c.height / dpr, pad = 14;
    const top = 26, h = H - top - 10, mid = top + h / 2, w = W - 2 * pad;
    const X = (t) => pad + (t / d.duration) * w;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);

    // ruler
    ctx.fillStyle = "#5a5f6d";
    ctx.font = "10.5px -apple-system, system-ui, sans-serif";
    const step = niceStep(d.duration / (w / 90));
    for (let t = 0; t <= d.duration; t += step) {
      const x = X(t);
      ctx.fillRect(x, 16, 1, 5);
      ctx.fillText(fmt(t), x + 3, 13);
    }

    // cut regions as faint bands
    let start = null;
    const bands = [];
    for (let i = 0; i <= app.mask.length; i++) {
      const cut = i < app.mask.length && !app.mask[i];
      if (cut && start === null) start = i;
      if (!cut && start !== null) { bands.push([start / GRID, i / GRID]); start = null; }
    }
    for (const [s, e] of bands) {
      ctx.fillStyle = app.inRetake((s + e) / 2) ? "rgba(255,107,107,.10)" : "rgba(255,255,255,.025)";
      ctx.fillRect(X(s), top, Math.max(1, X(e) - X(s)), h);
    }

    // waveform
    const peaks = d.peaks, cols = Math.floor(w / 2);
    for (let i = 0; i < cols; i++) {
      const t0 = (i / cols) * d.duration, t1 = ((i + 1) / cols) * d.duration;
      const a = Math.floor((t0 / d.duration) * peaks.length), b = Math.max(a + 1, Math.floor((t1 / d.duration) * peaks.length));
      let p = 0;
      for (let k = a; k < b && k < peaks.length; k++) p = Math.max(p, peaks[k]);
      const tm = (t0 + t1) / 2, bh = Math.max(1.5, p * (h - 6));
      ctx.fillStyle = app.isKept(tm) ? "#a99dff" : app.inRetake(tm) ? "rgba(255,107,107,.55)" : "#343842";
      ctx.fillRect(pad + i * 2, mid - bh / 2, 1.4, bh);
    }

    // selection
    const sel = app.selection;
    if (sel) {
      ctx.fillStyle = "rgba(139,123,255,.18)";
      ctx.fillRect(X(sel.start), top, X(sel.end) - X(sel.start), h);
      ctx.fillStyle = "#8b7bff";
      ctx.fillRect(X(sel.start), top, 1, h);
      ctx.fillRect(X(sel.end), top, 1, h);
    }

    // playhead
    const px = X(player.v.currentTime || 0);
    ctx.fillStyle = "#fff";
    ctx.fillRect(px - 0.75, top - 6, 1.5, h + 10);
    ctx.beginPath();
    ctx.arc(px, top - 6, 4, 0, Math.PI * 2);
    ctx.fill();
  },
};

timeline.c.addEventListener("mousedown", (e) => {
  if (!app.data) return;
  clearSelection();
  timeline.drag = { x: e.clientX, t: timeline.x2t(e.clientX) };
});
window.addEventListener("mousemove", (e) => {
  const dr = timeline.drag;
  if (!dr) return;
  if (Math.abs(e.clientX - dr.x) > 3) {
    const t = timeline.x2t(e.clientX);
    app.selection = { start: Math.min(dr.t, t), end: Math.max(dr.t, t) };
    timeline.draw();
  }
});
window.addEventListener("mouseup", (e) => {
  const dr = timeline.drag;
  if (!dr) return;
  timeline.drag = null;
  if (app.selection) {
    const r = timeline.c.getBoundingClientRect();
    setSelection(app.selection, e.clientX, r.top + 8);
  } else {
    player.seek(dr.t);
  }
});
window.addEventListener("resize", () => timeline.resize());

// ============================================================== selection bar
function setSelection(range, x, y) {
  app.selection = range;
  const bar = $("#selbar");
  bar.hidden = false;
  bar.style.left = Math.max(120, Math.min(window.innerWidth - 120, x)) + "px";
  bar.style.top = Math.max(60, y) + "px";
  timeline.draw();
}
function clearSelection() {
  app.selection = null;
  $("#selbar").hidden = true;
  window.getSelection()?.removeAllRanges();
  timeline.draw();
}
$("#sel-cut").addEventListener("mousedown", (e) => { e.preventDefault(); app.cutSelection(false); });
$("#sel-restore").addEventListener("mousedown", (e) => { e.preventDefault(); app.cutSelection(true); });
$("#sel-play").addEventListener("mousedown", (e) => {
  e.preventDefault();
  const s = app.selection;
  if (!s) return;
  const prevMode = app.mode;
  setMode("original");
  player.seek(s.start);
  player.play();
  const stop = () => {
    if (player.v.currentTime >= s.end || player.v.paused) {
      player.pause();
      setMode(prevMode);
      player.v.removeEventListener("timeupdate", stop);
    }
  };
  player.v.addEventListener("timeupdate", stop);
});

// ============================================================== controls
function setMode(m) {
  app.mode = m;
  for (const b of document.querySelectorAll("#mode button")) b.classList.toggle("on", b.dataset.v === m);
  player.updateTime();
}
for (const b of document.querySelectorAll("#mode button")) b.addEventListener("click", () => setMode(b.dataset.v));
for (const b of document.querySelectorAll("#pace button")) {
  b.addEventListener("click", () => app.change(() => { app.opts = { ...app.opts, pace: b.dataset.v }; }));
}
$("#opt-silences").addEventListener("change", (e) => app.change(() => { app.opts = { ...app.opts, silences: e.target.checked }; }));
$("#opt-retakes").addEventListener("change", (e) => app.change(() => { app.opts = { ...app.opts, retakes: e.target.checked }; }));
$("#opt-normalize").addEventListener("change", (e) => app.change(() => { app.opts = { ...app.opts, normalize: e.target.checked }; }));
$("#play").addEventListener("click", () => player.toggle());
$("#big-play").addEventListener("click", () => player.play());
player.v.addEventListener("click", () => player.toggle());
$("#undo").addEventListener("click", () => app.undo());
$("#redo").addEventListener("click", () => app.redo());
$("#choose").addEventListener("click", () => app.choose());
$("#open-another").addEventListener("click", () => app.choose());
$("#export").addEventListener("click", () => app.export());
$("#m-close").addEventListener("click", () => { $("#modal").hidden = true; });
$("#m-error-close").addEventListener("click", () => { $("#modal").hidden = true; });
$("#m-reveal").addEventListener("click", () => api().reveal(app.exportPath));

window.addEventListener("keydown", (e) => {
  if (!app.data || !$("#modal").hidden) return;
  const mod = e.metaKey || e.ctrlKey;
  if (e.code === "Space") { e.preventDefault(); player.toggle(); }
  else if ((e.key === "Backspace" || e.key === "Delete") && app.selection) { e.preventDefault(); app.cutSelection(false); }
  else if (mod && e.key.toLowerCase() === "z") { e.preventDefault(); e.shiftKey ? app.redo() : app.undo(); }
  else if (e.key === "Escape") clearSelection();
  else if (e.key === "ArrowLeft") player.seek(player.v.currentTime - 5);
  else if (e.key === "ArrowRight") player.seek(player.v.currentTime + 5);
});

// Drag & drop: the page only shows the hover state. Python receives the drop
// (it is the only side that can see the file's real path) and calls app.open.
const dz = $("#dropzone");
for (const ev of ["dragenter", "dragover"]) {
  window.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("over"); });
}
for (const ev of ["dragleave", "drop"]) {
  window.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("over"); });
}

// ============================================================== helpers
function show(id) {
  $("#start").hidden = id !== "start";
  $("#editor").hidden = id !== "editor";
  if (id === "start") { $("#working").hidden = true; $("#dropzone").hidden = false; }
}
function fmt(t) {
  t = Math.max(0, t);
  const m = Math.floor(t / 60), s = Math.floor(t % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}
function niceStep(raw) {
  for (const s of [1, 2, 5, 10, 15, 30, 60, 120, 300, 600]) if (s >= raw) return s;
  return 1200;
}

if (params.get("open")) app.open(params.get("open"));
