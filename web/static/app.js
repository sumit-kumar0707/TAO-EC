/* TAO-EC dashboard - vanilla JS single-page app. Every number shown comes from the backend (results.json,
   overlays.json, metrics json); nothing is synthesised client-side. */
const $ = (s, r = document) => r.querySelector(s);
const main = $("#main");
const COLORS = ["#2dd4bf", "#f5b544", "#60a5fa", "#f26d6d", "#a78bfa", "#4ade80", "#fb923c", "#e879f9"];
const colorOf = id => COLORS[id % COLORS.length];
const fmt = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v)) ? "–" : Number(v).toFixed(d);
const fmtS = s => s == null ? "–" : s >= 3600 ? `${(s / 3600).toFixed(1)} h` : s >= 90 ? `${(s / 60).toFixed(1)} min` : `${s.toFixed(1)} s`;
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const kindChip = k => `<span class="chip chip-${k}">${{ event: "Anomalous event", normal: "Normal activity", uncertain: "Uncertain" }[k] || k}</span>`;
const statusChip = s => `<span class="chip chip-${s} ${s === "running" ? "pulse" : ""}"><span class="dot"></span>${s}</span>`;
let charts = [];
function chart(id, cfg) { const el = document.getElementById(id); if (!el) return; const c = new Chart(el, cfg); charts.push(c); return c; }
function clearCharts() { charts.forEach(c => c.destroy()); charts = []; }
Chart.defaults.color = "#93a0b8"; Chart.defaults.borderColor = "rgba(255,255,255,.07)"; Chart.defaults.font.family = "Inter, Segoe UI, system-ui, sans-serif";
Chart.defaults.plugins.legend.labels.boxWidth = 10;

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m; } catch { } throw new Error(m); }
  return r.json();
}
function toast(msg, ms = 3500) { const t = $("#toast"); t.textContent = msg; t.classList.remove("hidden"); clearTimeout(t._h); t._h = setTimeout(() => t.classList.add("hidden"), ms); }
function statCard(label, value, sub = "", unit = "") { return `<div class="card stat"><div class="label">${label}</div><div class="value">${value}${unit ? `<small>${unit}</small>` : ""}</div><div class="sub">${sub}</div></div>`; }
function table(headers, rows, cls = "") {
  return `<div class="table-wrap"><table class="${cls}"><thead><tr>${headers.map(h => `<th class="${typeof h === "object" ? h.cls || "" : ""}">${typeof h === "object" ? h.t : h}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
}
const td = (v, cls = "") => `<td class="${cls}">${v}</td>`;

/* ----------------------------------------------------------------------------------------------------- router */
const routes = { dashboard: pageDashboard, analyze: pageAnalyze, history: pageHistory, benchmarks: pageBenchmarks, pipeline: pagePipeline, results: pageResults };
let pollTimer = null, raf = null;
async function navigate() {
  clearInterval(pollTimer); cancelAnimationFrame(raf); clearCharts();
  const [, route = "dashboard", arg] = location.hash.split("/");
  document.querySelectorAll(".nav a").forEach(a => a.classList.toggle("active", a.dataset.route === route || (route === "results" && a.dataset.route === "history")));
  main.innerHTML = `<div class="loading">Loading…</div>`;
  try { await (routes[route] || pageDashboard)(arg); }
  catch (e) { main.innerHTML = `<div class="error-box">Failed to load this page.\n${esc(e.message)}</div>`; }
}
window.addEventListener("hashchange", navigate);
async function health() {
  try { const h = await api("/api/health"); $("#health").className = "chip " + (h.cuda ? "chip-accent" : "chip-muted"); $("#health").innerHTML = `<span class="dot"></span>backend online · ${h.cuda ? "GPU" : "CPU"}${h.running.length ? ` · ${h.running.length} running` : ""}`; }
  catch { $("#health").className = "chip chip-failed"; $("#health").textContent = "backend offline"; }
}
window.onerror = (msg, src, line) => toast(`Script error: ${msg} (line ${line})`, 8000);
window.onunhandledrejection = e => toast(`Error: ${e.reason?.message || e.reason}`, 8000);
health(); setInterval(health, 8000); navigate();

/* -------------------------------------------------------------------------------------------------- dashboard */
async function pageDashboard() {
  const s = await api("/api/summary");
  const cats = Object.entries(s.categories).sort((a, b) => b[1] - a[1]);
  const evs = Object.entries(s.events_by_category).sort((a, b) => b[1] - a[1]);
  const pv = s.per_video.slice().sort((a, b) => a.created.localeCompare(b.created));
  main.innerHTML = `
  <div class="page-head"><div><h1>Dashboard</h1><p>Aggregate of every finished analysis in the results history (local CPU runs and the Colab T4 runs). Event scores are zero-shot similarities from X-CLIP, not calibrated probabilities.</p></div>
  <a class="btn btn-primary" href="#/analyze">▶ Analyse a video</a></div>
  <div class="grid grid-6">
    ${statCard("Videos processed", s.videos, s.running ? `${s.running} running now` : "finished runs")}
    ${statCard("Anomalous objects", s.objects, "SAM2 tracks created")}
    ${statCard("Events classified", s.events, "tracks with an anomalous label")}
    ${statCard("Most frequent event", s.most_frequent ? `<span style="font-size:18px">${esc(s.most_frequent)}</span>` : "–", "")}
    ${statCard("Avg processing time", fmtS(s.avg_total_s), "end-to-end, mixed CPU / T4")}
    ${statCard("Avg event score", s.avg_conf == null ? "–" : fmt(s.avg_conf, 2), "mean X-CLIP similarity")}
  </div>
  <div class="grid grid-3 sp">
    <div class="card"><h3>Anomaly categories <span class="sub">all tracks</span></h3><div class="chart-box"><canvas id="c-cat"></canvas></div></div>
    <div class="card"><h3>Events by category <span class="sub">anomalous only</span></h3><div class="chart-box"><canvas id="c-ev"></canvas></div></div>
    <div class="card"><h3>Normal vs anomalous frames <span class="sub">per video</span></h3><div class="chart-box"><canvas id="c-frames"></canvas></div></div>
  </div>
  <div class="grid grid-2 sp">
    <div class="card"><h3>Detections over time <span class="sub">runs in chronological order</span></h3><div class="chart-box"><canvas id="c-time"></canvas></div></div>
    <div class="card"><h3>Recent analyses</h3>${table(["Video", "Device", { t: "Objects", cls: "num" }, { t: "Events", cls: "num" }, { t: "Time", cls: "num" }],
      pv.slice().reverse().slice(0, 8).map(v => `<tr class="clickable" onclick="location.hash='#/results/${v.id}'">${td(esc(v.name))}${td(`<span class="chip chip-muted">${esc(v.device.split(" ")[0])}</span>`)}${td(v.objects, "num")}${td(v.events, "num")}${td(fmtS(v.total_s), "num")}</tr>`))}</div>
  </div>`;
  if (!s.videos) { main.querySelector(".grid-3").insertAdjacentHTML("beforebegin", `<div class="empty sp">No finished analyses yet. Run one from the Video Analysis page.</div>`); return; }
  chart("c-cat", { type: "doughnut", data: { labels: cats.map(c => c[0]), datasets: [{ data: cats.map(c => c[1]), backgroundColor: COLORS, borderWidth: 0 }] }, options: { maintainAspectRatio: false, cutout: "62%", plugins: { legend: { position: "right" } } } });
  chart("c-ev", { type: "bar", data: { labels: evs.map(c => c[0]), datasets: [{ data: evs.map(c => c[1]), backgroundColor: "#2dd4bf", borderRadius: 6 }] }, options: { maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true, ticks: { precision: 0 } } } } });
  chart("c-frames", { type: "bar", data: { labels: pv.map(v => v.name.length > 22 ? v.name.slice(0, 22) + "…" : v.name), datasets: [{ label: "normal frames", data: pv.map(v => v.normal), backgroundColor: "#4ade80", stack: "a", borderRadius: 4 }, { label: "anomalous frames", data: pv.map(v => v.anomalous), backgroundColor: "#f26d6d", stack: "a", borderRadius: 4 }] }, options: { maintainAspectRatio: false, scales: { x: { stacked: true, ticks: { font: { size: 10 } } }, y: { stacked: true, beginAtZero: true } } } });
  chart("c-time", { type: "line", data: { labels: pv.map(v => v.created.replace("T", " ").slice(5, 16)), datasets: [{ label: "objects tracked", data: pv.map(v => v.objects), borderColor: "#60a5fa", backgroundColor: "rgba(96,165,250,.15)", fill: true, tension: .3 }, { label: "events classified", data: pv.map(v => v.events), borderColor: "#f5b544", backgroundColor: "rgba(245,181,68,.12)", fill: true, tension: .3 }] }, options: { maintainAspectRatio: false, scales: { y: { beginAtZero: true, ticks: { precision: 0 } } } } });
}

/* ---------------------------------------------------------------------------------------------------- analyze */
async function pageAnalyze() {
  const [samples, jobs] = await Promise.all([api("/api/samples"), api("/api/jobs")]);
  const running = jobs.filter(j => j.status === "running");
  const opt = (g) => samples.filter(s => s.group === g).map(s => `<option value="${s.path}">${s.name}</option>`).join("");
  const groups = [...new Set(samples.map(s => s.group))];
  main.innerHTML = `
  <div class="page-head"><div><h1>Video Analysis</h1><p>Runs the unchanged inference-only pipeline (<span class="mono">scripts/demo.py</span>) on a video: detector → attribute scorer → robust filtering → SAM2 → X-CLIP. On this laptop (CPU) expect roughly 8–15 s per frame; a 160-frame clip takes about 40 minutes. Use <em>max frames</em> to shorten a long video.</p></div></div>
  <div class="grid grid-2">
    <div class="card"><h3>New analysis</h3>
      <form id="form" class="form">
        <div class="drop" id="drop"><strong>Drop a video here</strong> or click to choose<div class="file" id="fname">no file selected</div><input type="file" id="video" accept="video/*" class="hidden"></div>
        <div class="field"><label>…or pick a sample video from the project data</label><select name="sample" id="sample"><option value="">— none —</option>${groups.map(g => `<optgroup label="${g}">${opt(g)}</optgroup>`).join("")}</select></div>
        <div class="field"><label>Normal-behaviour reference (same camera, recommended)</label>
          <div class="row"><input type="file" id="normal" accept="video/*"><span class="dim">or sample:</span><select name="normal_sample" id="normal_sample"><option value="">— first 30 % of the input is assumed normal —</option>${groups.map(g => `<optgroup label="${g}">${opt(g)}</optgroup>`).join("")}</select></div>
          <div class="hint">TAO's scorer is fitted on normal footage (GMM + kNN). No training or fine-tuning of any network happens.</div></div>
        <div class="grid grid-3">
          <div class="field"><label>Name</label><input type="text" name="name" placeholder="optional"></div>
          <div class="field"><label>Event prompts</label><select name="prompts"><option value="events">events: fall / fight / accident</option><option value="ped2">ped2: bicycle / skateboard / vehicle</option></select></div>
          <div class="field"><label>τ (anomaly threshold)</label><input type="number" name="tau" value="1.5" step="0.1" min="0.2" max="4"></div>
          <div class="field"><label>SAM2 input size</label><select name="sam2_size"><option value="512">512 (CPU, ~3 s/frame)</option><option value="1024">1024 (paper setting, ~25 s/frame on CPU)</option></select></div>
          <div class="field"><label>Optical flow</label><select name="flow"><option value="dis">DIS (fast)</option><option value="raft">RAFT-small</option></select></div>
          <div class="field"><label>Max frames (0 = all)</label><input type="number" name="max_frames" value="0" min="0" step="10"></div>
        </div>
        <div class="row between"><div class="hint" id="est">Duration and frame count appear after you choose a file.</div><button class="btn btn-primary" id="go" type="submit">Start analysis</button></div>
      </form>
    </div>
    <div class="card"><h3>Processing status</h3>
      <div id="status">${running.length ? "" : `<div class="empty">No analysis running. Start one on the left, or open a finished result from the history.</div>`}</div>
    </div>
  </div>`;
  const drop = $("#drop"), fileIn = $("#video"), est = $("#est");
  drop.onclick = () => fileIn.click();
  drop.ondragover = e => { e.preventDefault(); drop.classList.add("over"); }; drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = e => { e.preventDefault(); drop.classList.remove("over"); fileIn.files = e.dataTransfer.files; fileIn.dispatchEvent(new Event("change")); };
  fileIn.onchange = () => {
    const f = fileIn.files[0]; if (!f) return; $("#fname").textContent = `${f.name} (${(f.size / 1e6).toFixed(1)} MB)`; $("#sample").value = "";
    const v = document.createElement("video"); v.preload = "metadata"; v.src = URL.createObjectURL(f);
    v.onloadedmetadata = () => { est.innerHTML = `Duration <b>${v.duration.toFixed(1)} s</b>, ${v.videoWidth}×${v.videoHeight}. At ~25 fps that is ≈ ${Math.round(v.duration * 25)} frames → roughly <b>${fmtS(v.duration * 25 * 12)}</b> on CPU (plus the normal reference). Consider max frames = 150.`; URL.revokeObjectURL(v.src); };
  };
  $("#sample").onchange = () => { if ($("#sample").value) { fileIn.value = ""; $("#fname").textContent = "using sample " + $("#sample").value; est.textContent = "Sample clips are 150–180 frames: about 40 min on CPU with a normal reference."; } };
  $("#form").onsubmit = async e => {
    e.preventDefault();
    const fd = new FormData(e.target);
    if (fileIn.files[0]) fd.append("video", fileIn.files[0]);
    if ($("#normal").files[0]) fd.append("normal", $("#normal").files[0]);
    if (!fileIn.files[0] && !fd.get("sample")) { toast("Choose a video file or a sample first."); return; }
    $("#go").disabled = true; $("#go").textContent = "Uploading…";
    try { const j = await api("/api/jobs", { method: "POST", body: fd }); toast("Analysis started: " + j.name); watch(j.id); }
    catch (err) { toast("Could not start: " + err.message); }
    $("#go").disabled = false; $("#go").textContent = "Start analysis";
  };
  if (running.length) running.forEach(j => watch(j.id));
}
function watch(id) {
  const box = $("#status"); if (!box) return;
  const render = j => {
    let el = document.getElementById("job-" + id);
    if (!el) { el = document.createElement("div"); el.id = "job-" + id; el.className = "sp"; box.querySelector(".empty")?.remove(); box.prepend(el); }
    const pct = Math.round((j.progress || 0) * 100);
    el.innerHTML = `<div class="row between"><div><b>${esc(j.name)}</b> <span class="dim">${esc(j.device || "")}</span></div>${statusChip(j.status)}</div>
      <div class="progress sp"><div style="width:${pct}%"></div></div>
      <div class="row between" style="margin-top:8px"><span class="muted">${esc(j.stage || "")}</span><span class="mono dim">${pct}% · ${fmtS(j.elapsed_s || 0)}</span></div>
      ${j.status === "failed" ? `<div class="error-box sp">${esc(j.error || "failed")}</div>` : ""}
      ${j.status === "done" ? `<div class="row sp"><a class="btn btn-primary" href="#/results/${id}">Open results</a></div>` : ""}
      <details class="sp"><summary>pipeline log</summary><div class="log">${esc(j.log_tail || "")}</div></details>`;
  };
  const tick = async () => { try { const j = await api("/api/jobs/" + id); render(j); if (j.status !== "running") { clearInterval(pollTimer); if (j.status === "done") toast("Analysis finished: " + j.name); } } catch (e) { clearInterval(pollTimer); } };
  clearInterval(pollTimer); tick(); pollTimer = setInterval(tick, 3000);
}

/* ---------------------------------------------------------------------------------------------------- history */
async function pageHistory() {
  const jobs = await api("/api/jobs");
  main.innerHTML = `<div class="page-head"><div><h1>Results History</h1><p>Every analysis record: uploads made from this dashboard and the finished runs found under <span class="mono">outputs/demo_*</span> (local CPU) and the ingested Colab T4 runs. Deleting an imported run only hides the record; the pipeline outputs on disk are never touched.</p></div><a class="btn btn-primary" href="#/analyze">▶ New analysis</a></div>
  <div class="card">${jobs.length ? table(["Video", "Status", "Device", "Detected events", { t: "Objects", cls: "num" }, { t: "Anomalous frames", cls: "num" }, { t: "Processing", cls: "num" }, "Created", ""],
    jobs.map(j => `<tr class="clickable" onclick="location.hash='#/results/${j.id}'">${td(`<b>${esc(j.name)}</b><div class="dim mono" style="font-size:11px">${esc(j.video || "")}</div>`)}${td(statusChip(j.status))}${td(`<span class="chip chip-muted">${esc((j.device || "").split(" (")[0])}</span>`)}
      ${td(j.status === "done" ? (j.events.length ? [...new Set(j.events)].map(e => `<span class="chip chip-event">${esc(e)}</span>`).join(" ") : `<span class="dim">none</span>`) : "–")}${td(j.n_objects ?? "–", "num")}${td(j.status === "done" ? `${j.n_anomalous_frames} / ${j.frames}` : "–", "num")}${td(fmtS(j.total_s), "num")}${td(`<span class="mono dim">${esc((j.created || "").replace("T", " "))}</span>`)}
      ${td(`<button class="btn btn-sm btn-danger btn-ghost" onclick="event.stopPropagation();delJob('${j.id}','${esc(j.name)}')" ${j.status === "running" ? "disabled" : ""}>delete</button>`)}</tr>`)) : `<div class="empty">No records yet.</div>`}</div>`;
}
async function delJob(id, name) { if (!confirm(`Delete the record "${name}"?`)) return; try { await api("/api/jobs/" + id, { method: "DELETE" }); toast("Deleted " + name); navigate(); } catch (e) { toast("Delete failed: " + e.message); } }

/* ---------------------------------------------------------------------------------------------------- results */
async function pageResults(id) {
  const d = await api("/api/jobs/" + id);
  if (d.status !== "done") {
    main.innerHTML = `<div class="page-head"><div><h1>${esc(d.name)}</h1><p>This analysis is ${d.status}.</p></div><a class="btn" href="#/history">← History</a></div><div class="card"><div id="status"></div></div>`;
    if (d.status === "running") watch(id); else $("#status").innerHTML = `<div class="error-box">${esc(d.error || "failed")}</div>`;
    return;
  }
  const t = d.timing || {}, m = d.media, hasOv = m.overlays;
  const events = d.tracks.filter(x => x.kind === "event"), uncertain = d.tracks.filter(x => x.kind === "uncertain"), normal = d.tracks.filter(x => x.kind === "normal");
  main.innerHTML = `
  <div class="page-head"><div><h1>${esc(d.name)}</h1><p><span class="mono">${esc(d.video)}</span> · ${d.frames} frames · ${d.size[0]}×${d.size[1]} · ${fmt(d.fps, 1)} fps · ${fmt(d.duration_s, 1)} s · ${esc(d.device)} · ${esc(d.note || "")} · τ = ${d.results.tau}</p></div>
    <div class="row"><a class="btn" href="#/history">← History</a><a class="btn" href="/media/${id}/results" target="_blank">results.json</a>${hasOv ? `<a class="btn" href="/media/${id}/overlays" target="_blank">overlays.json</a>` : ""}</div></div>
  <div class="grid grid-4">
    ${statCard("Anomalous frames", `${d.anomalous_frames.length}<small>/ ${d.frames}</small>`, "attribute score > τ")}
    ${statCard("Tracked objects", d.tracks.length, `${d.sam2.n_prompts ?? "–"} SAM2 prompts`)}
    ${statCard("Anomalous events", events.length, `${uncertain.length} uncertain · ${normal.length} rejected as normal`)}
    ${statCard("Processing", fmtS(t.total_s), `${fmt(t.pipeline_fps, 2)} FPS end-to-end`)}
  </div>
  <div class="grid grid-3 sp">
    <div class="card span-2"><h3>Video <span class="sub" id="mode-note"></span></h3>
      <div class="row between" style="margin-bottom:10px">
        <div class="seg"><button id="m-live" ${hasOv ? "" : "disabled"}>Original + live overlays</button><button id="m-ann" ${m.annotated ? "" : "disabled"}>Annotated video (pipeline render)</button><button id="m-orig" ${m.input ? "" : "disabled"}>Original only</button></div>
        <div class="row" id="toggles"><label class="toggle"><input type="checkbox" id="t-box" checked>Bounding boxes</label><label class="toggle"><input type="checkbox" id="t-mask" checked>SAM2 masks</label><label class="toggle"><input type="checkbox" id="t-id" checked>Track IDs</label></div>
      </div>
      <div class="player"><video id="vid" playsinline muted></video><canvas id="cv"></canvas><div class="hud"><span class="chip chip-muted" id="hud-frame">frame 0</span><span class="chip" id="hud-anom"></span></div></div>
      <div class="controls"><button class="btn btn-sm" id="b-play">▶ Play</button><button class="btn btn-sm" id="b-prev">◀ frame</button><button class="btn btn-sm" id="b-next">frame ▶</button><input type="range" id="seek" min="0" max="${d.frames - 1}" value="0" step="1"><span class="frame-readout" id="readout"></span></div>
      <div class="legend">${d.tracks.map(x => `<span><i style="background:${colorOf(x.id)}"></i>id ${x.id}: ${esc(x.display)}</span>`).join("")}</div>
      ${hasOv ? "" : `<div class="note warn sp">This run was made before per-frame mask export was added, so only the video rendered by the pipeline is available; overlay toggles are disabled. New analyses save <span class="mono">overlays.json</span> and support live boxes / masks / ids.</div>`}
    </div>
    <div class="card"><h3>Event timeline <span class="sub">click to seek</span></h3><div class="timeline" id="tl">${d.timeline.map((e, i) => `<div class="tl ${e.kind}" data-f="${e.frame}" data-i="${i}"><span class="t">${e.time}</span><span>${esc(e.text)}</span></div>`).join("")}</div></div>
  </div>
  <div class="card sp"><h3>Event classification <span class="sub">X-CLIP zero-shot · ${d.labels.join(" / ")}</span></h3>
    ${d.tracks.length ? `<div class="events">${d.tracks.map(x => eventCard(x, d)).join("")}</div>` : `<div class="empty">No object crossed the anomaly threshold, so nothing was tracked or classified.</div>`}
    <div class="note sp">${esc(d.score_note)} Labels under ${0.5} are shown as "Unknown / Uncertain Event"; tracks whose best label is a normal activity are rejected (TAO-EC label rejection).</div>
    <details class="sp"><summary>Text prompts used (${d.prompts.length})</summary><div class="prompts">${d.prompts.map(p => `<span>${esc(p)}</span>`).join("")}</div></details>
  </div>
  <div class="grid grid-3 sp">
    <div class="card span-2"><h3>Object tracking</h3>${table(["ID", "First", "Last", { t: "Frames", cls: "num" }, { t: "Duration", cls: "num" }, "Box (first → last)", "Mask", "Classification"],
      d.tracks.map(x => `<tr>${td(`<span class="chip" style="background:${colorOf(x.id)}22;color:${colorOf(x.id)};border-color:${colorOf(x.id)}55">id ${x.id}</span>`)}${td(`${x.first_frame} <span class="dim">(${x.start})</span>`)}${td(`${x.last_frame} <span class="dim">(${x.end})</span>`)}${td(x.frames, "num")}${td(fmt(x.duration_s, 1) + " s", "num")}
        ${td(x.box_first ? `<span class="mono">[${x.box_first.join(", ")}]</span> → <span class="mono">[${x.box_last.join(", ")}]</span>` : `<span class="dim">not saved in this run</span>`)}${td(x.mask_available ? `<span class="chip chip-done">available</span>` : `<span class="chip chip-muted">render only</span>`)}${td(`${esc(x.display)} <span class="dim mono">${fmt(x.confidence, 2)}</span>`)}</tr>`))}</div>
    <div class="card"><h3>Timing <span class="sub">${d.cuda ? "GPU" : "CPU"}</span></h3><div class="kv">
      ${[["Normal reference features", t.features_normal_s], ["Input features (det + flow + CLIP)", t.features_input_s], ["Attribute scoring", t.scoring_s], ["SAM2 segmentation + tracking", t.sam2_s], ["X-CLIP classification", t.events_s], ["Rendering / export", t.render_s], ["Total", t.total_s]].map(([k, v]) => `<span class="k">${k}</span><span class="v">${fmtS(v)}</span>`).join("")}
      <span class="k">Pipeline FPS (excl. reference)</span><span class="v">${fmt(t.pipeline_fps, 3)}</span><span class="k">SAM2 objects / prompts</span><span class="v">${d.sam2.n_objects ?? "–"} / ${d.sam2.n_prompts ?? "–"}</span></div>
      <div class="note info sp">These are predictions on this video. Benchmark metrics (AUROC, RBDC, …) need ground truth and live on the Research Results page.</div></div>
  </div>`;
  setupPlayer(d, id);
}
function eventCard(x, d) {
  const probs = Object.entries(x.probs || {}).sort((a, b) => b[1] - a[1]);
  return `<div class="event-card"><div class="idbox" style="background:${colorOf(x.id)}">${x.id}</div>
    <div><div class="row"><span class="title">${esc(x.display)}</span>${kindChip(x.kind)}</div>
      <div class="meta"><span>raw label <b class="mono">${esc(x.label)}</b></span><span>object id <b>${x.id}</b></span><span>${x.start} → ${x.end}</span><span>${x.frames} frames (${fmt(x.duration_s, 1)} s)</span><span>${x.mask_available ? "mask + box per frame" : "mask in rendered video"}</span>${x.box_first ? `<span>first box <span class="mono">[${x.box_first.join(",")}]</span></span>` : ""}</div>
      <div class="bars">${probs.map(([l, p], i) => `<div class="bar ${i === 0 ? "top" : ""}"><span>${esc(l)}</span><div><div style="width:${(p * 100).toFixed(1)}%"></div></div><span class="mono">${(p * 100).toFixed(1)}%</span></div>`).join("")}</div></div>
    <div class="score"><div class="big">${fmt(x.confidence, 2)}</div><div class="lbl">zero-shot score</div><button class="btn btn-sm sp" onclick="seekFrame(${x.first_frame})">jump ↗</button></div></div>`;
}
let player = null;
function seekFrame(f) { if (player) player.seek(f); }
function setupPlayer(d, id) {
  const vid = $("#vid"), cv = $("#cv"), ctx = cv.getContext("2d"), fps = d.fps, n = d.frames;
  const anomSet = new Set(d.anomalous_frames);
  let overlays = null, mode = d.media.overlays ? "live" : (d.media.annotated ? "ann" : "orig");
  const src = { live: `/media/${id}/input`, orig: `/media/${id}/input`, ann: `/media/${id}/annotated` };
  const setMode = async mo => {
    mode = mo; ["live", "ann", "orig"].forEach(k => $("#m-" + k).classList.toggle("active", k === mo));
    $("#toggles").style.opacity = mo === "live" ? 1 : .35;
    $("#mode-note").textContent = mo === "live" ? "boxes and masks drawn from overlays.json" : mo === "ann" ? "annotated.mp4 written by demo.py" : "input frames as processed";
    const f = curFrame(); const wasPlaying = !vid.paused; vid.src = src[mo]; vid.load(); vid.onloadedmetadata = () => { seek(f); if (wasPlaying) vid.play(); };
    if (mo === "live" && !overlays) overlays = await api(`/media/${id}/overlays`);
    draw();
  };
  const curFrame = () => Math.min(n - 1, Math.max(0, Math.round(vid.currentTime * fps)));
  const seek = f => { vid.currentTime = (f + 0.5) / fps; };
  const draw = () => {
    const f = curFrame();
    if (cv.width !== vid.videoWidth && vid.videoWidth) { cv.width = vid.videoWidth; cv.height = vid.videoHeight; }
    ctx.clearRect(0, 0, cv.width, cv.height);
    $("#hud-frame").textContent = `frame ${f} · ${(f / fps).toFixed(2)} s`;
    const an = anomSet.has(f); $("#hud-anom").className = "chip " + (an ? "chip-event" : "chip-normal"); $("#hud-anom").textContent = an ? "anomalous frame" : "normal";
    $("#seek").value = f; $("#readout").textContent = `${f} / ${n - 1}`;
    document.querySelectorAll("#tl .tl").forEach(el => el.classList.toggle("active", +el.dataset.f <= f && (el.nextElementSibling ? +el.nextElementSibling.dataset.f > f : true)));
    if (mode !== "live" || !overlays) return;
    const items = overlays.frames[String(f)] || [];
    const sx = cv.width / overlays.size[0], sy = cv.height / overlays.size[1];
    for (const it of items) {
      const col = colorOf(it.id);
      if ($("#t-mask").checked) { ctx.fillStyle = col + "66"; ctx.strokeStyle = col; ctx.lineWidth = 1.5; for (const poly of it.polys) { ctx.beginPath(); for (let i = 0; i < poly.length; i += 2) i ? ctx.lineTo(poly[i] * sx, poly[i + 1] * sy) : ctx.moveTo(poly[i] * sx, poly[i + 1] * sy); ctx.closePath(); ctx.fill(); ctx.stroke(); } }
      if ($("#t-box").checked) { const [x1, y1, x2, y2] = it.box; ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy); }
      if ($("#t-id").checked) { const ev = d.tracks.find(t => t.id === it.id); const txt = ev ? `id ${it.id} · ${ev.label} ${ev.confidence.toFixed(2)}` : `id ${it.id}`; ctx.font = `bold ${Math.max(11, cv.width / 48)}px Inter, sans-serif`; const w = ctx.measureText(txt).width + 8; const y = Math.max(14, it.box[1] * sy - 4); ctx.fillStyle = col; ctx.fillRect(it.box[0] * sx, y - 13, w, 16); ctx.fillStyle = "#06120f"; ctx.fillText(txt, it.box[0] * sx + 4, y); }
    }
  };
  const loop = () => { draw(); raf = requestAnimationFrame(loop); };
  $("#m-live").onclick = () => setMode("live"); $("#m-ann").onclick = () => setMode("ann"); $("#m-orig").onclick = () => setMode("orig");
  $("#b-play").onclick = () => vid.paused ? vid.play() : vid.pause();
  vid.onplay = () => $("#b-play").textContent = "❚❚ Pause"; vid.onpause = () => $("#b-play").textContent = "▶ Play";
  $("#b-prev").onclick = () => { vid.pause(); seek(curFrame() - 1); }; $("#b-next").onclick = () => { vid.pause(); seek(curFrame() + 1); };
  $("#seek").oninput = e => { vid.pause(); seek(+e.target.value); };
  document.querySelectorAll("#tl .tl").forEach(el => el.onclick = () => { vid.pause(); seek(+el.dataset.f); });
  document.querySelectorAll("#toggles input").forEach(i => i.onchange = draw);
  vid.onclick = () => $("#b-play").onclick();
  player = { seek: f => { vid.pause(); seek(f); window.scrollTo({ top: 0, behavior: "smooth" }); } };
  setMode(mode); loop();
}

/* -------------------------------------------------------------------------------------------------- benchmarks */
async function pageBenchmarks() {
  const b = await api("/api/benchmarks");
  const best = key => Math.max(...b.ped2.filter(r => r[key] != null && !r.name.includes("Oracle") && !r.name.includes("paper")).map(r => r[key]));
  const num = (r, k) => r[k] == null ? `<td class="num dim">–</td>` : `<td class="num ${r[k] === best(k) ? "best" : ""}">${fmt(r[k], 1)}</td>`;
  const group = (title) => `<tr class="group"><td colspan="9">${title}</td></tr>`;
  const ped = [];
  ped.push(group("Reference")); ped.push(...b.ped2.filter(r => r.name.includes("paper")).map(row));
  ped.push(group("Colab T4 · SAM2 Base+ @1024 · all 12 test clips")); ped.push(...b.ped2.filter(r => r.setting.includes("Colab")).map(row));
  ped.push(group("Laptop CPU · SAM2 Tiny @512 · ablation of the TAO-EC tracker additions (clips 1–4)")); ped.push(...b.ped2.filter(r => r.setting.startsWith("CPU")).map(row));
  function row(r) { return `<tr class="${r.name.includes("final") ? "highlight" : ""}">${td(r.name)}${td(`<span class="dim">${esc(r.setting)}</span>`)}${td(r.prompts)}${td(r.clips, "num")}${num(r, "auroc")}${num(r, "ap")}${num(r, "f1")}${num(r, "rbdc")}${num(r, "tbdc")}</tr>`; }
  const abl = b.ped2.filter(r => r.setting.startsWith("CPU") && !r.name.includes("Oracle"));
  const ev = b.events, methods = ev ? Object.keys(ev.metrics) : [];
  const mName = { xclip_mean: "X-CLIP, mean over windows", xclip_max: "X-CLIP, max over windows", clip_avg_mean: "CLIP frame-average baseline, mean", clip_avg_max: "CLIP frame-average baseline, max" };
  main.innerHTML = `
  <div class="page-head"><div><h1>Research Results</h1><p>Benchmark evaluations against ground truth. These numbers come from the evaluation scripts (stage 7 / stage 9) and the authors' metric code, not from uploaded videos.</p></div></div>
  <div class="card"><h3>UCSD Ped2 · pixel-level and object-level metrics <span class="sub">AUROC / AP / F1 over GT-anomalous frames · RBDC / TBDC via the authors' script</span></h3>
    ${table(["Run", "Setting", "Prompts", { t: "Clips", cls: "num" }, { t: "Pixel AUROC", cls: "num" }, { t: "Pixel AP", cls: "num" }, { t: "Pixel F1", cls: "num" }, { t: "RBDC", cls: "num" }, { t: "TBDC", cls: "num" }], ped)}
    <div class="note sp">${b.notes.map(esc).join(" ")} The oracle rows feed ground-truth masks as SAM2 prompts and bound what the segmentation/tracking stage can reach. Teal numbers are the best non-oracle values.</div></div>
  <div class="grid grid-2 sp">
    <div class="card"><h3>TAO-EC tracker ablation <span class="sub">clips 1–4, CPU</span></h3><div class="chart-box tall"><canvas id="c-abl"></canvas></div></div>
    <div class="card"><h3>Frame-level AUC of the attribute scorer <span class="sub">anomaly detection before segmentation</span></h3>${table(["Scorer", { t: "Test clips", cls: "num" }, { t: "Micro AUC", cls: "num" }, { t: "Macro AUC", cls: "num" }], b.frame_auc.map(r => `<tr>${td(esc(r.name))}${td(r.clips, "num")}${td(fmt(r.micro, 2), "num")}${td(r.macro == null ? "–" : fmt(r.macro, 2), "num")}</tr>`))}
      <h3 class="sp">Measured timings <span class="sub">docs/DEVLOG.md</span></h3>${table(["Stage", "Laptop CPU", "Colab T4"], b.timings.map(r => `<tr>${td(esc(r.stage))}${td(esc(r.cpu), "mono")}${td(esc(r.gpu), "mono")}</tr>`))}</div>
  </div>
  ${ev ? `<div class="card sp"><h3>Event classification · ${ev.n_clips}-clip mini-set <span class="sub">UR Fall (fall, adl) + UCF-Crime (fight, accident, normal) · clip-level labels</span></h3>
    <div class="grid grid-4">${methods.map(k => statCard(mName[k] || k, `${(ev.metrics[k].accuracy * 100).toFixed(1)}<small>%</small>`, `macro-F1 ${fmt(ev.metrics[k].macro_f1, 3)}`)).join("")}</div>
    <div class="grid grid-2 sp">
      <div><h3>Per-class precision / recall / F1 <span class="sub">X-CLIP (mean)</span></h3>${table(["Class", { t: "Precision", cls: "num" }, { t: "Recall", cls: "num" }, { t: "F1", cls: "num" }, { t: "Support", cls: "num" }], Object.entries(ev.metrics.xclip_mean.per_class).map(([c, v]) => `<tr>${td(esc(c))}${td(fmt(v.precision, 3), "num")}${td(fmt(v.recall, 3), "num")}${td(fmt(v.f1, 3), "num")}${td(v.support, "num")}</tr>`))}
        <div class="note sp">Fights are the weak class (${ev.metrics.xclip_mean.per_class.fight?.recall * 8 | 0} / 8): the UCF-Crime fight clips are low resolution with small people. A non-temporal CLIP frame-average baseline reaches a similar accuracy, so the limit is the footage and the zero-shot prompts, not the tracker.</div></div>
      <div><h3>Confusion matrix <span class="sub">rows = true, columns = predicted · X-CLIP (mean)</span></h3>${confusion(ev.labels, ev.metrics.xclip_mean.confusion)}
        <div class="row sp">${Object.entries(ev.images).map(([k, p]) => `<a href="/${p}" target="_blank" class="chip chip-muted">${k}.png ↗</a>`).join("")}</div></div>
    </div>
    <details class="sp"><summary>All ${ev.n_clips} clips</summary>${table(["Clip", "True", "X-CLIP", { t: "score", cls: "num" }, "CLIP-avg", { t: "score", cls: "num" }, { t: "Frames", cls: "num" }], ev.rows.map(r => `<tr>${td(`<span class="mono">${esc(r.video)}</span>`)}${td(r.true)}${td(r.xclip === r.true ? `<span class="chip chip-done">${r.xclip}</span>` : `<span class="chip chip-failed">${r.xclip}</span>`)}${td(fmt(r.xclip_conf, 2), "num")}${td(r.clip_avg === r.true ? `<span class="chip chip-done">${r.clip_avg}</span>` : `<span class="chip chip-failed">${r.clip_avg}</span>`)}${td(fmt(r.clip_avg_conf, 2), "num")}${td(r.frames, "num")}</tr>`))}</details>
  </div>` : ""}
  ${b.stage8.length ? `<div class="card sp"><h3>Labels given to the Ped2 SAM2 tracks <span class="sub">stage 8 · ped2 prompts</span></h3><div class="grid grid-2">${b.stage8.map(s => `<div><b>${esc(s.name)}</b> · ${s.n} tracks · mean score ${fmt(s.mean_conf, 2)} · ${fmt(s.mean_seconds, 2)} s/object<div class="bars sp">${s.labels.map(l => `<div class="bar"><span>${l}</span><div><div style="width:${(100 * (s.counts[l] || 0) / s.n).toFixed(0)}%"></div></div><span class="mono">${s.counts[l] || 0}</span></div>`).join("")}</div></div>`).join("")}</div>
    <div class="note sp">Ped2 has no event labels, so these are qualitative: the anomalous objects in Ped2 are cyclists, skateboarders and carts, which is what the zero-shot classifier names them.</div></div>` : ""}`;
  chart("c-abl", { type: "bar", data: { labels: abl.map(r => r.name.replace("TAO-EC ", "")), datasets: [{ label: "Pixel AP", data: abl.map(r => r.ap), backgroundColor: "#2dd4bf", borderRadius: 5 }, { label: "RBDC", data: abl.map(r => r.rbdc), backgroundColor: "#f5b544", borderRadius: 5 }, { label: "TBDC", data: abl.map(r => r.tbdc), backgroundColor: "#60a5fa", borderRadius: 5 }] }, options: { maintainAspectRatio: false, scales: { y: { beginAtZero: true, max: 100 }, x: { ticks: { font: { size: 10 } } } } } });
}
function confusion(labels, cm) {
  const mx = Math.max(...cm.flat());
  let h = `<div class="cm" style="grid-template-columns: 90px repeat(${labels.length}, 1fr)"><div></div>${labels.map(l => `<div class="cell hdr">${l}</div>`).join("")}`;
  cm.forEach((row, i) => { h += `<div class="cell hdr" style="text-align:right">${labels[i]}</div>` + row.map((v, j) => `<div class="cell" style="background:rgba(${i === j ? "45,212,191" : "242,109,109"},${(0.12 + 0.75 * v / mx).toFixed(2)});color:${v / mx > .5 ? "#06120f" : "#e6eaf2"}">${v}</div>`).join(""); });
  return h + "</div>";
}

/* ---------------------------------------------------------------------------------------------------- pipeline */
async function pagePipeline() {
  const [p, jobs] = await Promise.all([api("/api/pipeline"), api("/api/jobs")]);
  const demo = jobs.find(j => j.status === "done" && j.overlays) || jobs.find(j => j.status === "done");
  const tagCls = t => t.includes("TAO-EC") ? "chip-violet" : t.includes("reproduced") ? "chip-accent" : t === "data" ? "chip-muted" : "chip-blue";
  main.innerHTML = `
  <div class="page-head"><div><h1>Pipeline Demonstration</h1><p>How a video becomes per-object masks with event labels. Teal = TAO stage reproduced with pretrained weights, violet = TAO-EC addition. Every image is a real output of the project, not an illustration.</p></div>
    ${demo ? `<a class="btn btn-primary" href="#/results/${demo.id}">Open a live result ↗</a>` : ""}</div>
  <div class="flow">${p.steps.map((s, i) => `<div class="card step"><div class="n">${i + 1}</div><span class="tag chip ${tagCls(s.tag)}">${esc(s.tag)}</span><h4 style="margin-top:8px">${esc(s.title.replace(/^\d+\.\s*/, ""))}</h4>
    ${s.available ? `<img class="img" src="/${s.img}" alt="">` : `<div class="empty">image not generated</div>`}<p>${esc(s.text)}</p></div>`).join("")}</div>
  <div class="grid grid-2 sp">
    <div class="card"><h3>System architecture</h3><img class="img" src="/${p.architecture}" alt="architecture"></div>
    <div class="card"><h3>What is reused, what is new</h3>
      ${table(["Component", "Source", "Status"], [["Mask R-CNN R50-FPN detector", "torchvision, COCO weights", "pretrained, frozen"], ["RAFT-small / DIS optical flow", "torchvision / OpenCV", "pretrained, frozen"], ["CLIP ViT-B/16 appearance features", "openai/clip-vit-base-patch16", "pretrained, frozen"], ["AI-VAD attribute scorer (GMM + kNN)", "TAO released code", "fitted on normal footage only"], ["Robust filtering Algorithm 1", "TAO released code", "reproduced + gap-scaled id reuse"], ["SAM2 video predictor", "facebook/sam2.1", "pretrained, frozen; + backward propagation, entry filter"], ["X-CLIP zero-shot classifier", "microsoft/xclip-base-patch32", "pretrained, frozen; prompt ensemble"], ["Zero-shot label rejection", "TAO-EC", "new post-filter"]].map(r => `<tr>${td(r[0])}${td(`<span class="mono dim">${r[1]}</span>`)}${td(r[2])}</tr>`))}
      <div class="note sp">No gradient-based training or fine-tuning is used anywhere. The only "fitting" is the GMM and kNN index on normal-reference features, exactly as in the released TAO code.</div></div>
  </div>`;
}
