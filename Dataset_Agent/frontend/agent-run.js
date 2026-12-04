"use strict";
// Agent run screen: start a collection run, follow it live (SSE), answer its questions,
// review the images the detectors disagree on, and export / hand versions to the Lab.
(() => {
  const root = document.createElement("div");
  root.className = "agent-run";
  const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
  const vn = n => new Intl.NumberFormat("vi-VN").format(n ?? 0);
  const clamp = n => Math.min(1, Math.max(0, n));
  const say = message => window.toast?.(message);
  const FINAL = ["completed", "stopped", "failed"];
  const ACTIVE = ["queued", "running", "waiting"];
  const STATUS = {queued:"Đang xếp lượt", running:"Đang chạy", waiting:"Chờ bạn quyết định", paused:"Đã tạm dừng",
    stopped:"Đã dừng", completed:"Hoàn tất", failed:"Gặp lỗi"};
  const SOURCE_STATUS = {selected:"Đang dùng", candidate:"Dự phòng", exhausted:"Đã hết ảnh", dropped:"Bỏ · hiệu suất thấp",
    failed:"Lỗi tải", rejected:"Loại khi kiểm tra"};
  const ITEM_STATUS = {review:"Chờ duyệt", accepted:"Đã nhận", rejected:"Đã loại"};
  const FORMATS = ["COCO", "YOLO", "CSV", "ImageFolder"];
  const cache = {};

  let dataset = null, runs = [], run = null, tab = "progress", creating = false, loading = false;
  let events = [], seen = new Set(), stream = null, showDetail = false, timelineFrame = 0, refreshTimer = 0;
  let pollTimer = 0, fetchedAt = 0;
  // What the agent is doing, read from its event kinds (shown as a step strip above the tabs).
  const STAGES = [["Hiểu yêu cầu", ["run.started", "discovery.terms"]],
    ["Tìm & kiểm tra nguồn", ["discovery.reference", "discovery.search", "discovery.inspect"]],
    ["Tải thử ảnh", ["discovery.probe", "discovery.ranked"]],
    ["Thu thập & gán nhãn", ["plan", "source.selected", "batch", "source.exhausted", "source.dropped", "source.failed", "replan", "coverage.done", "sources.exhausted", "budget.time", "budget.downloads"]],
    ["Xuất phiên bản", ["version.created", "run.finished"]]];
  let queue = [], queueFilter = "review", current = null, draft = [], selected = -1, drawing = false;
  let newLabel = "", classLabel = "", busy = false, queueDone = false;

  async function api(path, options = {}) {
    const response = await fetch(path, {cache:"no-store", ...options,
      headers: options.body ? {"Content-Type":"application/json"} : undefined});
    const data = (response.headers.get("content-type") || "").includes("json") ? await response.json() : null;
    if (!response.ok) throw new Error(typeof data?.detail === "string" ? data.detail : `Máy chủ trả lỗi ${response.status}.`);
    return data;
  }
  const post = (path, body) => api(path, {method:"POST", body:JSON.stringify(body ?? {})});
  const runPath = (suffix = "") => `/api/runs/${encodeURIComponent(run.id)}${suffix}`;
  const imageUrl = item => runPath(`/items/${item.id}/image`);
  const clock = ts => new Date(ts).toLocaleTimeString("vi-VN", {hour:"2-digit", minute:"2-digit", second:"2-digit"});
  const minutes = seconds => seconds >= 60 ? `${Math.floor(seconds / 60)} phút ${Math.round(seconds % 60)} giây` : `${Math.round(seconds || 0)} giây`;
  const isDetection = () => run?.spec.task_type === "object_detection";

  // ── Runs of the open dataset (also used by the overview card) ──────────────────────────
  async function sync(ds, force = false) {
    if (!ds || ds.id === "traffic") return;
    const entry = cache[ds.id] ||= {runs:null, at:0};
    if (entry.loading || (!force && Date.now() - entry.at < 5000)) return;
    entry.loading = true;
    try {
      const rows = await api("/api/runs?requirement_id=" + encodeURIComponent(ds.id));
      if (rows[0]) {
        const latest = await api(`/api/runs/${encodeURIComponent(rows[0].id)}`);
        rows[0] = {...rows[0], coverage:latest.coverage, target:latest.spec.target_images};
      }
      const changed = JSON.stringify(rows) !== JSON.stringify(entry.runs);
      entry.runs = rows;
      entry.at = Date.now();
      if (changed) window.dispatchEvent(new Event("agent-runs-changed"));
    } catch {
      // The overview falls back to the manual flow when the run list is unavailable.
    } finally {
      entry.loading = false;
    }
  }
  const summary = id => cache[id]?.runs ? (cache[id].runs[0] || null) : undefined;
  const hasRun = id => Boolean(cache[id]?.runs?.length);

  function mount(ds, options = {}) {
    if (options.tab) tab = options.tab;
    if (dataset?.id !== ds.id) {
      dataset = ds;
      run = null;
      runs = [];
      creating = false;
      closeStream();
      loadRuns(options.run);
    } else if (options.run && options.run !== run?.id) {
      openRun(options.run);
    } else {
      draw();
      if (tab === "review" && run && !queue.length) loadQueue();
    }
    return root;
  }

  async function loadRuns(wanted) {
    loading = true;
    draw();
    try {
      runs = await api("/api/runs?requirement_id=" + encodeURIComponent(dataset.id));
      (cache[dataset.id] ||= {}).runs = runs;
      loading = false;
      const id = wanted || runs[0]?.id;
      if (id) await openRun(id);
      else { creating = true; draw(); }
    } catch (error) {
      loading = false;
      root.innerHTML = `<div class="panel empty"><h2>Không tải được lượt chạy</h2><p class="muted">${esc(error.message)}</p></div>`;
    }
  }

  async function openRun(id) {
    closeStream();
    events = [];
    seen = new Set();
    queue = [];
    current = null;
    queueDone = false;
    creating = false;
    try {
      run = await api(`/api/runs/${encodeURIComponent(id)}`);
    } catch (error) {
      say(error.message);
      return;
    }
    newLabel = run.spec.classes[0];
    fetchedAt = Date.now();
    draw();
    openStream();
    if (tab === "review") loadQueue();
  }

  // ── Live events ─────────────────────────────────────────────────────────────────────────
  function closeStream() {
    stream?.close();
    stream = null;
    clearInterval(pollTimer);
    pollTimer = 0;
  }
  async function poll() {
    if (!run || !root.isConnected) return;
    const id = run.id;
    const after = events.length ? events[events.length - 1].id : 0;
    try {
      const rows = await api(runPath(`/events?after=${after}&limit=500`));
      if (run?.id !== id) return;
      if (rows.filter(addEvent).length) scheduleTimeline();
    } catch {
      return;
    }
    refresh();
  }
  function addEvent(event) {
    if (seen.has(event.id)) return false;
    seen.add(event.id);
    events.push(event);
    if (events.length > 1 && events[events.length - 2].id > event.id) events.sort((a, b) => a.id - b.id);
    return true;
  }
  function openStream() {
    const id = run.id;
    if (FINAL.includes(run.status) || run.status === "paused") {
      api(runPath("/events?limit=2000")).then(rows => {
        if (run?.id !== id) return;
        rows.forEach(addEvent);
        scheduleTimeline();
      }).catch(() => {});
      return;
    }
    // SSE gives instant updates; polling keeps the screen live when a proxy buffers the stream.
    pollTimer = setInterval(poll, 4000);
    stream = new EventSource(runPath("/stream"));
    stream.onmessage = message => {
      if (run?.id !== id) return;
      const event = JSON.parse(message.data);
      if (!addEvent(event)) return;
      scheduleTimeline();
      scheduleRefresh();
    };
  }
  function scheduleTimeline() {
    cancelAnimationFrame(timelineFrame);
    timelineFrame = requestAnimationFrame(() => {
      const box = root.querySelector("[data-part=timeline]");
      if (box) box.innerHTML = timelineHtml();
      const strip = root.querySelector("[data-part=stages]");
      if (strip) strip.innerHTML = stagesHtml();
      if (run && !run.sources.length) drawSources();
    });
  }
  function scheduleRefresh(delay = 900) {
    clearTimeout(refreshTimer);
    refreshTimer = setTimeout(refresh, delay);
  }
  async function refresh() {
    if (!run) return;
    const id = run.id;
    let fresh;
    try { fresh = await api(runPath()); } catch { return; }
    if (run?.id !== id) return;
    const statusChanged = fresh.status !== run.status;
    run = fresh;
    fetchedAt = Date.now();
    const row = runs.find(item => item.id === run.id);
    if (row) row.status = run.status;
    drawHead();
    if (tab === "progress") drawSources();
    if (tab === "versions") drawBody();
    if (statusChanged) {
      const entry = cache[dataset.id];
      if (entry) entry.at = 0;
      sync(dataset, true);
      if (FINAL.includes(run.status) || run.status === "paused") closeStream();
      else if (!stream) openStream();
    }
  }

  // ── Rendering ───────────────────────────────────────────────────────────────────────────
  function draw() {
    if (!dataset) return;
    if (loading) { root.innerHTML = '<p role="status" class="muted">Đang tải lượt chạy của agent…</p>'; return; }
    if (creating || !run) { root.innerHTML = createHtml(); return; }
    root.innerHTML = `<div data-part="head"></div>
      <section class="panel agent-stages" aria-label="Giai đoạn của agent" data-part="stages"></section>
      <div class="agent-summary" data-part="summary"></div>
      <div class="agent-tabs" role="tablist" data-part="tabs"></div>
      <div data-part="body"></div>`;
    drawHead();
    root.querySelector("[data-part=stages]").innerHTML = stagesHtml();
    drawBody();
  }

  function stageIndex() {
    for (let i = events.length - 1; i >= 0; i -= 1) {
      const found = STAGES.findIndex(([, kinds]) => kinds.includes(events[i].kind));
      if (found >= 0) return found;
    }
    return 0;
  }
  function stagesHtml() {
    if (!run) return "";
    const done = run.status === "completed";
    const current = done ? STAGES.length : stageIndex();
    const latest = [...events].reverse().find(e => e.kind !== "discovery.inspect") || events[events.length - 1];
    const steps = STAGES.map(([label], i) => `<li class="${i < current ? "done" : i === current ? "current" : ""}">
      <span class="agent-step-dot">${i < current ? "✓" : i + 1}</span>${label}</li>`).join("");
    const activity = ACTIVE.includes(run.status) && latest ? `<p class="agent-activity"><span class="agent-pulse" aria-hidden="true"></span>${esc(latest.message)}</p>` : "";
    return `<ol class="agent-steps">${steps}</ol>${activity}`;
  }
  function liveElapsed() {
    return run.elapsed + (ACTIVE.includes(run.status) && fetchedAt ? (Date.now() - fetchedAt) / 1000 : 0);
  }

  function createHtml() {
    const fmt = FORMATS.includes(dataset.format) ? dataset.format : "COCO";
    const check = (name, label, hint, on = true) => `<label class="agent-check"><input type="checkbox" name="${name}"${on ? " checked" : ""}>
      <span><strong>${label}</strong><small>${hint}</small></span></label>`;
    return `<div class="heading"><div><p class="phase-step">AGENT THU THẬP</p><h1>Chạy agent cho “${esc(dataset.name)}”</h1>
      <p class="subtitle">Agent tự tìm nguồn, kiểm chứng, tải ảnh, lọc, gán nhãn và xuất dataset. Bạn chỉ duyệt ảnh khi hai detector không đồng ý.</p></div>
      ${runs.length ? '<button class="button secondary" data-agent="cancel-create">Quay lại lượt trước</button>' : ""}</div>
      <form class="panel agent-form" data-agent-form>
        <div class="agent-form-grid">
          <label>Số ảnh mục tiêu<input type="number" name="target" min="10" max="100000" value="${esc(dataset.target || 100)}" required></label>
          <label>Định dạng xuất<select name="format">${FORMATS.map(f => `<option${f === fmt ? " selected" : ""}>${f}</option>`).join("")}</select></label>
          <label>Ngân sách thời gian (phút)<input type="number" name="minutes" min="1" max="1440" value="90" required></label>
          <label>Mức tự chủ<select name="autonomy"><option value="auto" selected>Tự chạy đến khi đủ ảnh</option><option value="ask">Hỏi tôi trước khi thu thập và khi hết nguồn</option></select></label>
        </div>
        <fieldset class="agent-sources"><legend>Nguồn được dùng</legend>
          ${check("use_reference", "COCO / Open Images", "Ảnh có nhãn đầy đủ (chỉ COCO train2017)")}
          ${check("use_registries", "Hugging Face + Kaggle", "Dataset công khai, kiểm tra schema và tên lớp")}
          ${check("use_web", "Ảnh web giấy phép mở", "Openverse, Wikimedia; agent tự gán nhãn")}
          ${check("auto_label", "Tự gán nhãn", "GDINO + OWLv2; ảnh bất đồng vào hàng đợi duyệt")}
        </fieldset>
        <p class="agent-error" data-agent-error role="alert" hidden></p>
        <div class="workflow-actions"><button class="button primary" type="submit">Chạy agent</button></div>
      </form>`;
  }

  function drawHead() {
    const head = root.querySelector("[data-part=head]");
    if (!head || !run) return;
    const cov = run.coverage, status = run.status, target = run.spec.target_images;
    const controls = [];
    if (ACTIVE.includes(status)) controls.push('<button class="button secondary" data-agent="pause">Tạm dừng</button>',
      '<button class="button secondary" data-agent="stop">Dừng</button>');
    else controls.push(`<button class="button primary" data-agent="resume">${status === "completed" ? "Chạy tiếp" : "Tiếp tục"}</button>`);
    controls.push('<button class="button secondary" data-agent="new">Lượt mới</button>');
    const picker = runs.length > 1 ? `<label class="agent-picker">Lượt chạy<select data-agent-run>${runs.map(r =>
      `<option value="${esc(r.id)}"${r.id === run.id ? " selected" : ""}>${new Date(r.created_at).toLocaleString("vi-VN")} · ${esc(STATUS[r.status] || r.status)}</option>`).join("")}</select></label>` : "";
    const bars = run.spec.classes.map(name => {
      const row = cov.per_class[name] || {accepted:0, review:0, target:target};
      const ok = Math.min(100, 100 * row.accepted / Math.max(1, row.target));
      const wait = Math.min(100 - ok, 100 * row.review / Math.max(1, row.target));
      return `<div class="coverage-row"><span>${esc(name)}</span>
        <span class="track agent-track" role="meter" aria-label="${esc(name)}" aria-valuemin="0" aria-valuemax="${row.target}" aria-valuenow="${Math.min(row.accepted, row.target)}">
        <span style="width:${ok}%"></span><span class="pending" style="width:${wait}%"></span></span>
        <strong>${vn(row.accepted)} / ${vn(row.target)}${row.review ? ` <small>+${vn(row.review)} chờ duyệt</small>` : ""}</strong></div>`;
    }).join("");
    head.innerHTML = `<div class="heading"><div><p class="phase-step">AGENT THU THẬP</p><h1>${esc(run.name)}</h1>
      <p class="subtitle"><span class="agent-status s-${esc(status)}">${esc(STATUS[status] || status)}</span>
      ${run.config.output_format} · <span data-elapsed>${minutes(liveElapsed())}</span> · ${vn(run.downloads)} ảnh đã tải${run.replans ? ` · lập lại kế hoạch ${run.replans} lần` : ""}</p></div>
      <div class="workflow-actions">${picker}${controls.join("")}</div></div>
      ${run.error ? `<p class="agent-error" role="alert">${esc(run.error)}</p>` : ""}
      ${run.decisions.map(decisionHtml).join("")}`;
    root.querySelector("[data-part=summary]").innerHTML = `<div class="metrics"><div class="panel metric"><span>Ảnh đã nhận / mục tiêu</span><strong>${vn(cov.accepted)} / ${vn(target)}</strong></div>
      <button class="panel metric agent-metric" data-tab="review"><span>Chờ bạn duyệt</span><strong>${vn(cov.review)}</strong></button>
      <div class="panel metric"><span>Ảnh bị loại</span><strong>${vn(cov.rejected)}</strong></div></div>
      <section class="panel agent-coverage"><h2>Độ phủ theo lớp</h2><div class="coverage-list">${bars}</div>
      ${cov.dominant?.length ? `<p class="small muted">Nguồn chiếm quá ${Math.round(run.config.budget.max_share_per_source * 100)}%: ${cov.dominant.map(esc).join(", ")}</p>` : ""}</section>`;
    const tabs = root.querySelector("[data-part=tabs]");
    const entries = [["progress", "Tiến độ"], ["review", `Duyệt ảnh (${vn(cov.review)})`], ["versions", `Phiên bản (${run.versions.length})`]];
    tabs.innerHTML = entries.map(([id, label]) =>
      `<button role="tab" data-tab="${id}" aria-selected="${tab === id}">${label}</button>`).join("");
  }

  function decisionHtml(decision) {
    return `<section class="panel agent-decision" aria-label="Agent cần bạn quyết định">
      <p class="phase-step">AGENT ĐANG CHỜ BẠN</p><p class="agent-question">${esc(decision.question)}</p>
      <div class="workflow-actions">${decision.options.map((option, i) =>
        `<button class="button ${i ? "secondary" : "primary"}" data-decision="${esc(decision.id)}" data-answer="${esc(option.id)}">${esc(option.label)}</button>`).join("")}</div></section>`;
  }

  function drawBody() {
    const body = root.querySelector("[data-part=body]");
    if (!body) return;
    if (tab === "progress") {
      body.innerHTML = `<div class="agent-progress">
        <section class="panel agent-timeline"><div class="agent-section-head"><h2>Nhật ký agent</h2>
          <label class="agent-toggle"><input type="checkbox" data-detail${showDetail ? " checked" : ""}> Chi tiết kiểm tra nguồn</label></div>
          <ol data-part="timeline" aria-live="polite">${timelineHtml()}</ol></section>
        <section class="panel agent-sources-panel"><h2>Nguồn</h2><div data-part="sources"></div></section></div>`;
      drawSources();
    } else if (tab === "review") {
      body.innerHTML = reviewHtml();
    } else {
      body.innerHTML = versionsHtml();
    }
  }

  function tone(kind) {
    if (/failed|error/.test(kind)) return "bad";
    if (kind.startsWith("decision")) return "ask";
    if (["version.created", "coverage.done", "run.finished"].includes(kind)) return "good";
    if (kind === "batch") return "batch";
    if (kind.startsWith("discovery") || kind === "plan") return "plan";
    return "info";
  }
  function timelineHtml() {
    const shown = events.filter(e => showDetail || !["discovery.inspect", "discovery.probe"].includes(e.kind));
    if (!shown.length) return '<li class="agent-empty muted">Đang chờ sự kiện đầu tiên…</li>';
    return shown.slice(-300).reverse().map(e => `<li class="ev ev-${tone(e.kind)}"><time datetime="${esc(e.ts)}">${clock(e.ts)}</time>
      <span>${esc(e.message)}</span></li>`).join("");
  }

  function drawSources() {
    const box = root.querySelector("[data-part=sources]");
    if (!box || !run) return;
    const used = run.sources.filter(s => s.status !== "rejected");
    const rejected = run.sources.length - used.length;
    const rows = used.sort((a, b) => (b.accepted - a.accepted) || (b.score - a.score)).map(s => `<tr>
      <td><a href="${esc(s.url)}" target="_blank" rel="noopener">${esc(s.name)}</a><small>${esc(s.platform)} · ${esc(s.label_type || "")}${s.license ? " · " + esc(s.license) : ""}</small></td>
      <td>${Number(s.score || 0).toFixed(2)}</td><td><span class="src-status src-${esc(s.status)}">${esc(SOURCE_STATUS[s.status] || s.status)}</span></td>
      <td>${vn(s.fetched)}</td><td>${vn(s.accepted)}</td><td>${vn(s.rejected)}</td></tr>
      ${s.note ? `<tr class="src-note"><td colspan="6">${esc(s.note)}</td></tr>` : ""}`).join("");
    box.innerHTML = used.length ? `<div class="agent-table"><table><thead><tr><th>Nguồn</th><th>Điểm</th><th>Trạng thái</th><th>Tải</th><th>Nhận</th><th>Loại</th></tr></thead>
      <tbody>${rows}</tbody></table></div>${rejected ? `<p class="small muted">${rejected} nguồn bị loại khi kiểm tra schema/nhãn hoặc tải thử (xem “Chi tiết kiểm tra nguồn”).</p>` : ""}`
      : discoveryHtml();
  }

  function discoveryHtml() {
    const inspected = events.filter(e => e.kind === "discovery.inspect");
    const matched = inspected.filter(e => Object.keys(e.data?.source?.class_map || {}).length);
    if (!inspected.length) return '<p class="muted">Agent đang tìm nguồn trên COCO/Open Images, Hugging Face, Kaggle và ảnh web…</p>';
    return `<p>Đã kiểm tra <strong>${vn(inspected.length)}</strong> nguồn, <strong>${vn(matched.length)}</strong> có nhãn khớp lớp.</p>
      <p class="small muted">Bảng nguồn sẽ hiện sau khi agent tải thử ảnh và chấm điểm.</p>
      <ul class="agent-found">${matched.slice(-8).reverse().map(e => `<li>${esc(e.data.source.name)} <small>${esc(e.data.source.platform)} · ${esc(e.data.source.label_type)}</small></li>`).join("")}</ul>`;
  }

  // ── Review queue ────────────────────────────────────────────────────────────────────────
  async function loadQueue(more = false) {
    if (!run) return;
    const id = run.id;
    const order = queueFilter === "review" ? "disagreement" : "random";
    try {
      const rows = await api(runPath(`/items?status=${queueFilter}&order=${order}&limit=60&offset=${more ? queue.length : 0}`));
      if (run?.id !== id) return;
      queue = more ? queue.concat(rows.filter(r => !queue.some(q => q.id === r.id))) : rows;
      queueDone = rows.length < 60;
      if (!current || !queue.includes(current)) pick(queue[0] || null);
      if (tab === "review") drawBody();
    } catch (error) {
      say(error.message);
    }
  }
  function pick(item) {
    current = item;
    draft = item ? item.boxes.map(b => ({...b})) : [];
    selected = draft.length ? 0 : -1;
    classLabel = item?.class_label || item?.classes?.[0] || run?.spec.classes[0] || "";
  }
  function boxStyle(b) {
    return `left:${(b.x - b.w / 2) * 100}%;top:${(b.y - b.h / 2) * 100}%;width:${b.w * 100}%;height:${b.h * 100}%`;
  }
  function reviewHtml() {
    const filters = Object.entries(ITEM_STATUS).map(([id, label]) => `<option value="${id}"${id === queueFilter ? " selected" : ""}>${label}</option>`).join("");
    const thumbs = queue.map(item => `<button class="agent-thumb" data-item="${item.id}" aria-pressed="${item === current}">
      <img loading="lazy" src="${imageUrl(item)}" alt="Ảnh ${item.id}">
      ${item.disagreement != null && queueFilter === "review" ? `<span>bất đồng ${Math.round(item.disagreement * 100)}%</span>` : ""}</button>`).join("");
    const list = `<aside class="agent-queue"><label>Danh sách<select data-filter>${filters}</select></label>
      <p class="small muted">${queueFilter === "review" ? "Xếp theo độ bất đồng giữa hai detector, cao nhất trước." : "Lấy mẫu ngẫu nhiên để kiểm tra chéo."}</p>
      <div class="agent-thumbs">${thumbs || '<p class="muted">Không có ảnh.</p>'}</div>
      ${!queueDone && queue.length ? '<button class="button secondary" data-agent="more">Tải thêm</button>' : ""}</aside>`;
    if (!current) return `<div class="agent-review">${list}<section class="panel empty"><h2>${queueFilter === "review" ? "Không còn ảnh chờ duyệt" : "Không có ảnh"}</h2>
      <p class="muted">${queueFilter === "review" ? "Mọi ảnh đã được nhận hoặc loại. Bạn có thể xuất phiên bản mới ở tab Phiên bản." : ""}</p></section></div>`;
    const item = current, detail = item.detail || {};
    const boxes = draft.map((b, i) => `<button class="agent-box${i === selected ? " selected" : ""}" style="${boxStyle(b)}" data-box="${i}" aria-label="Khung ${esc(b.label)} ${i + 1}">
      <span>${esc(b.label)}${b.score != null ? " " + Math.round(b.score * 100) + "%" : ""}</span></button>`).join("");
    const options = name => run.spec.classes.map(c => `<option${c === name ? " selected" : ""}>${esc(c)}</option>`).join("");
    const boxList = draft.map((b, i) => `<li class="${i === selected ? "selected" : ""}"><button class="agent-link" data-box="${i}">#${i + 1}</button>
      <select data-box-label="${i}" aria-label="Lớp của khung ${i + 1}">${options(b.label)}</select>
      <button class="agent-link" data-remove="${i}" aria-label="Xóa khung ${i + 1}">Xóa</button></li>`).join("");
    const counts = detail.gdino != null ? `<p class="small">GDINO ${detail.gdino} khung · OWLv2 ${detail.owl} khung · khớp ${detail.agreed}</p>` : "";
    const canAccept = !isDetection() || draft.length > 0;
    return `<div class="agent-review">${list}
      <div class="agent-stage"><div class="agent-photo${drawing ? " drawing" : ""}" data-photo><img src="${imageUrl(item)}" alt="Ảnh ${item.id} từ ${esc(item.source_key)}" draggable="false">${boxes}</div>
      <p class="small muted">${drawing ? "Kéo trên ảnh để vẽ khung mới." : "Phím tắt: A nhận · R loại · D vẽ khung · Delete xóa khung · ↑/↓ chuyển ảnh"}</p></div>
      <section class="panel inspector agent-inspector"><h2>Ảnh #${item.id}</h2>
        <p class="model-name">${esc(ITEM_STATUS[item.status] || item.status)} · ${esc(item.label_method)}</p>
        ${item.reason ? `<p class="small">${esc(item.reason)}</p>` : ""}${counts}
        ${detail.relevance?.reason ? `<p class="small muted">${esc(detail.relevance.reason)}</p>` : ""}
        <p class="small muted">${esc(item.source_key)}${item.license ? " · " + esc(item.license) : ""}${item.origin_url ? ` · <a href="${esc(item.origin_url)}" target="_blank" rel="noopener">gốc</a>` : ""}</p>
        ${isDetection() ? `<h3>Khung (${draft.length})</h3><ol class="agent-boxes">${boxList || '<li class="muted">Không có khung.</li>'}</ol>
          <div class="agent-draw"><select data-new-label aria-label="Lớp cho khung mới">${options(newLabel)}</select>
          <button class="button secondary" data-agent="draw" aria-pressed="${drawing}">${drawing ? "Đang vẽ…" : "Vẽ khung"}</button></div>`
          : `<label>Lớp của ảnh<select data-class-label>${options(classLabel)}</select></label>`}
        <button class="button primary" data-agent="accept"${canAccept ? "" : " disabled"}>Nhận ảnh</button>
        <button class="button secondary" data-agent="reject">Loại ảnh</button>
        ${canAccept ? "" : '<p class="small muted">Ảnh không có vật thể nào thì hãy loại.</p>'}
      </section></div>`;
  }

  async function review(action) {
    if (!current || busy) return;
    if (action === "accept" && isDetection() && !draft.length) return;
    busy = true;
    const item = current;
    const body = action === "reject" ? {action} : {action,
      boxes: isDetection() ? draft.map(({label, x, y, w, h, score}) => ({label, x, y, w, h, ...(score != null ? {score} : {})})) : [],
      class_label: classLabel || null};
    try {
      const saved = await post(runPath(`/items/${item.id}`), body);
      const index = queue.indexOf(item);
      if (saved.status === queueFilter) queue[index] = saved;
      else queue.splice(index, 1);
      pick(saved.status === queueFilter ? queue[index + 1] || saved : queue[index] || queue[index - 1] || null);
      drawing = false;
      drawBody();
      root.querySelector('.agent-thumb[aria-pressed="true"]')?.scrollIntoView({block:"nearest"});
      scheduleRefresh(300);
      if (queue.length < 10 && !queueDone) loadQueue(true);
    } catch (error) {
      say(error.message);
    } finally {
      busy = false;
    }
  }

  // ── Versions ────────────────────────────────────────────────────────────────────────────
  function versionsHtml() {
    const canExport = FINAL.includes(run.status) || run.status === "paused";
    const trainable = isDetection();
    const rows = [...run.versions].reverse().map(v => {
      const c = v.counts || {};
      const splits = c.splits ? `${vn(c.splits.train)} / ${vn(c.splits.val)} / ${vn(c.splits.test)}` : "";
      const labTarget = trainable && ["COCO", "YOLO"].includes(v.format);
      return `<tr><th scope="row">v${v.version}</th><td>${esc(v.format)}</td><td>${vn(c.images)}</td><td>${splits}</td><td>${vn(c.boxes)}</td>
        <td>${new Date(v.created_at).toLocaleString("vi-VN")}</td>
        <td class="agent-actions"><a class="button secondary" href="${runPath(`/versions/${v.version}/download`)}" download>Tải .zip</a>
        ${labTarget ? `<button class="button secondary" data-lab="${v.version}">Huấn luyện trong Lab</button>` : ""}</td></tr>`;
    }).join("");
    return `<section class="panel agent-versions"><div class="agent-section-head"><h2>Phiên bản dataset</h2>
      <button class="button primary" data-agent="export"${canExport ? "" : " disabled"}>Xuất phiên bản mới</button></div>
      ${canExport ? "" : '<p class="small muted">Tạm dừng hoặc chờ lượt chạy kết thúc để xuất phiên bản (agent tự xuất v1 khi xong).</p>'}
      ${rows ? `<div class="agent-table"><table><thead><tr><th>Bản</th><th>Định dạng</th><th>Ảnh</th><th>Train / Val / Test</th><th>Khung</th><th>Tạo lúc</th><th></th></tr></thead><tbody>${rows}</tbody></table></div>`
        : '<p class="muted">Chưa có phiên bản nào.</p>'}
      <p class="small muted">Mỗi phiên bản có manifest.json ghi nguồn, giấy phép và cách gán nhãn của từng ảnh. Chia 70/15/15 theo nhóm nguồn + pHash để ảnh gần giống không nằm ở cả train và test.</p></section>`;
  }

  // ── Events ──────────────────────────────────────────────────────────────────────────────
  async function control(action) {
    try {
      await post(runPath("/" + action));
      say({pause:"Agent sẽ tạm dừng sau lô hiện tại.", stop:"Agent sẽ dừng và chốt dataset.", resume:"Agent tiếp tục chạy."}[action]);
      if (action === "resume") { run.status = "running"; closeStream(); openStream(); }
      scheduleRefresh(400);
    } catch (error) {
      say(error.message);
    }
  }

  root.addEventListener("submit", async event => {
    const form = event.target.closest("[data-agent-form]");
    if (!form) return;
    event.preventDefault();
    const data = new FormData(form);
    const config = {autonomy:data.get("autonomy"), output_format:data.get("format"), target_images:Number(data.get("target")),
      use_reference:data.has("use_reference"), use_registries:data.has("use_registries"), use_web:data.has("use_web"),
      auto_label:data.has("auto_label"), budget:{max_minutes:Number(data.get("minutes"))}};
    const error = form.querySelector("[data-agent-error]");
    if (!config.use_reference && !config.use_registries && !config.use_web) {
      error.textContent = "Chọn ít nhất một loại nguồn.";
      error.hidden = false;
      return;
    }
    const button = form.querySelector("[type=submit]");
    button.disabled = true;
    try {
      const created = await post("/api/runs", {requirement_id:dataset.id, config});
      runs = [created, ...runs];
      tab = "progress";
      sync(dataset, true);
      await openRun(created.id);
    } catch (err) {
      error.textContent = err.message;
      error.hidden = false;
      button.disabled = false;
    }
  });

  root.addEventListener("click", async event => {
    const target = event.target.closest("button, a");
    if (!target || !root.contains(target)) return;
    const d = target.dataset;
    if (d.tab) {
      tab = d.tab;
      drawHead();
      drawBody();
      if (tab === "review" && !queue.length) loadQueue();
    } else if (d.decision) {
      target.disabled = true;
      try {
        await post(runPath(`/decisions/${encodeURIComponent(d.decision)}`), {answer:d.answer});
        run.decisions = run.decisions.filter(x => x.id !== d.decision);
        drawHead();
        scheduleRefresh(400);
      } catch (error) { say(error.message); target.disabled = false; }
    } else if (d.item) {
      pick(queue.find(item => item.id === Number(d.item)) || null);
      drawing = false;
      drawBody();
    } else if (d.remove !== undefined) {
      draft.splice(Number(d.remove), 1);
      selected = Math.min(selected, draft.length - 1);
      drawBody();
    } else if (d.box !== undefined && !drawing) {
      selected = Number(d.box);
      drawBody();
    } else if (d.lab) {
      window.dispatchEvent(new CustomEvent("lab-use-agent-version", {detail:{run_id:run.id, version:Number(d.lab), name:run.name}}));
      location.hash = "lab";
    } else if (d.agent === "draw") {
      drawing = !drawing;
      drawBody();
    } else if (d.agent === "accept" || d.agent === "reject") {
      review(d.agent);
    } else if (d.agent === "more") {
      loadQueue(true);
    } else if (d.agent === "new") {
      creating = true;
      closeStream();
      draw();
    } else if (d.agent === "cancel-create") {
      openRun(runs[0].id);
    } else if (d.agent === "export") {
      target.disabled = true;
      try {
        const result = await post(runPath("/versions"));
        say(`Đã xuất phiên bản v${result.version}.`);
        await refresh();
        drawBody();
      } catch (error) { say(error.message); target.disabled = false; }
    } else if (["pause", "stop", "resume"].includes(d.agent)) {
      control(d.agent);
    }
  });

  root.addEventListener("change", event => {
    const t = event.target;
    if (t.matches("[data-agent-run]")) openRun(t.value);
    else if (t.matches("[data-detail]")) { showDetail = t.checked; scheduleTimeline(); }
    else if (t.matches("[data-filter]")) { queueFilter = t.value; queue = []; current = null; queueDone = false; loadQueue(); }
    else if (t.matches("[data-box-label]")) draft[Number(t.dataset.boxLabel)].label = t.value;
    else if (t.matches("[data-new-label]")) newLabel = t.value;
    else if (t.matches("[data-class-label]")) classLabel = t.value;
  });

  root.addEventListener("pointerdown", event => {
    const photo = event.target.closest("[data-photo]");
    if (!photo || !drawing || event.button !== 0) return;
    event.preventDefault();
    const rect = photo.getBoundingClientRect();
    const at = e => ({x:clamp((e.clientX - rect.left) / rect.width), y:clamp((e.clientY - rect.top) / rect.height)});
    const start = at(event);
    let end = start;
    const ghost = document.createElement("div");
    ghost.className = "agent-box ghost";
    photo.append(ghost);
    const move = e => {
      end = at(e);
      Object.assign(ghost.style, {left:Math.min(start.x, end.x) * 100 + "%", top:Math.min(start.y, end.y) * 100 + "%",
        width:Math.abs(end.x - start.x) * 100 + "%", height:Math.abs(end.y - start.y) * 100 + "%"});
    };
    const up = () => {
      photo.removeEventListener("pointermove", move);
      const w = Math.abs(end.x - start.x), h = Math.abs(end.y - start.y);
      if (w > 0.01 && h > 0.01) {
        draft.push({label:newLabel || run.spec.classes[0], x:(start.x + end.x) / 2, y:(start.y + end.y) / 2, w, h});
        selected = draft.length - 1;
      }
      drawing = false;
      drawBody();
    };
    photo.setPointerCapture(event.pointerId);
    photo.addEventListener("pointermove", move);
    photo.addEventListener("pointerup", up, {once:true});
  });

  document.addEventListener("keydown", event => {
    if (!root.isConnected || tab !== "review" || !current || event.ctrlKey || event.metaKey || event.altKey) return;
    if (event.target.closest("input, select, textarea")) return;
    const key = event.key.toLowerCase();
    const step = offset => {
      const next = queue[queue.indexOf(current) + offset];
      if (next) { pick(next); drawing = false; drawBody(); root.querySelector('.agent-thumb[aria-pressed="true"]')?.scrollIntoView({block:"nearest"}); }
    };
    if (key === "a") review("accept");
    else if (key === "r") review("reject");
    else if (key === "d" && isDetection()) { drawing = !drawing; drawBody(); }
    else if ((key === "delete" || key === "backspace") && selected >= 0) { draft.splice(selected, 1); selected = Math.min(selected, draft.length - 1); drawBody(); }
    else if (key === "arrowdown" || key === "j") step(1);
    else if (key === "arrowup" || key === "k") step(-1);
    else return;
    event.preventDefault();
  });

  window.addEventListener("hashchange", () => {
    if (location.hash !== "#agent" && location.hash !== "#review") closeStream();
    else if (run && !stream && !FINAL.includes(run.status) && run.status !== "paused") openStream();
  });

  setInterval(() => {
    const clockEl = root.isConnected && run && ACTIVE.includes(run.status) && root.querySelector("[data-elapsed]");
    if (clockEl) clockEl.textContent = minutes(liveElapsed());
  }, 1000);

  window.agentRun = {mount, sync, summary, hasRun, statusLabel: status => STATUS[status] || status};
})();
