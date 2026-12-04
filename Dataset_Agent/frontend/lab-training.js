(() => {
  const defaults = {epochs:20, batch_size:2, learning_rate:0.0025, seed:2017,
    label_source:"grounding_dino", teacher_threshold:0.35};
  const number = new Intl.NumberFormat("vi-VN", {maximumFractionDigits:3});
  const fmt = value => number.format(value);
  const pct = value => fmt(value * 100) + "%";
  const esc = value => String(value ?? "").replace(/[&<>"']/g,
    char => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[char]));
  const sources = {grounding_dino:"Nhãn tự động · Grounding DINO", coco:"Nhãn gốc · COCO", agent:"Dataset do agent tạo"};
  let agentVersions = null;
  const versionKey = item => `${item.run_id}:${item.version}`;
  // Exported agent versions the Lab can train on: detection, COCO or YOLO (the server checks the class).
  async function loadAgentVersions() {
    try {
      const response = await fetch("/api/runs/versions", {cache:"no-store"});
      const rows = response.ok ? await response.json() : [];
      agentVersions = rows.filter(item => item.task_type === "object_detection" && ["COCO","YOLO"].includes(item.format));
    } catch {
      agentVersions = [];
    }
    return agentVersions;
  }
  const stages = {queued:"Đang xếp lượt", labeling:"Đang tạo nhãn tự động", loading:"Đang tải Faster R-CNN",
    training:"Đang huấn luyện", validating:"Đang chấm validation", testing:"Đang chấm test"};

  function setup(experiment, reference, starting) {
    const settings = {...defaults, ...experiment.training};
    const field = (name, label, min, max, step) =>
      `<label>${label}<input type="number" data-train="${name}" min="${min}" max="${max}" step="${step}" value="${esc(settings[name])}" required></label>`;
    const agent = settings.label_source === "agent";
    const versions = agentVersions || [];
    const chosen = versions.some(item => versionKey(item) === settings.agent_version_key)
      ? settings.agent_version_key : versions[0] && versionKey(versions[0]);
    const agentField = !agent ? "" : `<label>Phiên bản dataset<select data-train="agent_version_key" required>${agentVersions === null
      ? '<option value="">Đang tải…</option>' : versions.length ? versions.map(item => `<option value="${esc(versionKey(item))}"${versionKey(item) === chosen ? " selected" : ""}>${esc(item.run_name)} · v${item.version} · ${esc(item.format)} · ${fmt(item.counts?.images ?? 0)} ảnh</option>`).join("")
      : '<option value="">Chưa có phiên bản COCO/YOLO nào</option>'}</select></label>`;
    const coco = reference ? "COCO 2017 val · " + fmt(reference.images) + " ảnh" : "Chưa thấy tập COCO";
    return `<div class="field-grid">
      <label>Tập ảnh<input value="${agent ? "Train: dataset agent · Val/Test: " + coco : coco}" readonly></label>
      <label>Nguồn nhãn train<select data-train="label_source">${Object.entries(sources).map(([key,label]) =>
        `<option value="${key}"${settings.label_source === key ? " selected" : ""}>${label}</option>`).join("")}</select></label>
      ${field("epochs","Số epoch",1,100,1)}
      ${field("batch_size","Batch size",1,4,1)}
      ${field("learning_rate","Learning rate",0.00001,0.05,"any")}
      ${field("seed","Seed chia tập",0,2147483647,1)}
      ${settings.label_source === "grounding_dino" ? field("teacher_threshold","Ngưỡng Grounding DINO",0,1,"any") : ""}
      ${agentField}
      </div>
      <p class="note">${agent ? "Train dùng toàn bộ ảnh của phiên bản (lớp xe máy). Validation và test là phần 15% + 15% của COCO 2017 val với nhãn gốc; agent chỉ lấy ảnh từ COCO train2017 nên không trùng ảnh."
        : "Chia ảnh khoảng 70% train, 15% validation, 15% test. Validation và test dùng nhãn COCO gốc."}</p>
      <p id="lab-validation" role="alert" hidden></p>
      <div class="actions"><button type="button" class="action primary" data-train-run${!reference || starting || (agent && !chosen) ? " disabled" : ""}>Bắt đầu huấn luyện</button></div>`;
  }

  function results(run) {
    const job = run.job;
    const config = job?.config || defaults;
    const history = job?.history || [];
    const split = job?.split;
    const origin = config.label_source === "agent" ? `${esc(sources.agent)} ${esc(config.agent_run_id)} v${esc(config.agent_version)}` : esc(sources[config.label_source]);
    const details = `${origin} · ${config.epochs} epoch · Batch ${config.batch_size} · LR ${esc(config.learning_rate)} · Seed ${config.seed}`;
    const status = !job || job.status === "running"
      ? `<p role="status">${stages[job?.stage] || "Đang tải tiến độ"}${job?.epoch ? ` · Epoch ${job.epoch}/${config.epochs}` : ""}${["training","labeling"].includes(job?.stage) ? ` · ${job.completed}/${job.total} ${job.stage === "labeling" ? "ảnh" : "batch"}` : ""}</p>
        <progress class="train-progress" aria-label="Số epoch hoàn tất" max="${config.epochs}" value="${history.length}"></progress>`
      : job.status === "completed" ? ""
        : `<p role="alert">${esc(job.error || "Lượt huấn luyện bị gián đoạn khi máy chủ khởi động lại.")}</p>`;
    const score = job?.results?.test;
    const report = score ? `<section class="train-final">
      <h3>Kết quả trên tập test</h3>
      <p class="note">Checkpoint epoch ${job.results.best_epoch} · Chọn theo AP50–95 trên validation · ${fmt(job.results.seconds / 60)} phút</p>
      <div class="train-metrics">${[["AP50–95",score.ap],["AP50",score.ap50],["AP75",score.ap75],["AR100",score.ar100]].map(([name,value]) =>
        `<div><span>${name}</span><strong>${pct(value)}</strong></div>`).join("")}</div>
      <div class="actions"><a class="action soft" href="/api/lab/training-runs/${encodeURIComponent(run.serverId)}/checkpoint" download>Tải checkpoint (.pt)</a></div>
      </section>` : "";
    const chart = history.length ? `<section class="train-chart">
      <h3>Loss theo epoch</h3>
      <p class="train-legend"><span data-loss-series="train_loss">Train loss</span><span data-loss-series="val_loss">Validation loss</span></p>
      <canvas data-loss-chart role="img" aria-label="Biểu đồ train loss và validation loss theo epoch"></canvas>
      <details data-epoch-detail><summary>Số liệu từng epoch</summary>
      <table aria-label="Chỉ số từng epoch"><thead><tr><th>Epoch</th><th>Train loss</th><th>Val loss</th><th>Val AP50–95</th><th>Val AP50</th></tr></thead>
      <tbody>${history.map(row => `<tr><th scope="row">${row.epoch}</th><td>${fmt(row.train_loss)}</td><td>${fmt(row.val_loss)}</td><td>${pct(row.val_ap)}</td><td>${pct(row.val_ap50)}</td></tr>`).join("")}</tbody></table></details>
      </section>` : "";
    return `<h3>Huấn luyện Faster R-CNN</h3><p class="note">${details}</p>
      ${split ? `<p class="note">${split.train} train · ${split.val} validation · ${split.test} test · ${fmt(job.train_boxes)} box train · ${esc(job.gpu)}</p>` : ""}
      ${status}${report}${chart}`;
  }

  function draw(root, history) {
    const canvas = root.querySelector("[data-loss-chart]");
    if (!canvas || !history?.length) return;
    const width = canvas.clientWidth;
    if (!width) return;
    const height = 200;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    const ctx = canvas.getContext("2d");
    ctx.scale(ratio, ratio);
    const chartStyle = getComputedStyle(canvas);
    const grid = chartStyle.borderTopColor;
    const ink = chartStyle.color;
    const left = 48;
    const right = width - 16;
    const bottom = height - 28;
    const top = 12;
    const ceiling = Math.max(0.1, ...history.flatMap(row => [row.train_loss, row.val_loss])) * 1.08;
    const x = index => history.length === 1 ? (left + right) / 2 : left + index * (right - left) / (history.length - 1);
    const y = value => bottom - (bottom - top) * value / ceiling;
    ctx.font = "11px system-ui";
    ctx.lineWidth = 1;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let tick = 0; tick <= 4; tick += 1) {
      const value = ceiling * tick / 4;
      ctx.strokeStyle = grid;
      ctx.beginPath();
      ctx.moveTo(left, y(value));
      ctx.lineTo(right, y(value));
      ctx.stroke();
      ctx.fillStyle = ink;
      ctx.fillText(fmt(value), left - 6, y(value));
    }
    ctx.textAlign = "center";
    const frequency = Math.max(1, Math.ceil(history.length / Math.max(2, Math.floor((right - left) / 40))));
    history.forEach((row, index) => {
      if (index % frequency === 0) ctx.fillText(String(row.epoch), x(index), bottom + 10);
    });
    ctx.fillText("Epoch", (left + right) / 2, height - 5);
    const series = [["train_loss", []], ["val_loss", [5, 4]]];
    for (const [key, dash] of series) {
      const label = root.querySelector(`[data-loss-series="${key}"]`);
      const color = getComputedStyle(label).color;
      ctx.setLineDash(dash);
      ctx.strokeStyle = ctx.fillStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      history.forEach((row, index) => {
        if (index) ctx.lineTo(x(index), y(row[key]));
        else ctx.moveTo(x(index), y(row[key]));
      });
      ctx.stroke();
      ctx.setLineDash([]);
      history.forEach((row, index) => {
        ctx.beginPath();
        ctx.arc(x(index), y(row[key]), 2.7, 0, 2 * Math.PI);
        ctx.fill();
      });
    }
  }

  window.labTraining = {setup, results, draw, defaults, sources, loadAgentVersions, versionKey};
})();
