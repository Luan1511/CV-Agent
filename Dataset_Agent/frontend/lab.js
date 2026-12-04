(() => {
  const root = document.getElementById("lab-template").content.firstElementChild.cloneNode(true);
  const by = id => root.querySelector("#" + id);
  const training = window.labTraining;
  const shape = {
    training: {
      title: "Huấn luyện Faster R-CNN",
      desc: "Faster R-CNN · ResNet-50 + FPN · Lớp xe máy"
    },
    detection: {
      title: "So sánh model sinh bbox", desc: "Ảnh xe máy đã qua lọc · OWLv2 và Grounding DINO",
      models: ["OWLv2", "Grounding DINO"], counts: [47, 51], time: [0.31, 0.43],
      metric: "BBox đề xuất", withRef: true
    },
    filtering: {
      title: "So sánh bộ lọc ảnh", desc: "Ảnh thô · SigLIP và NVIDIA NIM",
      models: ["SigLIP", "NVIDIA NIM"], counts: [34, 37], time: [0.08, 1.44],
      metric: "Ảnh giữ lại", withRef: true
    },
    reviewing: {
      title: "So sánh cách chọn ảnh để duyệt", desc: "So sánh duyệt ngẫu nhiên và ưu tiên ảnh khó",
      models: ["Duyệt ngẫu nhiên", "Ưu tiên ảnh khó"], counts: [12, 12], time: [null, null],
      metric: "Ảnh chọn để duyệt", withRef: false
    }
  };
  const experiments = Object.keys(shape).map(kind => ({
    id: kind, kind, title: shape[kind].title,
    dataset: kind === "reviewing" ? "proposal" : kind === "filtering" ? "raw" : "unlabeled",
    reference: "none", prompt: "motorcycle", scores: ["0.30", "0.35"], runs: []
  }));
  let current = experiments.find(exp => exp.id === "detection");
  let view = "setup";
  let currentRun = null;
  let cocoReference = null;
  const cocoId = "coco2017-motorcycle";
  const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
  const samples = {unlabeled:"Xe máy · 48 ảnh thiếu bbox", raw:"Xe máy · 48 ảnh thô", proposal:"Xe máy · 48 ảnh đã có khung"};
  const selected = (a,b) => a === b ? " selected" : "";
  const number = new Intl.NumberFormat("vi-VN", {maximumFractionDigits:2});
  const storageKey = "cv-agent-lab-v1";
  function remember() {
    const state = {version:1, experiments, active:current.id, view, run:currentRun?.number ?? null, serverRun:currentRun?.serverId || null};
    try {
      localStorage.setItem(storageKey, JSON.stringify(state));
    } catch {
      // The Lab remains usable when browser storage is unavailable.
    }
  }
  function restore(state) {
    if (state?.version !== 1 || !Array.isArray(state.experiments) || !state.experiments.length) return;
    if (!state.experiments.every(exp => typeof exp.id === "string" && Object.hasOwn(shape,exp.kind)
      && Array.isArray(exp.runs) && Array.isArray(exp.scores))) return;
    const starter = experiments.find(exp => exp.id === "training");
    const saved = state.experiments.some(exp => exp.id === "training")
      ? state.experiments : [starter, ...state.experiments];
    experiments.splice(0,experiments.length,...saved);
    current = experiments.find(exp => exp.id === state.active) || experiments[0];
    view = ["setup","runs","results"].includes(state.view) ? state.view : "setup";
    currentRun = current.runs.find(run => state.serverRun ? run.serverId === state.serverRun : run.number === state.run) || null;
    render();
  }
  let starting = false;
  let pollTimer;
  const percent = value => number.format(value * 100) + "%";

  function runLabel(run) {
    return run.kind === "training" ? "Faster R-CNN" : run.serverId ? "COCO 2017 val" : "Mô phỏng";
  }

  async function loadTrainingRuns() {
    const experiment = experiments.find(exp => exp.id === "training");
    try {
      const response = await fetch("/api/lab/training-runs", {cache:"no-store"});
      if (!response.ok) return;
      const {runs: jobs} = await response.json();
      const selectedId = currentRun?.serverId;
      experiment.runs = [...jobs].reverse().map((job,index) => ({
        number:index + 1, serverId:job.id, kind:"training", job
      }));
      if (current === experiment && view !== "setup") {
        currentRun = experiment.runs.find(run => run.serverId === selectedId) || experiment.runs.at(-1) || null;
        render();
        remember();
      }
    } catch {
      // Keep the last visible history if the server is unreachable.
    }
  }

  function cocoResults(run) {
    const job = run.job;
    if (!job || job.status === "running") {
      const stage = {queued:"Đang xếp lượt", loading:"Đang tải model", evaluating:"Đang xử lý ảnh"}[job?.stage];
      return `<h3>Lượt ${run.number} · COCO 2017 val</h3>
        <p role="status">${stage || "Đang đọc tiến độ"}${job?.model ? " · " + esc(job.model) : ""} · ${job?.completed ?? 0}/${job?.total ?? "?"} lượt xử lý ảnh</p>
        ${job?.total ? `<progress aria-label="Tiến độ xử lý" value="${job.completed}" max="${job.total}"></progress>` : ""}`;
    }
    if (job.status !== "completed") {
      return `<p role="alert">${esc(job.error || "Máy chủ đã khởi động lại khi thí nghiệm đang chạy.")}</p>
        <div class="actions"><button type="button" class="action soft" data-jump="setup">Về cấu hình</button></div>`;
    }
    const result = job.results;
    const rows = result.models.map(model => `<tr><th scope="row">${esc(model.model)}</th>
      <td>${number.format(model.threshold)}</td><td>${percent(model.precision)}</td>
      <td>${percent(model.recall)}</td><td>${model.tp}</td><td>${model.fp}</td><td>${model.fn}</td>
      <td>${number.format(model.seconds_per_image)}</td></tr>`).join("");
    return `<h3>Lượt ${run.number} · Kết quả COCO</h3>
      <p class="note">${result.images} ảnh · IoU ≥ ${number.format(result.iou)} · ${esc(result.device.toUpperCase())}${result.gpu ? " · " + esc(result.gpu) : ""}</p>
      <div style="overflow-x:auto"><table aria-label="Kết quả COCO"><thead><tr>
        <th scope="col">Model</th><th scope="col">Ngưỡng</th><th scope="col">Precision</th>
        <th scope="col">Recall</th><th scope="col">TP</th><th scope="col">FP</th>
        <th scope="col">FN</th><th scope="col">Giây/ảnh</th></tr></thead><tbody>${rows}</tbody></table></div>`;
  }

  function schedulePoll() {
    clearTimeout(pollTimer);
    if (view !== "results" || !currentRun?.serverId || (currentRun.job && currentRun.job.status !== "running")) return;
    const run = currentRun;
    pollTimer = setTimeout(async () => {
      try {
        const response = await fetch("/api/lab/runs/" + encodeURIComponent(run.serverId), {cache:"no-store"});
        if (response.ok) run.job = await response.json();
        if (response.status === 404) run.job = {status:"failed", error:"Không tìm thấy lượt chạy trên máy chủ."};
      } catch {
        // Keep polling when the connection temporarily drops.
      }
      if (view === "results" && currentRun === run) {
        renderResults();
        schedulePoll();
      }
    }, 1800);
  }

  async function startCoco() {
    if (starting || current.reference !== cocoId || !cocoReference) return;
    const alert = by("lab-validation");
    if (current.scores.some(value => value === "" || !Number.isFinite(Number(value)) || Number(value) < 0 || Number(value) > 1)) {
      alert.textContent = "Chọn ngưỡng phát hiện từ 0 đến 1.";
      alert.hidden = false;
      return;
    }
    submitRun("/api/lab/runs", {owlv2:Number(current.scores[0]), grounding_dino:Number(current.scores[1])});
  }

  function startTraining() {
    if (starting || !cocoReference) return;
    const settings = {...training.defaults, ...current.training};
    const fields = root.querySelectorAll("[data-train]");
    for (const field of fields) {
      if (!field.reportValidity()) return;
      settings[field.dataset.train] = field.type === "number" ? field.valueAsNumber : field.value;
    }
    if (settings.label_source === "agent") {
      const [runId, version] = String(settings.agent_version_key || "").split(":");
      if (!runId || !version) {
        const message = by("lab-validation");
        message.textContent = "Chọn một phiên bản dataset do agent tạo.";
        message.hidden = false;
        return;
      }
      settings.agent_run_id = runId;
      settings.agent_version = Number(version);
    }
    delete settings.agent_version_key;
    submitRun("/api/lab/training-runs", settings);
  }

  async function submitRun(endpoint, payload) {
    const experiment = current;
    const button = root.querySelector("[data-coco-run], [data-train-run]");
    starting = true;
    button.disabled = true;
    try {
      const response = await fetch(endpoint, {
        method:"POST", headers:{"Content-Type":"application/json"},
        body:JSON.stringify(payload)
      });
      const job = await response.json();
      if (!response.ok) throw new Error(typeof job.detail === "string" ? job.detail : "Không thể chạy thí nghiệm.");
      const run = {number:experiment.runs.length + 1, serverId:job.id, kind:job.kind, job};
      experiment.runs.push(run);
      if (current === experiment) {
        currentRun = run;
        view = "results";
      }
      remember();
      render();
    } catch (error) {
      if (current === experiment && view === "setup") {
        const message = by("lab-validation");
        message.textContent = error.message;
        message.hidden = false;
      }
    } finally {
      starting = false;
      const activeButton = root.querySelector("[data-coco-run], [data-train-run]");
      if (activeButton) activeButton.disabled = false;
    }
  }


  function render() {
    const info = shape[current.kind];
    by("lab-title").textContent = current.title;
    by("lab-description").textContent = current.reference === cocoId ? "COCO 2017 val · OWLv2 và Grounding DINO" : info.desc;
    by("lab-state").textContent = current.runs.length ? "Có lượt chạy" : "Bản nháp";
    by("lab-state").classList.toggle("demo", Boolean(current.runs.length));
    root.querySelectorAll("[data-view]").forEach(btn => btn.setAttribute("aria-pressed", btn.dataset.view === view));
    by("lab-catalog").innerHTML = experiments.map(exp => `<button type="button" class="catalog-item cursor-interaction" data-experiment="${esc(exp.id)}" aria-pressed="${exp===current}"><strong>${esc(exp.title)}</strong><span>${exp.runs.length ? exp.runs.length + " lượt chạy" : "Bản nháp"}</span></button>`).join("");
    if (view === "results") renderResults();
    else by("lab-content").innerHTML = view === "setup" ? setup(info) : runs();
    schedulePoll();
  }
  function renderResults() {
    const content = by("lab-content");
    const wasOpen = content.querySelector("[data-epoch-detail]")?.open;
    content.innerHTML = results(shape[current.kind]);
    const detail = content.querySelector("[data-epoch-detail]");
    if (detail && wasOpen) detail.open = true;
    requestAnimationFrame(() => training.draw(root, currentRun?.job?.history));
  }

  function setup(info) {
    if (current.kind === "training") return training.setup(current, cocoReference, starting);
    const usingCoco = current.kind === "detection" && current.reference === cocoId;
    const cocoOption = cocoReference || usingCoco
      ? `<option value="${cocoId}"${selected(cocoId,current.reference)}${cocoReference ? "" : " disabled"}>COCO 2017 val · Xe máy${cocoReference ? "" : " · Chưa tải"}</option>`
      : "";
    const data = usingCoco
      ? `<label>Tập ảnh đầu vào<input value="COCO 2017 val · ${cocoReference ? number.format(cocoReference.images) + " ảnh" : "Chưa tải"}" readonly></label>`
      : `<label>Tập ảnh đầu vào<select data-field="dataset">${Object.entries(samples).map(([key,name])=>`<option value="${key}"${selected(key,current.dataset)}>${name}</option>`).join("")}</select></label>`;
    const reference = info.withRef ? `<label>Tập tham chiếu<select data-field="reference"><option value="none"${selected("none",current.reference)}>Chưa có nhãn tham chiếu</option><option value="sample"${selected("sample",current.reference)}>Mẫu mô phỏng · 12 ảnh</option>${current.kind === "detection" ? cocoOption : ""}</select></label>` : "";
    const prompt = current.kind === "detection" ? `<label>Prompt lớp mục tiêu<input data-field="prompt" value="${usingCoco ? "motorcycle" : esc(current.prompt)}" maxlength="100"${usingCoco ? " readonly" : ""}></label>` : "";
    const models = info.models.map((model,i) => `<section><h3>${model}</h3>${current.kind !== "detection" ? `<p class="note">${current.kind === "reviewing" ? "Ngân sách · 12 ảnh" : "Sàng lọc theo lớp xe máy"}</p>` :
      `<label>Ngưỡng phát hiện<input type="number" min="0" max="1" step="0.01" data-score="${i}" value="${esc(current.scores[i])}"></label>`}</section>`).join("");
    const note = usingCoco
      ? cocoReference
        ? `Nhãn gốc COCO · ${number.format(cocoReference.positive_images)} ảnh có xe máy · ${number.format(cocoReference.negative_images)} ảnh không có xe máy · ${number.format(cocoReference.boxes)} box. Lần đầu có thể cần tải trọng số model.`
        : "Chạy script tải COCO trên máy chủ rồi tải lại Lab."
      : current.kind === "reviewing" ? "Hai phương án dùng cùng danh sách ảnh đầu vào và cùng ngân sách duyệt." :
      current.reference === "none" ? "Có thể tạo dự đoán trên ảnh chưa gán nhãn. Thêm tập tham chiếu để đo Precision và Recall." :
      current.kind === "detection" ? "Hai model chạy trên cùng tập ảnh. Precision và Recall tính trên 12 ảnh tham chiếu, với IoU ≥ 0,5." :
      "Hai bộ lọc chạy trên cùng tập ảnh. Precision và Recall tính trên 12 ảnh đã xác nhận chủ đề.";
    return `<div class="field-grid">${data}${reference}${prompt}</div><div class="models" aria-label="Các phương án so sánh">${models}</div>
      <p class="note">${note}</p><p id="lab-validation" role="alert" hidden></p>
      ${usingCoco ? (cocoReference ? `<div class="actions"><button class="action primary" type="button" data-coco-run${starting ? " disabled" : ""}>Chạy thí nghiệm</button></div>` : "") : '<div class="actions"><button class="action primary cursor-interaction" type="button" data-simulate>Tạo lượt mô phỏng</button></div>'}`;
  }
  function runs() {
    if (!current.runs.length) return '<p>Chưa có lượt chạy.</p><div class="actions"><button class="action soft" type="button" data-jump="setup">Mở cấu hình</button></div>';
    return `<div class="runs">${[...current.runs].reverse().map(run => `<div class="run-row"><div><strong>Lượt ${run.number} · ${runLabel(run)}</strong><span class="note">${samples[run.dataset] || ""}${run.prompt ? " · " + esc(run.prompt) : ""}${run.kind === "training" ? esc(training.sources[run.job?.config?.label_source]) + " · " + esc(run.job?.config?.epochs) + " epoch" : ""}</span></div><button type="button" class="action soft" data-lab-run="${run.number}">Mở kết quả</button></div>`).join("")}</div>`;
  }
  function results(info) {
    if (!currentRun) return '<p>Chưa có kết quả để đối chiếu.</p><div class="actions"><button class="action soft" type="button" data-jump="setup">Mở cấu hình</button></div>';
    const run = currentRun;
    if (run.kind === "training") return training.results(run);
    if (run.serverId) return cocoResults(run);
    const metrics = info.withRef && run.reference === "sample";
    const comparison = [[.82,.74],[.86,.79]];
    const rows = info.models.map((model,i)=>`<tr><th scope="row">${model}</th><td>${info.counts[i]}</td>${info.time[i] === null ? "" : `<td>${number.format(info.time[i])}</td>`}${metrics ? `<td>${number.format(comparison[i][0]*100)}%</td><td>${number.format(comparison[i][1]*100)}%</td>` : ""}</tr>`).join("");
    return `<div><h3>Lượt ${run.number} · Kết quả mô phỏng</h3><p class="note">${samples[run.dataset]}${run.prompt ? " · " + esc(run.prompt) : ""}${run.scores ? " · Ngưỡng " + run.scores.map(esc).join(" / ") : ""}</p></div>
      <table aria-label="Kết quả minh họa"><thead><tr><th scope="col">Phương án</th><th scope="col">${info.metric}</th>${info.time[0] === null ? "" : '<th scope="col">Giây/ảnh</th>'}${metrics ? '<th scope="col">Precision</th><th scope="col">Recall</th>' : ""}</tr></thead><tbody>${rows}</tbody></table>
      <p class="result-flag">${metrics ? "Chỉ số minh họa tính trên tập 12 ảnh tham chiếu." : info.withRef ? "Lượt này chưa có tập tham chiếu để tính Precision và Recall." : "Đối chiếu chất lượng nhãn sau khi có kết quả duyệt của hai nhóm."}</p>`;
  }
  root.addEventListener("click", event => {
    const button = event.target.closest("button");
    if (!button) return;
    if (button.dataset.experiment) {
      current = experiments.find(exp => exp.id === button.dataset.experiment);
      currentRun = current.runs.at(-1) || null;
      view = "setup";
      render();
      remember();
      root.querySelector('[data-experiment][aria-pressed="true"]').focus();
    } else if (button.dataset.view || button.dataset.jump) {
      view = button.dataset.view || button.dataset.jump;
      render();
      if (current.kind === "training" && view !== "setup") loadTrainingRuns();
      remember();
    } else if (button.dataset.labRun) {
      currentRun = current.runs.find(run => run.number === Number(button.dataset.labRun));
      view = "results";
      render();
      remember();
    } else if (button.hasAttribute("data-train-run")) {
      startTraining();
    } else if (button.hasAttribute("data-coco-run")) {
      startCoco();
    } else if (button.hasAttribute("data-simulate")) {
      const alert = by("lab-validation");
      if (current.kind === "detection" && (!current.prompt.trim() || current.scores.some(v => v === "" || Number(v)<0 || Number(v)>1))) {
        alert.textContent = "Nhập prompt lớp và chọn ngưỡng phát hiện từ 0 đến 1.";
        alert.hidden = false;
        return;
      }
      currentRun = {number:current.runs.length+1, dataset:current.dataset, reference:current.reference, prompt:current.kind === "detection" ? current.prompt.trim() : "", scores:current.kind === "detection" ? [...current.scores] : null};
      current.runs.push(currentRun);
      view = "results";
      render();
      remember();
      by("lab-announcement").textContent = "Đã tạo lượt mô phỏng " + currentRun.number;
      root.querySelector('[data-view="results"]').focus();
    } else if (button.id === "lab-new") {
      by("lab-create").showModal();
    } else if (button.id === "lab-cancel") {
      by("lab-create").close();
    }
  });
  root.addEventListener("input", event => {
    const trainField = event.target.dataset.train;
    if (trainField) {
      current.training ||= {};
      current.training[trainField] = event.target.value;
    }
    const field = event.target.dataset.field;
    if (field) current[field] = event.target.value;
    if (event.target.hasAttribute("data-score")) current.scores[Number(event.target.dataset.score)] = event.target.value;
  });
  root.addEventListener("change", event => {
    if (event.target.dataset.field === "reference") {
      current.reference = event.target.value;
      render();
      root.querySelector('[data-field="reference"]').focus();
    }
    if (event.target.dataset.train === "label_source") {
      if (event.target.value === "agent") training.loadAgentVersions().then(() => {
        if (current.kind === "training" && view === "setup") render();
      });
      render();
      root.querySelector('[data-train="label_source"]')?.focus();
    }
    if (event.target.dataset.train || event.target.dataset.field || event.target.hasAttribute("data-score")) remember();
  });
  function createDraft() {
    const field = by("lab-create-name");
    const title = field.value.trim();
    if (!title) { field.focus(); return; }
    const kind = by("lab-create-kind").value;
    current = {id:"draft-" + experiments.length, kind, title, dataset:kind === "reviewing" ? "proposal" : kind === "filtering" ? "raw" : "unlabeled", reference:"none", prompt:"motorcycle", scores:["0.30","0.35"], runs:[]};
    experiments.push(current);
    currentRun = null;
    view = "setup";
    by("lab-create").close();
    field.value = "";
    by("lab-create-kind").value = "detection";
    render();
    remember();
    root.querySelector('[data-experiment][aria-pressed="true"]').focus();
  }
  by("lab-save-draft").addEventListener("click", createDraft);
  by("lab-create-name").addEventListener("keydown", event => {
    if (event.key === "Enter") createDraft();
  });
  render();
  try {
    restore(JSON.parse(localStorage.getItem(storageKey)));
  } catch {
    // Start from the sample experiments if saved state is unavailable.
  }
  window.datasetLab = root;
  // "Huấn luyện trong Lab" on an agent dataset version opens the training setup with it selected.
  window.addEventListener("lab-use-agent-version", async event => {
    const {run_id: runId, version} = event.detail;
    current = experiments.find(exp => exp.id === "training");
    current.training = {...current.training, label_source:"agent", agent_version_key:`${runId}:${version}`};
    currentRun = current.runs.at(-1) || null;
    view = "setup";
    render();
    remember();
    await training.loadAgentVersions();
    if (current.kind === "training" && view === "setup") render();
  });
  training.loadAgentVersions().then(() => {
    if (current.kind === "training" && view === "setup" && current.training?.label_source === "agent") render();
  });
  window.addEventListener("resize", () => training.draw(root, currentRun?.job?.history));
  loadTrainingRuns();
  fetch("/api/lab/references", {cache: "no-store"})
    .then(response => response.ok ? response.json() : null)
    .then(data => {
      cocoReference = data?.references?.find(reference => reference.id === cocoId) || null;
      if (cocoReference && view === "setup" && ["detection","training"].includes(current.kind)) render();
    })
    .catch(() => {});
})();
