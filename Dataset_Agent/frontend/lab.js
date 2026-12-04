(() => {
  const root = document.getElementById("lab-template").content.firstElementChild.cloneNode(true);
  const by = id => root.querySelector("#" + id);
  const shape = {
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
  let current = experiments[0];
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
    const state = {version:1, experiments, active:current.id, view, run:currentRun?.number ?? null};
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
    experiments.splice(0,experiments.length,...state.experiments);
    current = experiments.find(exp => exp.id === state.active) || experiments[0];
    view = ["setup","runs","results"].includes(state.view) ? state.view : "setup";
    currentRun = current.runs.find(run => run.number === state.run) || null;
    render();
  }
  function render() {
    const info = shape[current.kind];
    by("lab-title").textContent = current.title;
    by("lab-description").textContent = info.desc;
    by("lab-state").textContent = current.runs.length ? "Có lượt mô phỏng" : "Bản nháp";
    by("lab-state").classList.toggle("demo", Boolean(current.runs.length));
    root.querySelectorAll("[data-view]").forEach(btn => btn.setAttribute("aria-pressed", btn.dataset.view === view));
    by("lab-catalog").innerHTML = experiments.map(exp => `<button type="button" class="catalog-item cursor-interaction" data-experiment="${esc(exp.id)}" aria-pressed="${exp===current}"><strong>${esc(exp.title)}</strong><span>${exp.runs.length ? exp.runs.length + " lượt mô phỏng" : "Bản nháp"}</span></button>`).join("");
    by("lab-content").innerHTML = view === "setup" ? setup(info) : view === "runs" ? runs() : results(info);
  }
  function setup(info) {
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
        ? `Nhãn gốc COCO · ${number.format(cocoReference.positive_images)} ảnh có xe máy · ${number.format(cocoReference.negative_images)} ảnh không có xe máy · ${number.format(cocoReference.boxes)} box. Lab chưa kết nối model để chạy trên tập này.`
        : "Chạy script tải COCO trên máy chủ rồi tải lại Lab."
      : current.kind === "reviewing" ? "Hai phương án dùng cùng danh sách ảnh đầu vào và cùng ngân sách duyệt." :
      current.reference === "none" ? "Có thể tạo dự đoán trên ảnh chưa gán nhãn. Thêm tập tham chiếu để đo Precision và Recall." :
      current.kind === "detection" ? "Hai model chạy trên cùng tập ảnh. Precision và Recall tính trên 12 ảnh tham chiếu, với IoU ≥ 0,5." :
      "Hai bộ lọc chạy trên cùng tập ảnh. Precision và Recall tính trên 12 ảnh đã xác nhận chủ đề.";
    return `<div class="field-grid">${data}${reference}${prompt}</div><div class="models" aria-label="Các phương án so sánh">${models}</div>
      <p class="note">${note}</p><p id="lab-validation" role="alert" hidden></p>
      ${usingCoco ? "" : '<div class="actions"><button class="action primary cursor-interaction" type="button" data-simulate>Tạo lượt mô phỏng</button></div>'}`;
  }
  function runs() {
    if (!current.runs.length) return '<p>Chưa có lượt chạy.</p><div class="actions"><button class="action soft" type="button" data-jump="setup">Mở cấu hình</button></div>';
    return `<div class="runs">${[...current.runs].reverse().map(run => `<div class="run-row"><div><strong>Lượt ${run.number} · Mô phỏng</strong><span class="note">${samples[run.dataset]}${run.prompt ? " · " + esc(run.prompt) : ""}</span></div><button type="button" class="action soft" data-lab-run="${run.number}">Mở kết quả</button></div>`).join("")}</div>`;
  }
  function results(info) {
    if (!currentRun) return '<p>Chưa có kết quả để đối chiếu.</p><div class="actions"><button class="action soft" type="button" data-jump="setup">Mở cấu hình</button></div>';
    const run = currentRun;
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
      remember();
    } else if (button.dataset.labRun) {
      currentRun = current.runs.find(run => run.number === Number(button.dataset.labRun));
      view = "results";
      render();
      remember();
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
    if (event.target.dataset.field || event.target.hasAttribute("data-score")) remember();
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
  fetch("/api/lab/references", {cache: "no-store"})
    .then(response => response.ok ? response.json() : null)
    .then(data => {
      cocoReference = data?.references?.find(reference => reference.id === cocoId) || null;
      if (cocoReference && view === "setup" && current.kind === "detection") render();
    })
    .catch(() => {});
})();
