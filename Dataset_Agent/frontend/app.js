"use strict";

const ui = document.querySelector("#screen");
const notice = document.querySelector("#toast");
const demo = {id:"traffic", name:"Phương tiện đô thị", task:"Phát hiện đối tượng", format:"COCO", classes:["Ô tô","Xe máy","Xe buýt"], target:540};
const vehicles = demo.classes;
const photos = [
  {id:1, desc:"Xe buýt xanh, ô tô bạc và xe máy trên đường phố", boxes:[[2,23,44,45,2,96],[46,44,31,26,0,94],[80,42,15,31,1,90]]},
  {id:2, desc:"Ô tô đỏ và hai xe máy đang đi tới", boxes:[[10,44,39,30,0,96],[57,42,16,35,1,89],[82,42,17,39,1,86]]},
  {id:3, desc:"Đuôi xe buýt và một xe máy trên đường", boxes:[[49,16,50,56,2,95],[15,42,15,37,1,88]]},
  {id:4, desc:"Xe máy đi xa máy ảnh và hai ô tô màu trắng", boxes:[[30,36,19,45,1,94],[51,43,20,15,0,89],[69,44,22,16,0,90]]}
];
const strategies = [
  {id:"auto", title:"Nhãn tự động", desc:"Giữ nguyên nhãn tự động.", result:[8,12,15,0.54]},
  {id:"random", title:"Duyệt ngẫu nhiên", desc:"Chọn ảnh ngẫu nhiên để kiểm tra.", result:[6,9,12,0.58]},
  {id:"hard", title:"Duyệt ảnh khó", desc:"Ưu tiên các ảnh và khung nhãn khó.", result:[4,6,8,0.63]}
];
const stages = [
  ["Yêu cầu","#c36a50","Xác định bài toán, lớp mục tiêu và tổng số ảnh."],
  ["Thu thập","#e6a578","Tìm dataset trên Hugging Face và bổ sung ảnh từ Web."],
  ["Làm sạch","#edb756","Lọc ảnh hỏng, ảnh trùng và ảnh không liên quan."],
  ["Gán nhãn","#a5b484","Kiểm định bounding box và xử lý các ảnh chưa chắc chắn."],
  ["Chia tập & xuất","#759477","Chia train, val, test và xuất theo định dạng đã chọn."]
];

function readState() {
  try {
    const saved = JSON.parse(localStorage.getItem("dataset-agent-demo-v1"));
    if (saved && typeof saved === "object") return saved;
  } catch {}
  return {};
}
let state = readState();
let dataset = state.dataset || demo;
let reviews = state.reviews || {};
let runs = state.runs || {};
// The illustrative dataset opens only when chosen; otherwise the newest saved request opens.
let explicitDemo = Boolean(state.explicitDemo);
let page = "overview";
let selectedPhoto = 1;
let selectedBox = 0;
let stage = -1;
let drafts = {};
let editing = false;
let running = new Set();
let timer;

function persist() {
  try { localStorage.setItem("dataset-agent-demo-v1", JSON.stringify({dataset,reviews,runs,explicitDemo})); } catch {}
}
const escape = value => String(value).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[c]));
const ico = name => `<svg aria-hidden="true"><use href="#i-${name}"/></svg>`;
const vn = n => new Intl.NumberFormat("vi-VN").format(n);
const isDemo = () => dataset.id === "traffic";
const pending = () => isDemo() ? photos.filter(p=>reviews[p.id]?.status !== "approved").length : 0;
const imageUrl = id => `./assets/street-${id}.webp`;
const clamp = (n,min,max) => Math.min(max,Math.max(min,n));

function toast(message) {
  clearTimeout(timer);
  notice.textContent = message;
  notice.hidden = false;
  timer = setTimeout(()=>{notice.hidden=true;},3100);
}

function agentStep() {
  const latest = window.agentRun?.summary(dataset.id);
  if (latest === undefined) return "";
  const active = latest && ["queued","running","waiting"].includes(latest.status);
  const title = !latest ? "Để agent tự xây dataset" : latest.status === "waiting" ? "Agent đang chờ bạn quyết định" :
    active ? "Agent đang thu thập" : latest.status === "completed" ? "Agent đã xây xong dataset" : "Lượt chạy của agent đã dừng";
  const description = !latest ? "Agent tự tìm và kiểm chứng nguồn, tải ảnh, lọc, gán nhãn, rồi xuất dataset có phiên bản. Bạn chỉ duyệt các ảnh mà hai detector không đồng ý." :
    `Trạng thái: ${escape(window.agentRun.statusLabel(latest.status))}. Mở lượt chạy để xem tiến độ, duyệt ảnh và tải phiên bản.`;
  return `<section class="panel next-step" aria-label="Bước tiếp theo">
    <div><p class="phase-step">BƯỚC TIẾP THEO</p><h2>${title}</h2><p class="muted">${description}</p></div>
    <div class="workflow-actions"><a class="button secondary" href="#sources">Tìm nguồn thủ công</a>
      <a class="button primary" href="#agent">${latest ? "Mở lượt chạy" : "Chạy agent thu thập"}</a></div></section>`;
}

function nextStep() {
  if (isDemo()) return "";
  const agent = agentStep();
  if (agent) return agent;
  const search = window.datasetSources?.summary(dataset.id);
  const searching = search?.status === "running";
  const searched = ["completed", "partial", "failed", "interrupted"].includes(search?.status);
  const failed = search?.status === "failed" || search?.status === "interrupted";
  const empty = search?.status === "completed" && !search.results;
  const title = failed ? "Tiếp tục lượt tìm nguồn" : empty ? "Chưa tìm thấy nguồn phù hợp" : searching ? "Đang tìm nguồn dữ liệu" : searched ? "Xem kết quả tìm nguồn" :
    dataset.plan ? "Tìm nguồn cho dataset" : "Lập kế hoạch thu thập";
  const description = failed ? "Lượt tìm gặp lỗi. Mở tiến độ để xem nguồn bị ảnh hưởng và thử lại." :
    empty ? "Xem lại các truy vấn hoặc tạo lại kế hoạch thu thập." : searching ? "Lượt tìm đang chạy. Mở tiến độ để xem truy vấn và kết quả từng nguồn." :
    searched ? `Đã tìm được ${search.results} dataset ứng viên. Mở kết quả để xem nguồn hoặc thử lại.` :
    dataset.plan ? "Kế hoạch đã lưu. Tiếp tục tìm dataset theo các từ khóa đã duyệt." :
    "Yêu cầu đã xác nhận. Tạo và duyệt kế hoạch nguồn trước khi tìm dữ liệu.";
  const label = failed ? "Mở lượt tìm để thử lại" : empty ? "Xem lại lượt tìm" : searching ? "Xem tiến độ tìm nguồn" : searched ? "Xem kết quả tìm nguồn" : "Tìm nguồn dữ liệu";
  return `<section class="panel next-step" aria-label="Bước tiếp theo">
    <div><p class="phase-step">BƯỚC TIẾP THEO</p><h2>${title}</h2>
    <p class="muted">${description}</p></div>
    <div class="workflow-actions">
      ${dataset.plan ? `<button class="button secondary" data-action="plan">Xem kế hoạch</button><a class="button primary" href="#sources">${label}</a>` :
        '<button class="button primary" data-action="plan">Lập kế hoạch</button>'}
    </div></section>`;
}

function sources() {
  if (isDemo()) return `<div class="heading"><h1>Tìm nguồn dữ liệu</h1></div>
    <section class="panel empty"><h2>Tạo yêu cầu dataset để bắt đầu</h2><p class="muted">Chọn lớp và số ảnh mục tiêu, sau đó duyệt kế hoạch tìm nguồn.</p>
    <button class="button primary" data-action="create">Tạo dataset</button></section>`;
  return window.datasetSources?.render(dataset) || '<p role="status">Đang tải kế hoạch tìm nguồn…</p>';
}

function overview() {
  const search = window.datasetSources?.summary(dataset.id);
  if (!isDemo()) {
    const counts = window.samples?.counts() || {all:0, pending:0, verified:0};
    const agent = window.agentRun?.summary(dataset.id);
    if (agent?.coverage) return `<div class="heading"><div><h1>${escape(dataset.name)}</h1><p>${escape(dataset.task)} · ${escape(dataset.format)} · ${vn(dataset.target)} ảnh mục tiêu</p></div>
      <button class="button secondary" data-action="create">Tạo dataset</button></div>
      ${nextStep()}
      <div class="metrics"><a class="panel metric" href="#agent"><span>Ảnh đã nhận / mục tiêu</span><strong>${vn(agent.coverage.accepted)} / ${vn(agent.target)}</strong></a>
      <a class="panel metric" href="#review"><span>Chờ bạn duyệt</span><strong>${vn(agent.coverage.review)}</strong></a>
      <div class="panel metric"><span>Ảnh bị loại</span><strong>${vn(agent.coverage.rejected)}</strong></div></div>
      <section class="panel source-panel"><h2>Yêu cầu đã lưu</h2><p>Lớp mục tiêu · ${dataset.classes.map(escape).join(", ")}</p></section>`;
    return `<div class="heading"><div><h1>${escape(dataset.name)}</h1><p>${escape(dataset.task)} · ${escape(dataset.format)} · ${vn(dataset.target)} ảnh mục tiêu</p></div>
      <button class="button secondary" data-action="create">Tạo dataset</button></div>
      ${counts.all ? window.samples.reviewGuide() : nextStep()}
      <div class="metrics"><a class="panel metric" href="#sources"><span>Dataset ứng viên</span><strong>${search?.results ?? "…"}</strong></a>
      <div class="panel metric"><span>Ảnh đã thu thập / mục tiêu</span><strong>${counts.all} / ${vn(dataset.target)}</strong></div>
      <a class="panel metric" href="#review"><span>Ảnh đã kiểm tra</span><strong>${counts.verified}</strong></a></div>
      <section class="panel source-panel"><h2>Yêu cầu đã lưu</h2><p>Lớp mục tiêu · ${dataset.classes.map(escape).join(", ")}</p>
      <div class="workflow-actions"><button class="button secondary" data-action="plan">${dataset.plan ? "Xem kế hoạch" : "Lập kế hoạch"}</button><a href="#sources" class="back-link">Mở danh sách nguồn</a></div></section>`;
  }
  const searchStatus = {
    running: "Đang tìm", completed: "Đã tìm tự động", partial: "Còn truy vấn lỗi",
    failed: "Cần thử lại", interrupted: "Đã gián đoạn", stale: "Cần tìm theo kế hoạch mới"
  }[search?.status] || "Chưa chạy";
  const count = isDemo() ? [1240,1080,pending()] : [0,0,0];
  const vals = isDemo() ? [520,472,88] : dataset.classes.map(()=>0);
  const labels = ["Ảnh đã thu thập","Ảnh đạt lọc","Chờ duyệt"];
  const metrics = labels.map((label,i)=>{
    const inner = `<span>${label}</span><strong>${vn(count[i])}</strong>`;
    return i===2 ? `<a class="panel metric" href="#review">${inner}</a>` : `<div class="panel metric">${inner}</div>`;
  }).join("");
  const stageButtons = stages.map(([name,color],i)=>`<li><button data-stage="${i}" aria-pressed="${i===stage}"><span class="dot" style="--dot:${color}"></span><span class="stage-name">${name}</span></button></li>`).join("");
  const coverage = dataset.classes.map((name,i)=>`<div class="coverage-row"><span>${escape(name)}</span><span class="track" role="meter" aria-label="${escape(name)}" aria-valuemin="0" aria-valuemax="${dataset.target}" aria-valuenow="${Math.min(vals[i],dataset.target)}"><span style="width:${Math.min(100,100*vals[i]/dataset.target)}%"></span></span><strong>${vn(vals[i])} / ${vn(dataset.target)}</strong></div>`).join("");
  const settings = (isDemo() ? [["target",dataset.task],["layers",dataset.format],["link","Hugging Face + Web"],["db","Train 70% · Val 15% · Test 15%"]] : [["target",dataset.task],["layers",dataset.format],["db",vn(dataset.target)+" ảnh mục tiêu"],["link",dataset.plan ? "Kế hoạch nguồn đã lưu" : "Chờ lập kế hoạch nguồn"]]).map(([icon,value])=>`<div class="setting"><span class="setting-icon">${ico(icon)}</span><span>${escape(value)}</span></div>`).join("");
  return `
    <div class="heading"><h1>Tổng quan dataset</h1><button class="button primary" data-action="create">${ico("plus")} Tạo dataset</button></div>
    ${nextStep()}
    <ol class="pipeline" aria-label="Các bước xây dựng dataset">${stageButtons}</ol>
    ${stage>=0 ? `<p class="stage-detail small" role="status">${stages[stage][2]}</p>`:""}
    <div class="metrics">${metrics}</div>
    <div class="overview-grid">
      <section class="panel coverage"><h2>${isDemo()?"Độ phủ theo lớp":"Lớp mục tiêu"}</h2><div class="coverage-list">${isDemo()?coverage:dataset.classes.map(c=>`<span class="phase-class">${escape(c)}</span>`).join("")}</div></section>
      <section class="panel setup"><h2>Thiết lập dataset</h2><div class="setup-list">${settings}</div></section>
    </div>
    <div class="overview-actions">${isDemo() ? `<button class="button secondary" data-action="export-dataset" ${pending()>0?"disabled":""}>${ico("download")} Xuất dataset</button>` : ""}
      <span class="status">${ico(isDemo()&&pending()===0?"check":"target")} ${!isDemo()?"Đã xác nhận yêu cầu":pending()?"Chờ kiểm định":"Đã duyệt ảnh mẫu"}</span></div>
    ${!isDemo()?`<section class="panel setup plan-summary"><h2>Tiến độ dataset</h2>
      <ol class="dataset-progress">
        <li><strong>Phase 1 · Yêu cầu</strong><span class="progress-status done">Đã xác nhận</span></li>
        <li><strong>Phase 2 · Lập kế hoạch</strong><span class="progress-status ${dataset.plan ? "done" : "ready"}">${dataset.plan ? "Đã lưu" : "Chờ lập kế hoạch"}</span></li>
        <li><strong>Phase 3 · Tìm nguồn</strong><span class="progress-status ${search?.status === "completed" ? "done" : ""}">${searchStatus}</span></li>
      </ol>
      <button class="button primary" data-action="plan">${dataset.plan ? "Xem kế hoạch" : "Lập kế hoạch"}</button></section>`:""}
  `;
}

function draftFor(photo) {
  if (!drafts[photo.id]) {
    const saved = reviews[photo.id];
    drafts[photo.id] = {boxes:(saved?.boxes || photo.boxes).map(box=>[...box]), reasons:[...(saved?.reasons || [])]};
  }
  return drafts[photo.id];
}

function review() {
  if (!isDemo() && window.samples) return window.samples.review();
  if (!isDemo()) return `<div class="heading"><h1>Duyệt nhãn</h1></div><div class="panel empty"><h2>Chưa có ảnh để duyệt</h2><p class="muted">Danh sách sẽ có ảnh sau khi pipeline thu thập và gán nhãn.</p><a class="button primary" href="#sources">Tìm nguồn dữ liệu</a></div>`;
  const current = photos.find(p=>p.id===selectedPhoto);
  const draft = draftFor(current);
  const boxButtons = draft.boxes.map(([x,y,w,h,classId],i)=>`<button class="box ${i===selectedBox?"selected":""}" style="left:${x}%;top:${y}%;width:${w}%;height:${h}%" data-box="${i}" aria-label="Khung ${vehicles[classId]} ${i+1}"><span class="box-name">${vehicles[classId]}</span>${editing&&i===selectedBox?'<span class="box-handle" aria-hidden="true"></span>':""}</button>`).join("");
  const thumbs = photos.map(p=>`<button class="thumb" data-photo="${p.id}" aria-label="Ảnh mẫu ${p.id}" aria-pressed="${p.id===selectedPhoto}"><img src="${imageUrl(p.id)}" alt="${p.desc}">${reviews[p.id]?.status==="approved"?"<span>✓ Đã duyệt</span>":""}</button>`).join("");
  const objects = draft.boxes.map((box,i)=>`<button class="object" data-object="${i}" aria-pressed="${i===selectedBox}">${ico("check")} ${vehicles[box[4]]}<span class="confidence">${box[5]}%</span></button>`).join("");
  const reasons = ["Sai lớp","Lệch khung","Sót vật thể"].map(r=>`<button class="chip" data-reason="${r}" aria-pressed="${draft.reasons.includes(r)}">${r}</button>`).join("");
  return `
    <div class="heading"><div><h1>Duyệt nhãn</h1><p class="subtitle">Kiểm tra lớp và khung của từng đối tượng.</p></div></div>
    <div class="review-grid">
      <aside class="queue"><h2>Chờ duyệt (${pending()})</h2><div class="thumb-list">${thumbs}</div></aside>
      <div><div class="photo-wrap" id="photo"><img src="${imageUrl(current.id)}" alt="${current.desc}" draggable="false">${boxButtons}</div>
        <div class="photo-caption small muted"><span>Ảnh ${String(current.id).padStart(2,"0")} / ${String(photos.length).padStart(2,"0")}</span><span>${editing?"Kéo khung để di chuyển · kéo góc để đổi kích thước":reviews[current.id]?.status==="approved"?"Đã xác nhận":"Ảnh đường phố minh họa"}</span></div></div>
      <section class="panel inspector"><h2>Kiểm định nhãn</h2><p class="model-name">Grounding DINO · Nhãn mẫu</p>
        <div class="objects">${objects}</div>
        <h3>Lý do chỉnh sửa</h3><div class="reasons">${reasons}</div>
        ${editing&&draft.boxes[selectedBox]?`<label>Lớp của khung đã chọn<select id="box-class">${vehicles.map((v,i)=>`<option value="${i}" ${i===draft.boxes[selectedBox][4]?"selected":""}>${v}</option>`).join("")}</select></label>`:""}
        <button class="button primary" data-action="approve" ${reviews[current.id]?.status==="approved"&&!editing?"disabled":""}>${ico("check")} Xác nhận</button>
        <button class="button secondary" data-action="${editing?"save-review":"edit-review"}">${ico("edit")} ${editing?"Lưu chỉnh sửa":"Chỉnh sửa nhãn"}</button>
      </section>
    </div>`;
}

function experiments() {
  if (!isDemo()) return window.samples?.experiment() || "<p>Đang tải đánh giá…</p>";
  const cards = strategies.map(s=>`<section class="panel experiment-card">
      <h2>${s.title}</h2><p>${s.desc}</p>
      <button class="button primary" data-run="${s.id}" ${running.has(s.id)?"disabled":""}>${running.has(s.id)?"Đang chạy demo…":runs[s.id]?"Chạy lại demo":"Chạy thí nghiệm"}</button>
    </section>`).join("");
  const rows = strategies.map(s=>`<tr class="${s.id==="hard"?"best":""}"><td>${s.title}</td>${s.result.map((v,i)=>`<td>${i===3?v.toFixed(2).replace(".",","):v+"%"}</td>`).join("")}</tr>`).join("");
  return `<div class="heading"><div><h1>Thí nghiệm gán nhãn</h1><p class="subtitle">Cùng ảnh và nhãn ban đầu. Cùng ngân sách cho hai nhóm duyệt.</p></div></div>
    <div class="experiment-cards">${cards}</div>
    <div class="panel table-panel"><table aria-label="Kết quả thí nghiệm minh họa"><thead><tr><th scope="col">Phương án</th><th scope="col">Sai lớp</th><th scope="col">Lệch khung</th><th scope="col">Sót vật thể</th><th scope="col">mAP50–95</th></tr></thead><tbody>${rows}</tbody></table></div>
    <div class="experiment-foot"><p class="small muted">Kết quả minh họa · Tập test gán nhãn thủ công độc lập</p><button class="button primary" data-action="report">${ico("download")} Xuất báo cáo</button></div>`;
}

function render() {
  document.querySelector("#dataset-name").textContent = dataset.name;
  document.querySelector("#data-mode").textContent = isDemo() ? "Dữ liệu minh họa" : "Yêu cầu đã lưu";
  document.querySelectorAll("[data-nav]").forEach(a=>a.dataset.nav===page?a.setAttribute("aria-current","page"):a.removeAttribute("aria-current"));
  document.querySelector("#workspace-mode").textContent = isDemo() ? "Không gian làm việc demo" : "Dataset của bạn";
  if (page === "lab") {
    if (ui.firstElementChild !== window.datasetLab) ui.replaceChildren(window.datasetLab);
  } else if (page === "agent" && !isDemo() && window.agentRun) {
    const view = window.agentRun.mount(dataset, agentOptions);
    agentOptions = {};
    if (ui.firstElementChild !== view) ui.replaceChildren(view);
  } else if (page === "agent") {
    ui.innerHTML = `<div class="heading"><h1>Agent thu thập</h1></div><section class="panel empty"><h2>Tạo yêu cầu dataset để chạy agent</h2>
      <p class="muted">Agent cần biết bài toán, các lớp và số ảnh mục tiêu.</p><button class="button primary" data-action="create">Tạo dataset</button></section>`;
  } else {
    ui.innerHTML = ({overview,review,experiments,sources})[page]();
  }
  const switcher = document.querySelector("#dataset-switch");
  if (switcher.querySelector(`option[value="${CSS.escape(dataset.id)}"]`)) switcher.value=dataset.id;
  window.samples?.sync(dataset.id);
  window.datasetSources?.sync(dataset);
  if (!isDemo()) window.agentRun?.sync(dataset);
}

let agentOptions = {};
function navigate() {
  const route = location.hash.slice(1);
  page = ["overview","review","experiments","sources","lab","agent"].includes(route)?route:"overview";
  if (page === "review" && !isDemo() && window.agentRun?.hasRun(dataset.id)) {
    page = "agent";
    agentOptions = {tab:"review"};
  }
  render();
  window.scrollTo(0,0);
}
window.addEventListener("hashchange",navigate);

function download(filename, content, type) {
  const url = URL.createObjectURL(new Blob([content],{type}));
  const link = document.createElement("a");
  link.href=url; link.download=filename; link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}

async function exportDataset() {
  const entries = await Promise.all(photos.map(async photo=>{
    const response = await fetch(imageUrl(photo.id));
    if (!response.ok) throw new Error("Image unavailable");
    const dataUrl = await new Promise((resolve,reject)=>{
      const reader = new FileReader();
      reader.onload = ()=>resolve(reader.result);
      reader.onerror = reject;
      response.blob().then(blob=>reader.readAsDataURL(blob),reject);
    });
    return {id:photo.id,file:`street-${photo.id}.webp`,image:dataUrl,annotations:reviews[photo.id].boxes.map(([x,y,width,height,c])=>({class:vehicles[c],bbox:[x/100,y/100,width/100,height/100]}))};
  }));
  download("dataset-agent-mau.json",JSON.stringify({name:dataset.name,demo:true,bbox_format:"normalized xywh",images:entries},null,2),"application/json");
  toast("Đã xuất ảnh mẫu và nhãn đã duyệt.");
}

function saveReview(approve) {
  const photo = photos.find(p=>p.id===selectedPhoto);
  const data = draftFor(photo);
  reviews[selectedPhoto] = {status:approve?"approved":"draft",boxes:data.boxes.map(b=>[...b]),reasons:[...data.reasons]};
  persist();
  editing = false;
  if (approve) {
    const next = photos.find(p=>reviews[p.id]?.status!=="approved");
    if (next) { selectedPhoto=next.id; selectedBox=0; }
  }
  render();
  toast(approve?"Đã xác nhận nhãn.":"Đã lưu chỉnh sửa.");
}

ui.addEventListener("click",async event=>{
  const target=event.target.closest("button");
  if (!target) return;
  const d=target.dataset;
  if(d.action==="inspection-report") return window.samples.exportReport();
  if (d.stage!==undefined) {
    stage = stage===Number(d.stage)?-1:Number(d.stage);
    render();
    ui.querySelector(`[data-stage="${d.stage}"]`)?.focus();
  } else if (d.photo) {
    selectedPhoto=Number(d.photo); selectedBox=0; editing=false; render();
  } else if (d.object!==undefined || d.box!==undefined) {
    const index = Number(d.object??d.box);
    if (selectedBox!==index) { selectedBox=index; render(); }
  } else if (d.reason) {
    const reasons=draftFor(photos.find(p=>p.id===selectedPhoto)).reasons;
    const i=reasons.indexOf(d.reason);
    if (i<0) reasons.push(d.reason); else reasons.splice(i,1);
    render();
  } else if (d.run) {
    const id=d.run;
    running.add(id); render();
    setTimeout(()=>{
      running.delete(id); runs[id]=true; persist();
      if (page==="experiments") render();
      toast("Đã hoàn thành lượt mô phỏng.");
    },650);
  } else if (d.action==="plan" && !isDemo()) {
    window.dispatchEvent(new CustomEvent("open-phase2",{detail:dataset}));
  } else if (d.action==="create") {
    window.dispatchEvent(new Event("open-phase1"));
  } else if (d.action==="load-demo") {
    dataset=demo; explicitDemo=true; persist(); render(); toast("Đã mở dataset minh họa.");
  } else if (d.action==="edit-review") {
    editing=true; render();
  } else if (d.action==="save-review" || d.action==="approve") {
    saveReview(d.action==="approve");
  } else if (d.action==="report") {
    const csv=["Phương án,Sai lớp (%),Lệch khung (%),Sót vật thể (%),mAP50-95,Dữ liệu",...strategies.map(s=>`${s.title},${s.result.join(",")},minh họa`)].join("\r\n");
    download("bao-cao-thi-nghiem.csv","\uFEFF"+csv,"text/csv;charset=utf-8"); toast("Đã xuất báo cáo minh họa.");
  } else if (d.action==="export-dataset" && isDemo() && pending()===0) {
    target.disabled=true;
    try { await exportDataset(); } catch { toast("Không tải được ảnh mẫu để xuất."); }
    finally { target.disabled=false; }
  }
});

ui.addEventListener("change",event=>{
  if (event.target.id==="box-class") {
    const photo=photos.find(p=>p.id===selectedPhoto);
    draftFor(photo).boxes[selectedBox][4]=Number(event.target.value);
    render();
  }
});

ui.addEventListener("pointerdown",event=>{
  const button=event.target.closest("[data-box]");
  if (!editing || !button || Number(button.dataset.box)!==selectedBox || event.button!==0) return;
  const resize=event.target.classList.contains("box-handle");
  const photo=photos.find(p=>p.id===selectedPhoto);
  const box=draftFor(photo).boxes[selectedBox];
  const [x,y,w,h]=box;
  const rect=document.querySelector("#photo").getBoundingClientRect();
  const start={x:event.clientX,y:event.clientY};
  button.setPointerCapture(event.pointerId);
  const move=e=>{
    const dx=(e.clientX-start.x)*100/rect.width, dy=(e.clientY-start.y)*100/rect.height;
    if (resize) {box[2]=clamp(w+dx,5,100-x);box[3]=clamp(h+dy,5,100-y);}
    else {box[0]=clamp(x+dx,0,100-w);box[1]=clamp(y+dy,0,100-h);}
    Object.assign(button.style,{left:box[0]+"%",top:box[1]+"%",width:box[2]+"%",height:box[3]+"%"});
  };
  const stop=()=>{button.removeEventListener("pointermove",move);button.removeEventListener("pointerup",stop);button.removeEventListener("pointercancel",stop);};
  button.addEventListener("pointermove",move);
  button.addEventListener("pointerup",stop);
  button.addEventListener("pointercancel",stop);
});

let projectSelection = 0;
window.addEventListener("phase1-confirmed", event => {
  ++projectSelection;
  const record = event.detail;
  const req = record.requirement;
  dataset = {id:record.id, name:record.name, task:window.phase1TaskName(req.task_type),
    format:record.output_format, classes:req.classes, target:req.target_images, requirement:record};
  explicitDemo = false;
  stage = -1;
  persist();
  location.hash = "overview";
  page = "overview";
  render();
  toast("Đã xác nhận yêu cầu dataset.");
});

function updateSavedPlan(event) {
  if (event.detail.requirement_id !== dataset.id) return;
  dataset.plan = event.detail.plan;
  persist();
  render();
}
window.addEventListener("agent-runs-changed", () => {
  // The run list arrives after the first render: re-route #review to the agent's queue once it is known.
  if (page === "review" && location.hash === "#review") navigate();
  else if (page === "overview") render();
});
window.addEventListener("sources-changed", () => { if (page==="sources" || page==="overview") render(); });
window.addEventListener("open-sources", () => {
  location.hash = "sources";
  if (page === "sources") render();
});
window.addEventListener("phase2-loaded", event => { if (JSON.stringify(dataset.plan || null)!==JSON.stringify(event.detail.plan)) updateSavedPlan(event); });
window.addEventListener("phase2-saved", event => {
  updateSavedPlan(event);
  toast("Đã lưu kế hoạch thu thập.");
});

navigate();

async function loadProjectList() {
  const select = document.querySelector("#dataset-switch");
  try {
    const res = await fetch("/api/phase1/requirements");
    if (!res.ok) return;
    const rows = await res.json();
    select.replaceChildren(...rows.map(r=>new Option(r.name+" · "+new Date(r.confirmed_at).toLocaleString("vi-VN"),r.id)),
      new Option("Dữ liệu minh họa (giả lập)", "traffic"));
    select.value=dataset.id;
    if (isDemo() && !explicitDemo && rows.length) openRequirement(rows[0].id, ++projectSelection);
  } catch { toast("Chưa tải được danh sách dataset."); }
}
async function openRequirement(id, selection) {
  try {
    const response=await fetch("/api/phase1/requirements/"+encodeURIComponent(id));
    if(!response.ok) throw Error();
    const record=await response.json();
    if (selection === projectSelection) window.dispatchEvent(new CustomEvent("phase1-confirmed",{detail:record}));
  } catch {
    if (selection === projectSelection) { toast("Không mở được dataset."); render(); }
  }
}
document.querySelector("#dataset-switch").addEventListener("change", async event => {
  const selection = ++projectSelection;
  const id=event.target.value;
  if(id==="traffic") {dataset=demo;explicitDemo=true;persist();location.hash="overview";render();return;}
  await openRequirement(id, selection);
});
window.addEventListener("phase1-confirmed",loadProjectList);
loadProjectList();
