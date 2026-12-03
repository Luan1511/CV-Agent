"use strict";
(() => {
  const esc = escape;
  let auditResult, retryRequest, collection;
  let owner, groups = [], busy = "", error = "", loaded = false, generation = 0;
  const base = () => "/api/requirements/" + encodeURIComponent(owner) + "/samples";
  function counts() {
    const all = groups.filter(g => g.status === "accepted").flatMap(g => g.images);
    return {all:all.length, pending:all.filter(i => i.review === "pending").length,
      verified:all.filter(i => i.review === "verified").length};
  }
  async function call(method, path, body, key) {
    if (busy) return;
    const version = ++generation;
    busy = key; error = ""; retryRequest = null; render();
    try {
      const response = await fetch(base()+path, {method, headers:{"Content-Type":"application/json"},
        body:body ? JSON.stringify(body) : undefined});
      const data = await response.json();
      if (!response.ok) throw Error(typeof data.detail === "string" ? data.detail : "Dữ liệu không hợp lệ.");
      if (version === generation) groups = data;
    } catch (exc) {
      if (version === generation) {
        error = exc.message;
        retryRequest = () => call(method,path,body,key);
      }
    } finally {
      if (version === generation) {busy = ""; loaded = true; render();}
    }
  }
  function sync(id) {
    if (owner === id) return;
    ++generation; owner = id; groups = []; busy = ""; error = ""; loaded = false;
    auditResult = null; retryRequest = null; collection = null;
    if (id !== "traffic") {
      call("GET","",null,"load");
      fetch(base()+"/audit").then(r=>r.ok?r.json():null).then(r=>{if(owner===id && r && !auditResult){auditResult=r;if(page==="experiments")render();}}).catch(()=>{});
    }
  }
  function preview(i) {
    const boxes = (i.edited?.boxes ?? i.boxes).map(b => `<span class="sample-box" title="${esc(b.label)}" style="left:${100*(b.x-b.w/2)}%;top:${100*(b.y-b.h/2)}%;width:${100*b.w}%;height:${100*b.h}%"><b>${esc(b.label)}</b></span>`).join("");
    return `<figure><div class="sample-photo"><img loading="lazy" src="${base()}/images/${i.id}" alt="${esc(i.file)}">${boxes}</div>
      <figcaption>${esc(i.file)} · ${i.boxes.length ? i.boxes.length+" bbox nguồn" : "Chưa xác minh được bbox"}</figcaption></figure>`;
  }
  function button(action,label,attrs="") {
    return `<button class="button secondary" data-sample-action="${action}" ${attrs} ${busy?"disabled":""}>${label}</button>`;
  }
  function candidate(r) {
    const g = groups.find(x => x.platform === r.platform && x.dataset === r.dataset_id);
    if (g) return `<button class="button secondary" data-jump="${g.id}">Xem mẫu đã kiểm tra</button>`;
    return button("take", busy === r.dataset_id ? "Đang lấy ảnh mẫu…" : "Lấy tối đa 5 ảnh mẫu",
      `data-platform="${esc(r.platform)}" data-dataset="${esc(r.dataset_id)}"`);
  }
  function canCollect(group) {
    return group.status === "accepted" && !group.info.startsWith("Đã lấy hết ảnh trực tiếp");
  }
  function collectionProgress() {
    return `<p role="status">Đang thu thập · ${counts().all}/${dataset.target} ảnh</p>
      <button class="button secondary" data-pause-collection ${collection.paused?"disabled":""}>${collection.paused?"Sẽ dừng sau đợt hiện tại":"Tạm dừng thu thập"}</button>`;
  }
  function collectButton(group) {
    if (collection?.id === group.id) return collectionProgress();
    return button("collect",`Thu thập đến mục tiêu ${dataset.target} ảnh`,`data-id="${group.id}"`);
  }
  async function collectToTarget(id) {
    if (collection || busy) return;
    const run = {id, paused:false};
    collection = run;
    try {
      while (!run.paused && counts().all < dataset.target) {
        const group = groups.find(g=>g.id===id);
        if (!group || !canCollect(group)) break;
        const before = group.images.length;
        await call("POST","/"+id+"/collect",null,id);
        if (collection !== run) return;
        if (error) {
          retryRequest = () => collectToTarget(id);
          break;
        }
        const updated = groups.find(g=>g.id===id);
        if (!updated || updated.images.length <= before) break;
      }
    } finally {
      if (collection === run) {
        collection = null;
        render();
      }
    }
  }
  function nextStep(candidates) {
    if (collection) return collectionProgress();
    if (!loaded) return '<p role="status">Đang tải các mẫu đã lưu…</p>';
    const pending = counts().pending;
    if (pending) return `<h3>Bước tiếp theo · Duyệt nhãn</h3><p>Bạn đã đưa ảnh vào dataset. Còn ${pending} ảnh chờ kiểm tra.</p>
      <a class="button primary" href="#review">Duyệt ${pending} ảnh chờ kiểm tra</a>`;
    const sample = groups.find(g => g.status === "sampled" && g.images.length);
    if (sample) return `<h3>Bước tiếp theo · Kiểm tra ảnh mẫu</h3><p>Xem ảnh của ${esc(sample.dataset)}. Nếu đúng chủ đề, chọn “Đưa ${sample.images.length} ảnh vào dataset”.</p>
      <button class="button primary" data-jump="${sample.id}">Xem ${sample.images.length} ảnh mẫu</button>`;
    const result = candidates.find(r => !groups.some(g => g.platform === r.platform && g.dataset === r.dataset_id));
    if (result && counts().all < dataset.target) return `<h3>Bước tiếp theo · Xem thử ảnh</h3>
      <p>Nguồn gợi ý: <strong>${esc(result.name)}</strong>. Lấy tối đa 5 ảnh để xem có đúng chủ đề trước khi thêm vào dataset.</p>
      <button class="button primary" data-sample-action="take" data-platform="${esc(result.platform)}" data-dataset="${esc(result.dataset_id)}" ${busy?"disabled":""}>${busy===result.dataset_id?"Đang lấy ảnh mẫu…":"Lấy ảnh mẫu từ nguồn gợi ý"}</button>`;
    const accepted = groups.find(canCollect);
    if (accepted && counts().all < dataset.target) return `<h3>Bước tiếp theo · Thu thập thêm ảnh</h3><p>Đã có ${counts().all}/${dataset.target} ảnh. Tiếp tục với nguồn ${esc(accepted.dataset)}.</p>
      ${collectButton(accepted)}`;
    if (counts().all >= dataset.target) return '<h3>Đã đủ số ảnh mục tiêu</h3><a class="button primary" href="#review">Xem lại ảnh và nhãn</a>';
    if (counts().all) return '<h3>Đã lấy hết ảnh từ các nguồn đã chọn</h3><p>Tạo lại kế hoạch để tìm thêm nguồn, hoặc xem báo cáo cho số ảnh hiện có.</p><button class="button primary" data-action="plan">Mở kế hoạch</button> <a class="back-link" href="#experiments">Xem báo cáo kiểm định</a>';
    return '<h3>Chưa có mẫu phù hợp để đưa vào dataset</h3><p>Chọn “Tạo lại kế hoạch”, lưu kế hoạch mới rồi chạy tìm nguồn.</p><button class="button primary" data-action="plan">Điều chỉnh kế hoạch</button>';
  }
  function notice() {
    return error ? `<p class="phase-error" role="alert">${esc(error)} ${button("retry","Thử lại thao tác vừa lỗi")}</p>` : "";
  }
  function evidence() {
    return notice()+groups.map(g => `<section class="panel source-panel sample-group" id="sample-${g.id}">
      <h2>${esc(g.dataset)}</h2><p>${esc(g.info)} · ${({accepted:"Đã đưa vào dataset",rejected:"Đã loại",sampled:"Chờ chọn nguồn"})[g.status]}</p>
      <div class="sample-grid">${g.images.map(preview).join("")}</div>
      ${!g.images.length?'<p>Nguồn này chưa cung cấp ảnh mẫu. Quay lại bước tiếp theo để thử nguồn khác.</p><button class="button secondary" data-back-guide>Quay lại bước tiếp theo</button>':""}
      ${g.reason ? `<p>${esc(g.reason)}</p>` : ""}
      <div class="workflow-actions">${g.images.length && g.status !== "accepted" ? button("accept","Đưa "+g.images.length+" ảnh vào dataset",`data-id="${g.id}"`) : ""}
      ${canCollect(g) && counts().all < dataset.target ? collectButton(g) : ""}
      ${g.status === "accepted" ? '<a class="button primary" href="#review">Duyệt ảnh đã chọn</a>' : ""}
      ${g.status !== "rejected" ? button("reject","Loại nguồn",`data-id="${g.id}"`) : ""}</div></section>`).join("");
  }
  function startCollection() {
    return dataset.plan ? '<a class="button primary" href="#sources">Chọn nguồn và lấy mẫu</a>' :
      '<button class="button primary" data-action="plan">Lập kế hoạch thu thập</button>';
  }
  function reviewGuide() {
    const {all,pending,verified} = counts();
    if (!all) return "";
    const images = groups.filter(g=>g.status==="accepted").flatMap(g=>g.images);
    const next = images.find(i=>i.review==="pending") || images.find(i=>i.review==="needs_edit");
    const remaining = Math.max(0,dataset.target-all);
    const link = (href,label) => `<a class="button primary" href="${href}">${label}</a>`;
    let action, title;
    if (next) {
      title = pending ? `Còn ${pending} ảnh chờ duyệt` : "Còn ảnh đã đánh dấu cần sửa";
      const target = `<button class="button primary" data-find-image="${next.id}">${pending?"Đến ảnh chờ duyệt":"Mở ảnh cần sửa"}</button>`;
      action = page==="review" ? target : link("#review",pending?"Kiểm tra ảnh và nhãn":"Xử lý ảnh cần sửa");
    } else {
      title = "Đã duyệt hết đợt ảnh này";
      action = remaining ? link("#sources",`Thu thập tiếp · còn thiếu ${remaining} ảnh`) : link("#experiments","Xem báo cáo kiểm định");
      if (remaining && verified) action += ' <a class="button secondary" href="#experiments">Xem báo cáo kiểm định</a>';
    }
    return `<section class="panel next-step" aria-label="Bước tiếp theo"><div><h2>${title}</h2><p>Đã thu thập ${all}/${dataset.target} ảnh · ${verified} ảnh xác nhận nhãn.</p></div><div class="workflow-actions">${action}</div></section>`;
  }
  function review() {
    const accepted = groups.filter(g => g.status === "accepted");
    const status = {pending:"Chờ duyệt",verified:"Đã kiểm tra",needs_edit:"Cần sửa nhãn",irrelevant:"Sai chủ đề"};
    return `<h1>Kiểm tra ảnh và nhãn</h1>${notice()}${reviewGuide()}${accepted.length ? accepted.map(g =>
      `<section class="panel source-panel"><h2>${esc(g.dataset)}</h2><div class="sample-grid">${g.images.map(i =>
      `<article data-review-image id="review-${i.id}" tabindex="-1">${preview(i)}${annotationEditor(i)}<strong>${status[i.review]}</strong>
      <label>Ghi chú<input data-note="${i.id}" value="${esc(i.note)}" maxlength="500"></label>
      <div class="workflow-actions">${Object.entries(status).filter(([key])=>key!=="pending" && (key!=="verified" || ["classification","object_detection"].includes(dataset.requirement.requirement.task_type))).map(([key,name])=>
      button("inspect",name,`data-id="${i.id}" data-status="${key}"`)).join("")}</div></article>`).join("")}</div></section>`).join("") :
      `<section class="panel source-panel"><h2>${loaded?"Chưa có ảnh được chọn":"Đang tải ảnh"}</h2><p>${dataset.plan?"Chọn nguồn, xem mẫu rồi đưa ảnh phù hợp vào hàng duyệt.":"Hãy lập kế hoạch thu thập cho yêu cầu đã lưu trước khi tìm ảnh."}</p>${startCollection()}</section>`}`;
  }
  document.addEventListener("click", async event => {
    if (event.target.closest("[data-back-guide]")) {
      const guide = document.querySelector("[aria-label='Tiến độ tìm nguồn']");
      guide?.querySelector("button:not(:disabled)")?.focus();
      guide?.scrollIntoView({block:"start"});
    }
    if (event.target.closest("[data-pause-collection]") && collection) {
      collection.paused = true; render(); return;
    }
    const find = event.target.closest("[data-find-image]");
    if (find) {
      const article = document.getElementById("review-"+find.dataset.findImage);
      article?.focus();
      article?.scrollIntoView({block:"center"});
    }
    const jump = event.target.closest("[data-jump]");
    if (jump) document.getElementById("sample-"+jump.dataset.jump)?.scrollIntoView();
    const b = event.target.closest("[data-sample-action]");
    if (!b || busy) return;
    const {sampleAction:action,platform,dataset:slug,id,status} = b.dataset;
    if (action === "retry") return retryRequest?.();
    if (action === "take") {
      await call("POST","",{platform,dataset_id:slug},slug);
      const g = groups.find(x=>x.dataset===slug && x.platform===platform);
      if (g) document.getElementById("sample-"+g.id)?.scrollIntoView();
    } else if (action === "collect") {
      await collectToTarget(id);
    } else if (action === "inspect") {
      const note = document.querySelector('[data-note="'+id+'"]').value;
      const annotation = editedAnnotation(b.closest("article"));
      if (status==="verified" && dataset.requirement.requirement.task_type==="classification" && !annotation.class_label) {
        b.closest("article").querySelector("[data-class-label]").focus();
        toast("Chọn nhãn cấp ảnh rồi xác nhận."); return;
      }
      if(status !== "verified") annotation.boxes = annotation.boxes.filter(box => box.label && box.w>0 && box.h>0);
      if(status === "verified" && dataset.requirement?.requirement.task_type === "object_detection" &&
        (!annotation.boxes.length || annotation.boxes.some(box=>!box.label))) {
        const details=b.closest("article").querySelector("details"); if(details) details.open=true;
        toast("Chọn lớp mục tiêu cho từng khung trước khi xác nhận."); return;
      }
      await call("PUT","/images/"+id,{status,note,...annotation},id);
    } else {
      const reason = action === "reject" ? prompt("Lý do loại nguồn (có thể bỏ trống)", "") : "";
      if (reason !== null) await call("PUT","/"+id,{status:action==="accept"?"accepted":"rejected",reason},id);
    }
  });
  function experiment() {
    if (dataset.requirement?.requirement.task_type !== "object_detection") {
      return `<h1>Kiểm định nhãn</h1><section class="panel source-panel"><h2>Báo cáo kiểm tra ảnh</h2>
        <p>${counts().verified} ảnh đã xác nhận nhãn · ${counts().pending} ảnh chờ duyệt.</p>
        ${counts().all?'<button class="button secondary" data-action="inspection-report">Xuất báo cáo kiểm định ảnh</button>':""}
        ${counts().all?'<a class="button primary" href="#review">Mở danh sách ảnh</a>':startCollection()}</section>`;
    }
    const ready = groups.some(g=>g.status==="accepted" && g.images.some(i=>i.review==="verified" && i.edited?.boxes?.length));
    const r=auditResult;
    const pct = v=>v==null?"Chưa xác định":new Intl.NumberFormat("vi-VN",{style:"percent",maximumFractionDigits:1}).format(v);
    return `<h1>Đánh giá nhãn</h1><section class="panel source-panel"><h2>Đối chiếu bbox nguồn với nhãn đã duyệt</h2>
      <p>Mỗi khung nguồn được ghép một lần với khung cùng tên lớp có IoU từ 0,5. Kết quả đo trên các ảnh đã duyệt của dataset này.</p>
      ${ready?'<button class="button primary" data-run-audit>Đánh giá bbox đã duyệt</button>':
      '<p>Cần ít nhất một ảnh đã kiểm tra lớp và bbox.</p>'}
      ${counts().all?'<a class="back-link" href="#review">Kiểm tra ảnh và nhãn</a>':startCollection()}
      ${r?`<div><h3>Lần đánh giá đã lưu · ${esc(new Date(r.created_at).toLocaleString("vi-VN"))}</h3>
      <p>${r.images.length} ảnh · ${r.source_count} bbox nguồn · ${r.reference_count} bbox tham chiếu · ${r.matched} khớp</p>
      <p>Precision ${pct(r.precision)} · Recall ${pct(r.recall)}</p><button class="button secondary" data-audit-export>Xuất kết quả và dữ liệu đối chiếu</button></div>`:""}
      ${counts().all?'<button class="button secondary" data-action="inspection-report">Xuất báo cáo kiểm định ảnh</button>':""}</section>`;
  }
  document.addEventListener("click",async e=>{
    if(e.target.closest("[data-audit-export]") && auditResult) download("doi-chieu-bbox.json",JSON.stringify(auditResult,null,2),"application/json");
    const b=e.target.closest("[data-run-audit]");
    if(!b)return;
    const id=owner; b.disabled=true;
    try {
      const res=await fetch(base()+"/audit",{method:"POST"}),data=await res.json();
      if(!res.ok)throw Error(data.detail);
      if(owner===id){auditResult=data;render();}
    } catch(exc){toast(exc.message);b.disabled=false;}
  });
  window.samples = {sync,counts,reviewGuide,candidate,nextStep,evidence,review,experiment,exportReport() {
    download("kiem-dinh-anh.json", JSON.stringify({dataset:owner,requirement:dataset.requirement, sources:groups}, null, 2),"application/json");
  }};
  render();
})();
