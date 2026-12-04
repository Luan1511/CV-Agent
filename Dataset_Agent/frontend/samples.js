"use strict";
(() => {
  const esc = escape;
  let auditResult, retryRequest, collection, collectionNote;
  const relevanceLabels = {matched:"Đúng lớp", rejected:"Sai lớp", needs_review:"Cần duyệt chủ đề"};
  const admittedImages = g => g.images.filter(image => image.included);
  const readyImages = g => g.images.filter(image => image.relevance.status === "matched");
  const pendingImages = g => g.images.filter(image => image.relevance.status === "needs_review");
  let owner, groups = [], busy = "", error = "", loaded = false, generation = 0;
  const base = () => "/api/requirements/" + encodeURIComponent(owner) + "/samples";
  function counts() {
    const all = groups.filter(g => g.status === "accepted").flatMap(admittedImages);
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
      const data = await response.json().catch(() => null);
      if (!response.ok) throw Error(typeof data?.detail === "string" ? data.detail : "Máy chủ chưa xử lý được thao tác.");
      if (!Array.isArray(data)) throw Error("Máy chủ trả dữ liệu ảnh không hợp lệ.");
      if (version === generation) {
        groups = data;
        if (method === "PUT" && auditResult) {
          auditResult = {...auditResult, is_current:false};
          await loadAudit(owner);
        }
      }
    } catch (exc) {
      if (version === generation) {
        error = exc.message;
        retryRequest = () => call(method,path,body,key);
      }
    } finally {
      if (version === generation) {busy = ""; loaded = true; render();}
    }
  }
  async function loadAudit(id) {
    try {
      const response = await fetch(base()+"/audit");
      if (!response.ok) return;
      const report = await response.json();
      if (owner === id) {
        auditResult = report;
        if (page === "experiments") render();
        return report;
      }
    } catch {}
  }

  function sync(id) {
    if (owner === id) return;
    ++generation; owner = id; groups = []; busy = ""; error = ""; loaded = false;
    auditResult = null; retryRequest = null; collection = null; collectionNote = "";
    if (id !== "traffic") {
      call("GET","",null,"load");
      loadAudit(id);
    }
  }
  function preview(i, forReview = false) {
    const boxes = (i.edited?.boxes ?? (forReview ? i.target_boxes : i.boxes)).map(b => `<span class="sample-box" title="${esc(b.label)}" style="left:${100*(b.x-b.w/2)}%;top:${100*(b.y-b.h/2)}%;width:${100*b.w}%;height:${100*b.h}%"><b>${esc(b.label)}</b></span>`).join("");
    const annotation = dataset.requirement?.requirement.task_type === "object_detection"
      ? ` · ${i.target_boxes.length ? i.target_boxes.length+" bbox đúng lớp theo nhãn nguồn" : "Chưa có bbox lớp mục tiêu"}` : "";
    return `<figure><div class="sample-photo"><img loading="lazy" src="${base()}/images/${i.id}" alt="${esc(i.file)}">${boxes}</div>
      <figcaption>${esc(i.file)}${annotation}</figcaption></figure>`;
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
    return group.status === "accepted" && !group.info.startsWith("Đã lấy hết ảnh");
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
    collectionNote = "";
    try {
      while (!run.paused && counts().all < dataset.target) {
        const group = groups.find(g=>g.id===id);
        if (!group || !canCollect(group)) break;
        const previousImageCount = group.images.length;
        const previousAdmitted = counts().all;
        await call("POST","/"+id+"/collect",null,id);
        if (collection !== run) return;
        if (error) {
          retryRequest = () => collectToTarget(id);
          break;
        }
        const updated = groups.find(g=>g.id===id);
        if (!updated || !canCollect(updated)) break;
        if (counts().all <= previousAdmitted) {
          collectionNote = updated.images.length > previousImageCount
            ? "Đợt vừa rồi không có ảnh đúng lớp để thêm. Xem ảnh cần duyệt hoặc thử nguồn khác."
            : "Đợt vừa rồi chưa có ảnh mới. Bạn có thể thử lại hoặc chọn nguồn khác.";
          break;
        }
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
    const sample = groups.find(g => g.status === "sampled" && (readyImages(g).length || pendingImages(g).length));
    if (sample) return `<h3>Bước tiếp theo · Kiểm tra ảnh mẫu</h3><p>${readyImages(sample).length}/${sample.images.length} ảnh đúng lớp từ ${esc(sample.dataset)}. Kiểm tra kết quả trước khi đưa ảnh vào dataset.</p>
      <button class="button primary" data-jump="${sample.id}">Xem ${sample.images.length} ảnh mẫu</button>`;
    const needsReview = groups.find(g => g.status === "accepted" && pendingImages(g).length);
    if (needsReview) return `<h3>Ảnh đang chờ kiểm tra chủ đề</h3><p>${pendingImages(needsReview).length} ảnh chưa được tính vào mục tiêu.</p>
      <button class="button primary" data-jump="${needsReview.id}">Xem ảnh cần kiểm tra</button>`;
    const result = candidates.find(r => !groups.some(g => g.platform === r.platform && g.dataset === r.dataset_id));
    if (result && counts().all < dataset.target) return `<h3>Bước tiếp theo · Xem thử ảnh</h3>
      <p>Nguồn gợi ý: <strong>${esc(result.name)}</strong>. Kiểm tra lớp trên tối đa 5 ảnh mẫu trước khi thêm vào dataset.</p>
      <button class="button primary" data-sample-action="take" data-platform="${esc(result.platform)}" data-dataset="${esc(result.dataset_id)}" ${busy?"disabled":""}>${busy===result.dataset_id?"Đang tải và lọc ảnh mẫu…":"Lấy ảnh mẫu từ nguồn gợi ý"}</button>`;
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
  function sampleCard(i) {
    const {status, reason, matched_classes} = i.relevance;
    const classSelect = dataset.classes.length > 1 ?
      `<label>Lớp có trong ảnh<select data-relevance-class><option value="">Chọn lớp</option>
        ${dataset.classes.map(name=>`<option>${esc(name)}</option>`).join("")}</select></label>` : "";
    const reviewControls = status !== "matched" ?
      `${classSelect}<div class="workflow-actions">
        ${button("mark-relevance", "Xác nhận đúng lớp", `data-id="${i.id}" data-status="matched"`)}
        ${status === "needs_review" ? button("mark-relevance", "Đánh dấu sai lớp", `data-id="${i.id}" data-status="rejected"`) : ""}
      </div>` : "";
    return `<article class="sample-evidence" data-sample-image>${preview(i)}
      <p><span class="progress-status relevance-${status}" data-relevance-status="${status}">${relevanceLabels[status]}</span>
      ${matched_classes.length ? `<span class="small">${esc(matched_classes.join(", "))}</span>` : ""}</p>
      <p class="small muted">${esc(reason)}</p>
      ${reviewControls}
    </article>`;
  }

  function sourceEvidence(g) {
    const matched = readyImages(g).length;
    const pending = pendingImages(g).length;
    const remaining = Math.max(0, dataset.target - counts().all);
    const admissible = Math.min(matched, remaining);
    const shown = [...pendingImages(g), ...g.images.filter(i=>i.relevance.status !== "needs_review")];
    return `<section class="panel source-panel sample-group" id="sample-${g.id}">
      <h2>${esc(g.dataset)}</h2><p>${esc(g.info)} · ${({accepted:"Đã chọn nguồn",rejected:"Đã loại",sampled:"Chờ chọn nguồn"})[g.status]}</p>
      <p class="sample-summary"><strong>${matched}/${g.images.length} ảnh đúng lớp</strong>
        · ${g.images.length-matched-pending} sai lớp · ${pending} cần duyệt${g.status==="accepted" ? ` · ${admittedImages(g).length} đã đưa vào dataset` : ""}</p>
      <div class="sample-grid">${shown.slice(0,5).map(sampleCard).join("")}</div>
      ${shown.length>5 ? `<details class="sample-evidence-more"><summary>Xem ${shown.length-5} ảnh còn lại</summary><div class="sample-grid">${shown.slice(5).map(sampleCard).join("")}</div></details>` : ""}
      ${!g.images.length ? '<p>Nguồn này chưa cung cấp ảnh mẫu.</p>' : ""}
      ${!matched && pending ? '<p>Chỉ ảnh đúng lớp mới được đưa vào dataset. Bạn có thể duyệt tay các ảnh đang chờ.</p>' : ""}
      ${g.reason ? `<p>${esc(g.reason)}</p>` : ""}
      <div class="workflow-actions">
        ${admissible && g.status !== "accepted" ? button("accept",`Đưa ${admissible} ảnh vào dataset`,`data-id="${g.id}"`) : ""}
        ${pending ? button("recheck",busy===`recheck-${g.id}`?"Đang lọc lại…":"Lọc lại ảnh cần duyệt",`data-id="${g.id}"`) : ""}
        ${canCollect(g) && remaining ? collectButton(g) : ""}
        ${admittedImages(g).length ? '<a class="button primary" href="#review">Duyệt ảnh đã chọn</a>' : ""}
        ${!g.images.length ? button("take",busy===g.dataset?"Đang tải và lọc ảnh mẫu…":"Lấy lại mẫu",
          `data-platform="${esc(g.platform)}" data-dataset="${esc(g.dataset)}"`) : ""}
        ${!matched ? '<button class="button secondary" data-back-guide>Thử nguồn khác</button>' : ""}
        ${g.status !== "rejected" ? button("reject","Loại nguồn",`data-id="${g.id}"`) : ""}</div></section>`;
  }

  function evidence() {
    const stopped = collectionNote ? `<p class="phase-error" role="status">${esc(collectionNote)}</p>` : "";
    return notice()+stopped+groups.map(sourceEvidence).join("");
  }
  function startCollection() {
    if (window.agentRun) return `<a class="button primary" href="#agent">${window.agentRun.hasRun(dataset.id) ? "Mở lượt chạy của agent" : "Chạy agent thu thập"}</a>`;
    return dataset.plan ? '<a class="button primary" href="#sources">Chọn nguồn và lấy mẫu</a>' :
      '<button class="button primary" data-action="plan">Lập kế hoạch thu thập</button>';
  }
  function reviewGuide() {
    const {all,pending,verified} = counts();
    if (!all) return "";
    const images = groups.filter(g=>g.status==="accepted").flatMap(admittedImages);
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
    const accepted = groups.filter(g => g.status === "accepted" && admittedImages(g).length);
    const status = {pending:"Chờ duyệt",verified:"Đã kiểm tra",needs_edit:"Cần sửa nhãn",irrelevant:"Sai chủ đề"};
    return `<div class="heading"><h1>Kiểm tra ảnh và nhãn</h1></div>${notice()}${reviewGuide()}${accepted.length ? accepted.map(g =>
      `<section class="panel source-panel"><h2>${esc(g.dataset)}</h2><div class="sample-grid">${admittedImages(g).map(i =>
      `<article data-review-image id="review-${i.id}" tabindex="-1">${preview(i,true)}${annotationEditor(i)}<strong>${status[i.review]}</strong>
      <label>Ghi chú<input data-note="${i.id}" value="${esc(i.note)}" maxlength="500"></label>
      <p class="phase-error" data-annotation-error role="alert" hidden></p>
      <div class="workflow-actions">${Object.entries(status).filter(([key])=>key!=="pending" && (key!=="verified" || ["classification","object_detection"].includes(dataset.requirement.requirement.task_type))).map(([key,name])=>
      button("inspect",name,`data-id="${i.id}" data-status="${key}"`)).join("")}</div></article>`).join("")}</div></section>`).join("") :
      `<section class="panel source-panel"><h2>${loaded?"Chưa có ảnh được chọn":"Đang tải ảnh"}</h2><p>${dataset.plan?"Chọn nguồn, xem mẫu rồi đưa ảnh phù hợp vào hàng duyệt.":"Hãy lập kế hoạch thu thập cho yêu cầu đã lưu trước khi tìm ảnh."}</p>${startCollection()}</section>`}`;
  }
  document.addEventListener("click", async event => {
    if (event.target.closest("[data-back-guide]")) {
      const closestGroup = event.target.closest(".sample-group");
      const guide = document.querySelector("[aria-label='Tiến độ tìm nguồn']");
      const next = guide?.querySelector("[data-sample-action='take'], [data-action='plan']");
      const list = document.querySelector("#candidate-list");
      if (next) {
        next.focus();
        guide.scrollIntoView({block:"start"});
      } else if (list) {
        list.querySelector("button:not(:disabled), a")?.focus();
        list.scrollIntoView({block:"start"});
      } else {
        closestGroup?.scrollIntoView({block:"start"});
      }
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
    } else if (action === "recheck") {
      await call("POST","/"+id+"/recheck",null,"recheck-"+id);
      document.getElementById("sample-"+id)?.scrollIntoView();
    } else if (action === "mark-relevance") {
      const input = b.closest("[data-sample-image]").querySelector("[data-relevance-class]");
      const class_label = input?.value || null;
      if (status === "matched" && input && !class_label) {
        input.focus();
        toast("Chọn lớp mục tiêu có trong ảnh."); return;
      }
      const groupId = b.closest(".sample-group").id;
      await call("PUT","/images/"+id+"/relevance",{status,class_label},id);
      document.getElementById(groupId)?.scrollIntoView();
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
      if (status === "verified" && dataset.requirement.requirement.task_type === "object_detection") {
        const tolerance = 1e-6;
        const bad = annotation.boxes.some(({x,y,w,h}) => !(
          w > 0 && h > 0 && w <= 1 && h <= 1
          && x >= w/2-tolerance && x <= 1-w/2+tolerance
          && y >= h/2-tolerance && y <= 1-h/2+tolerance
        ));
        const alert = b.closest("article").querySelector("[data-annotation-error]");
        if (bad) {
          alert.textContent = "Khung phải nằm trong ảnh. Hãy chỉnh tâm hoặc kích thước.";
          alert.hidden = false;
          return;
        }
        alert.hidden = true;
      }
      await call("PUT","/images/"+id,{status,note,...annotation},id);
    } else {
      const reason = action === "reject" ? prompt("Lý do loại nguồn (có thể bỏ trống)", "") : "";
      if (reason !== null) await call("PUT","/"+id,{status:action==="accept"?"accepted":"rejected",reason},id);
    }
  });
  function experiment() {
    if (dataset.requirement?.requirement.task_type !== "object_detection") {
      return `<div class="heading"><h1>Kiểm định nhãn</h1></div><section class="panel source-panel"><h2>Báo cáo kiểm tra ảnh</h2>
        <p>${counts().verified} ảnh đã xác nhận nhãn · ${counts().pending} ảnh chờ duyệt.</p>
        ${counts().all?'<button class="button secondary" data-action="inspection-report">Xuất báo cáo kiểm định ảnh</button>':""}
        ${counts().all?'<a class="button primary" href="#review">Mở danh sách ảnh</a>':startCollection()}</section>`;
    }
    const ready = groups.some(g=>g.status==="accepted" && admittedImages(g).some(i=>i.review==="verified" && i.edited?.boxes?.length));
    const r=auditResult;
    const pct = v=>v==null?"Chưa xác định":new Intl.NumberFormat("vi-VN",{style:"percent",maximumFractionDigits:1}).format(v);
    return `<div class="heading"><h1>Đánh giá nhãn</h1></div><section class="panel source-panel"><h2>Đối chiếu bbox nguồn với nhãn đã duyệt</h2>
      <p>Mỗi khung nguồn thuộc lớp mục tiêu được ghép một lần với khung đã duyệt cùng lớp có IoU từ 0,5. Kết quả đo trên các ảnh đã duyệt của dataset này.</p>
      ${ready?'<button class="button primary" data-run-audit>Đánh giá bbox đã duyệt</button>':
      '<p>Cần ít nhất một ảnh đã kiểm tra lớp và bbox.</p>'}
      ${counts().all?'<a class="back-link" href="#review">Kiểm tra ảnh và nhãn</a>':startCollection()}
      ${r?.is_current === false ? '<p class="phase-error">Báo cáo cũ. Dữ liệu đã thay đổi, hãy đánh giá lại các ảnh còn được duyệt.</p>' : r?`<div><h3>Lần đánh giá đã lưu · ${esc(new Date(r.created_at).toLocaleString("vi-VN"))}</h3>
      <p>${r.images.length} ảnh · ${r.source_count} bbox nguồn · ${r.reference_count} bbox tham chiếu · ${r.matched} khớp</p>
      <p>Precision ${pct(r.precision)} · Recall ${pct(r.recall)}</p><button class="button secondary" data-audit-export>Xuất kết quả và dữ liệu đối chiếu</button></div>`:""}
      ${counts().all?'<button class="button secondary" data-action="inspection-report">Xuất báo cáo kiểm định ảnh</button>':""}</section>`;
  }
  document.addEventListener("click",async e=>{
    const exportButton = e.target.closest("[data-audit-export]");
    if (exportButton) {
      const id = owner;
      exportButton.disabled = true;
      const report = await loadAudit(id);
      if (owner === id && page === "experiments") {
        if (report?.is_current) download("doi-chieu-bbox.json",JSON.stringify(report,null,2),"application/json");
        else if (!report) toast("Chưa kiểm tra được phiên bản báo cáo. Hãy thử lại.");
      }
      exportButton.disabled = false;
      return;
    }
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
