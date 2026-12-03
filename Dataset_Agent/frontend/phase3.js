"use strict";

(() => {
  const sourceNames = {
    open_images: "Open Images", huggingface: "Hugging Face", roboflow: "Roboflow Universe",
    kaggle: "Kaggle", flickr: "Flickr", wikimedia: "Wikimedia Commons", laion: "LAION", web_crawl: "Web"
  };
  const statuses = {
    pending: "Chờ tìm", searching: "Đang tìm", completed: "Đã tìm", partial: "Còn truy vấn lỗi",
    failed: "Tìm chưa thành công", manual: "Tra cứu trên trang nguồn"
  };
  const esc = value => String(value ?? "").replace(/[&<>"']/g, char =>
    ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"}[char]));
  let requirementId;
  let snapshot;
  let loading = false;
  let starting = false;
  let error;
  let request;
  let pollTimer;
  let refreshAgain = false;

  const changed = () => window.dispatchEvent(new Event("sources-changed"));
  const resultCount = job => (job?.sources || []).reduce((total, source) => total + source.results.length, 0);

  function summary(datasetId) {
    if (datasetId !== requirementId) return null;
    const job = snapshot?.discovery;
    return {status: job?.stale ? "stale" : job?.status, results: resultCount(job), loading, error};
  }

  function metadataSignals(result) {
    const text = [result.name,result.description,...result.tags].join(" ").toLowerCase();
    const signals = [];
    if (/object.detection|bounding.box|yolo|coco|segmentation/.test(text)) signals.push("Mô tả có nhãn hình học");
    if (/image|images|photo|visual|ảnh/.test(text)) signals.push("Mô tả có ảnh");
    return signals;
  }

  function resultCard(result) {
    return `<li class="dataset-result">
      <div><h3>${esc(result.name)}</h3><p class="small">${metadataSignals(result).join(" · ") || "Chưa có bằng chứng về ảnh trong mô tả"}</p>
      ${result.description ? `<p class="small muted result-description">${esc(result.description)}</p>` : ""}
      <p class="small muted">Giấy phép · ${esc(result.license === "unknown" ? "Chưa có thông tin" : result.license)}</p>
      <p class="small muted">${esc(result.tags.slice(0, 5).join(" · "))}</p></div>
      ${window.samples?.candidate(result) || ""}
      <a class="button secondary" href="${esc(result.url)}" target="_blank" rel="noopener noreferrer">Mở dataset ↗</a>
    </li>`;
  }

  function sourceCard(source) {
    const manual = source.mode === "manual";
    const catalog = ["open_images","laion"].includes(source.source);
    const distinct = catalog ? source.links.slice(0,1) : source.links;
    const links = distinct.map(link =>
      `<a class="source-query" href="${esc(link.url)}" target="_blank" rel="noopener noreferrer">${catalog ? "Mở danh mục" : esc(link.query)} ↗</a>`).join("");
    const queries = manual ? `<div class="query-links">${links}</div>` :
      `<details class="source-queries"><summary>Truy vấn (${source.queries.length})</summary><div class="query-links">${links}</div></details>`;
    return `<article class="panel source-panel">
      <div class="source-title"><h2>${esc(sourceNames[source.source])}</h2>
      <span class="progress-status ${source.status === "completed" ? "done" : ""}">${statuses[source.status] || "Chờ tìm"}</span></div>
      ${manual ? '<p class="small muted">Chọn truy vấn để tìm tại trang nguồn.</p>' : ""}
      ${source.source === "open_images" ? '<p class="small muted">Mở danh mục Open Images và chọn lớp cần tìm.</p>' : ""}
      ${source.source === "laion" ? '<p class="small muted">Mở trang dự án để xem các tập dữ liệu và cách truy cập.</p>' : ""}
      ${!manual && source.status === "searching" ? `<p class="small" role="status">Đã xử lý ${source.completed_queries}/${source.queries.length} truy vấn.</p>` : ""}
      ${source.results.length ? `<ul class="dataset-results">${[...source.results].sort((a,b)=>metadataSignals(b).length-metadataSignals(a).length).map(resultCard).join("")}</ul>` : ""}
      ${source.status === "completed" && !source.results.length ? '<p class="muted">Chưa tìm thấy dataset. Thử truy vấn tại trang nguồn hoặc tạo lại kế hoạch.</p>' : ""}
      ${source.errors.length ? `<p class="phase-error">${source.errors.length} truy vấn lỗi. ${esc(source.errors[0].message)}</p>` : ""}
      ${queries}
    </article>`;
  }

  function render(dataset) {
    const heading = '<div class="heading"><div><a class="back-link" href="#overview">← Tổng quan</a><h1>Tìm nguồn dữ liệu</h1></div></div>';
    if (loading && !snapshot) return heading + '<section class="panel source-panel"><p role="status">Đang tải kế hoạch và tiến độ tìm nguồn…</p></section>';
    const errorNotice = error ? `<section class="panel source-panel"><p class="phase-error" role="alert">${esc(error)}</p>
      <button class="button secondary" data-source-refresh>Tải lại trạng thái</button></section>` : "";
    if (!snapshot) return heading + errorNotice;
    if (!snapshot.saved_plan) return heading + errorNotice +
      '<section class="panel source-panel"><h2>Duyệt kế hoạch trước khi tìm nguồn</h2><p class="muted">Kế hoạch xác định nguồn và truy vấn cho dataset.</p><button class="button primary" data-action="plan">Lập kế hoạch</button></section>';
    const job = snapshot.discovery;
    const busy = starting || (job?.status === "running" && !job.stale);
    const stale = job?.stale;
    const entries = [...(job && !stale ? job.sources : snapshot.sources)].sort((a,b) => Number(b.mode === "automatic") - Number(a.mode === "automatic"));
    const automatic = snapshot.sources.filter(source => source.mode === "automatic");
    const total = resultCount(job);
    let title = "Sẵn sàng tìm nguồn";
    let message = automatic.length
      ? `Tìm tự động trên ${automatic.map(item => sourceNames[item.source]).join(" và ")} theo kế hoạch đã duyệt.`
      : "Chọn các truy vấn bên dưới để tra cứu trên trang nguồn.";
    if (job?.status === "running") {
      title = "Đang tìm nguồn";
      message = "Bạn có thể về Tổng quan hoặc tải lại trang để xem tiếp tiến độ.";
    } else if (job?.status === "interrupted") {
      title = "Lượt tìm đã bị gián đoạn";
      message = "Kết quả đã tìm được vẫn được lưu. Chạy lại để tìm theo toàn bộ kế hoạch.";
    } else if (job?.status === "failed") {
      title = "Chưa tìm nguồn thành công";
      message = "Các truy vấn tự động gặp lỗi. Thử lại hoặc chọn truy vấn để mở trang nguồn.";
    } else if (job?.status === "completed" || job?.status === "partial") {
      title = total ? `Tìm được ${total} dataset ứng viên` : "Chưa tìm thấy dataset phù hợp";
      message = job.status === "partial" ? "Một số truy vấn gặp lỗi. Bạn có thể xem kết quả đã có hoặc tìm lại." :
        total ? "Chọn một ứng viên bên dưới để lấy ảnh mẫu và kiểm tra nhãn." : "Tạo lại kế hoạch với từ khóa khác hoặc tra cứu trên trang nguồn.";
    }
    if (stale) {
      title = "Kế hoạch đã thay đổi";
      message = "Chạy lượt tìm mới để dùng nguồn và từ khóa vừa lưu.";
    }
    const guide = !stale && total && ["completed","partial","interrupted"].includes(job?.status)
      ? window.samples?.nextStep(entries.filter(s=>s.mode==="automatic").flatMap(s=>s.results)
          .sort((a,b)=>metadataSignals(b).length-metadataSignals(a).length)) : "";
    const startLabel = stale ? "Tìm theo kế hoạch mới" : job && job.status !== "running" ? "Tìm lại nguồn" : "Bắt đầu tìm nguồn";
    const progress = job && !stale ? `<div class="source-progress">
      <label for="source-progress">Đã xử lý ${job.completed_queries}/${job.total_queries} truy vấn tự động</label>
      <progress id="source-progress" value="${job.completed_queries}" max="${Math.max(1, job.total_queries)}"></progress>
    </div>` : "";
    return heading + errorNotice + `<section class="panel source-panel" aria-label="Tiến độ tìm nguồn">
      <p class="phase-step">PHASE 3 · TÌM NGUỒN</p>
      <div role="status"><h2>${esc(title)}</h2></div>${guide || `<p class="muted">${esc(message)}</p>`}
      <p class="small muted">${esc(dataset.classes.join(", "))} · ${new Intl.NumberFormat("vi-VN").format(dataset.target)} ảnh mục tiêu</p>
      <p class="small">Tìm tự động: ${automatic.map(s=>sourceNames[s.source]).join(", ") || "Chưa có"} · ${entries.length-automatic.length} nền tảng tra cứu thủ công</p>
      ${progress}
      <div class="workflow-actions">
        ${total && !stale ? '<button class="button secondary" data-see>Xem danh sách nguồn</button>' : ""}
        ${automatic.length ? `<button class="button ${total && !stale ? "secondary" : "primary"}" data-source-start ${busy || loading ? "disabled" : ""}>${starting ? "Đang bắt đầu…" : busy ? "Đang tìm nguồn…" : startLabel}</button>` : ""}
        <button class="button secondary" data-action="plan">Xem kế hoạch</button><button class="button secondary" data-history>Lịch sử tìm</button>
        ${job && total && !stale ? '<button class="button secondary" data-source-export>Tải danh sách nguồn</button>' : ""}
        <a class="button secondary" href="#overview">Về Tổng quan</a>
      </div>
      ${job && total && !stale ? '<p class="small muted">Ứng viên được tìm từ metadata. Chất lượng ảnh và nhãn cần kiểm tra khi thu thập.</p>' : ""}
    </section>
    ${window.samples?.evidence() || ""}<div class="source-grid" id="candidate-list">${entries.map(sourceCard).join("")}</div>`;
  }

  async function showHistory() {
    const id=requirementId;
    try {
      const response=await fetch("/api/phase3/requirements/"+encodeURIComponent(id)+"/discovery/history");
      if(!response.ok) throw Error();
      const runs=await response.json();
      if(id!==requirementId) return;
      const dialog=document.createElement("dialog");
      dialog.innerHTML='<h2>Lịch sử các lượt tìm trước</h2>'+ (runs.length ? runs.map(r=>`<details><summary>${esc(new Date(r.started_at).toLocaleString("vi-VN"))} · ${resultCount(r)} ứng viên</summary>${r.sources.flatMap(s=>s.results).map(item=>`<p><a href="${esc(item.url)}" target="_blank" rel="noopener noreferrer">${esc(item.name)} ↗</a></p>`).join("")}</details>`).join("") : "<p>Đây là lượt tìm đầu tiên.</p>")+'<form method="dialog"><button class="button secondary">Đóng</button></form>';
      document.body.append(dialog);dialog.addEventListener("close",()=>dialog.remove(),{once:true});dialog.showModal();
    } catch {toast("Không tải được lịch sử tìm.");}
  }

  function schedulePoll() {
    clearTimeout(pollTimer);
    if (snapshot?.discovery?.status === "running") pollTimer = setTimeout(() => refresh(), 1000);
  }

  async function refresh() {
    if (request || !requirementId) return;
    const id = requirementId;
    const operation = new AbortController();
    request = operation;
    loading = true;
    error = null;
    changed();
    try {
      const response = await fetch(`/api/phase3/requirements/${encodeURIComponent(id)}/discovery`, {signal: operation.signal});
      const body = await response.json().catch(() => null);
      if (!response.ok) throw new Error(typeof body?.detail === "string" ? body.detail : "Chưa tải được tiến độ tìm nguồn.");
      if (!body) throw new Error("Máy chủ trả phản hồi không hợp lệ.");
      if (operation.signal.aborted) return;
      const previousPlan = snapshot?.saved_plan?.saved_at;
      snapshot = body;
      if (previousPlan !== body.saved_plan?.saved_at || !previousPlan) {
        window.dispatchEvent(new CustomEvent("phase2-loaded", {
          detail: {requirement_id: id, plan: body.saved_plan?.plan || null}
        }));
      }
      schedulePoll();
    } catch (failure) {
      if (operation.signal.aborted) return;
      error = failure instanceof TypeError ? "Không kết nối được máy chủ. Kiểm tra web đang chạy rồi thử lại." : failure.message;
    } finally {
      if (request === operation) {
        request = null;
        loading = false;
        changed();
        if (refreshAgain) {
          refreshAgain = false;
          refresh();
        }
      }
    }
  }

  function sync(dataset, force = false) {
    if (dataset.id === "traffic") {
      clearTimeout(pollTimer);
      request?.abort();
      request = null;
      requirementId = null;
      snapshot = null;
      return;
    }
    if (requirementId === dataset.id) {
      if (force) {
        if (request) refreshAgain = true;
        else refresh();
      }
      return;
    }
    clearTimeout(pollTimer);
    request?.abort();
    request = null;
    requirementId = dataset.id;
    snapshot = null;
    loading = false;
    starting = false;
    error = null;
    refreshAgain = false;
    refresh();
  }

  async function start() {
    if (request || starting || (snapshot?.discovery?.status === "running" && !snapshot.discovery.stale)) return;
    const operation = new AbortController();
    request = operation;
    starting = true;
    error = null;
    changed();
    try {
      const response = await fetch(`/api/phase3/requirements/${encodeURIComponent(requirementId)}/discovery`, {
        method: "POST", signal: operation.signal
      });
      const body = await response.json().catch(() => null);
      if (!response.ok) throw new Error(typeof body?.detail === "string" ? body.detail : "Chưa bắt đầu được lượt tìm. Hãy thử lại.");
      if (!body?.discovery) throw new Error("Máy chủ trả phản hồi không hợp lệ.");
      if (operation.signal.aborted) return;
      snapshot.discovery = body.discovery;
      schedulePoll();
    } catch (failure) {
      if (operation.signal.aborted) return;
      error = failure instanceof TypeError ? "Không kết nối được máy chủ. Kiểm tra kết nối rồi thử lại." : failure.message;
    } finally {
      if (request === operation) {
        request = null;
        starting = false;
        changed();
      }
    }
  }

  document.querySelector("#screen").addEventListener("click", event => {
    if (event.target.closest("[data-history]")) showHistory();
    if (event.target.closest("[data-see]")) document.querySelector("#candidate-list")?.scrollIntoView();
    if (event.target.closest("[data-source-refresh]")) refresh();
    if (event.target.closest("[data-source-start]")) start();
    if (event.target.closest("[data-source-export]") && snapshot?.discovery) {
      download("nguon-dataset.json", JSON.stringify(snapshot.discovery, null, 2), "application/json");
    }
  });
  window.addEventListener("phase2-saved", event => sync({id: event.detail.requirement_id}, true));
  window.addEventListener("focus", () => { if (requirementId) refresh(); });
  window.datasetSources = {render, sync, summary};
  changed();
})();

