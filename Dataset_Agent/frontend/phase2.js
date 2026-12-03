"use strict";

(() => {
  const modal = document.querySelector("#plan-dialog");
  const content = document.querySelector("#plan-content");
  const sources = {
    open_images: "Open Images", roboflow: "Roboflow Universe", huggingface: "Hugging Face",
    flickr: "Flickr", kaggle: "Kaggle", wikimedia: "Wikimedia Commons", laion: "LAION",
    web_crawl: "Tìm ảnh trên web"
  };
  const validation = {siglip:"SigLIP", clip:"CLIP", manual:"Thủ công", none:"Bỏ qua"};
  const labeling = {grounding_dino:"Grounding DINO", sam2:"SAM 2", classification_only:"Nhãn cấp ảnh", manual_keypoints:"Gán điểm mốc thủ công"};
  const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[c]));
  let endpoint;
  let draft;
  let current;
  let elapsedTimer;

  function render(body, actions = "") {
    clearInterval(elapsedTimer);
    content.innerHTML = `<header class="phase-header"><div><p class="phase-step">PHASE 2</p><h2 id="plan-title">Kế hoạch thu thập</h2></div>
      <button type="button" class="close" data-close aria-label="Đóng">×</button></header>${body}
      ${actions ? `<footer class="plan-actions">${actions}</footer>` : ""}`;
  }

  function showPlan(plan, saved) {
    const rows = plan.source_plans.map(item => `<li><strong>${esc(sources[item.source] || item.source)}</strong> · ${["kaggle","huggingface"].includes(item.source) ? "Tìm tự động" : "Tra cứu thủ công"}
      ${item.reason ? `<p class="small muted">${esc(item.reason)}</p>` : ""}
      <p class="small">${item.search_queries.map(esc).join(" · ")}</p></li>`).join("");
    render(`<p>${new Intl.NumberFormat("vi-VN").format(plan.target_images)} ảnh mục tiêu · ${saved ? "Đã lưu" : "Bản đề xuất"}</p>
      <ol class="plan-sources" aria-label="Nguồn theo thứ tự ưu tiên">${rows}</ol>
      <p class="small"><strong>Lọc ảnh</strong> ${esc(validation[plan.validation_strategy] || plan.validation_strategy)} ·
      <strong>Gán nhãn</strong> ${esc(labeling[plan.labeling_strategy] || plan.labeling_strategy)}</p>
      <p class="small muted">${plan.crawl_as_fallback ? "Crawl web nếu các nguồn ưu tiên chưa đủ ảnh." : "Ưu tiên các nguồn trong danh sách."}</p>
      ${plan.planner_notes ? `<p class="small muted">${esc(plan.planner_notes)}</p>` : ""}
      <p class="small muted">Sau khi tìm được ứng viên, lấy mẫu để kiểm tra tệp ảnh và nhãn.</p>
      <p id="plan-error" class="phase-error" role="alert" hidden></p>`,
      `<button class="button secondary" type="button" data-generate>Tạo lại kế hoạch</button>
      ${saved ? '<button class="button primary" type="button" data-next>Tiếp tục tìm nguồn</button>' : '<button class="button primary" type="button" data-save>Xác nhận và lưu</button>'}`);
  }

  async function call(method, url, body, next, retry) {
    const operation = new AbortController();
    current = operation;
    try {
      const response = await fetch(url, {
        method, signal: operation.signal,
        ...(body ? {headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)} : {})
      });
      const data = await response.json().catch(() => null);
      if (!response.ok) throw new Error(typeof data?.detail === "string" ? data.detail :
        response.status >= 500 ? "Máy chủ gặp lỗi khi xử lý kế hoạch." : "Kế hoạch không hợp lệ.");
      if (!data) throw new Error("Máy chủ trả phản hồi không hợp lệ.");
      if (!operation.signal.aborted && modal.open) next(data);
    } catch (error) {
      if (operation.signal.aborted || !modal.open) return;
      const message = error instanceof TypeError ? "Không kết nối được máy chủ Dataset Agent." : error.message;
      if (retry === "save") {
        const alert = content.querySelector("#plan-error");
        alert.textContent = message;
        alert.hidden = false;
        const button = content.querySelector("[data-save]");
        button.disabled = false;
        button.textContent = "Xác nhận và lưu";
      } else {
        const action = retry === "load" ? "data-load" : "data-generate";
        render(`<p class="phase-error" role="alert">${esc(message)}</p>`,
          `<button class="button primary" type="button" ${action}>Thử lại</button>`);
      }
    } finally {
      if (current === operation) current = null;
    }
  }

  function generate() {
    render(`<div class="plan-progress">
      <p id="plan-progress-label" role="status">Đang lập kế hoạch bằng NVIDIA NIM…</p>
      <progress aria-labelledby="plan-progress-label"></progress>
      <p class="small muted">Đã chờ <span data-elapsed>0</span> giây</p>
    </div>`);
    const startedAt = performance.now();
    const elapsed = content.querySelector("[data-elapsed]");
    elapsedTimer = setInterval(() => {
      elapsed.textContent = Math.floor((performance.now() - startedAt) / 1000);
    }, 1000);
    call("POST", endpoint + "/draft", null, data => {
      draft = data.plan;
      showPlan(draft, false);
    }, "draft");
  }

  function load() {
    render('<p role="status">Đang kiểm tra kế hoạch đã lưu…</p>');
    call("GET", endpoint, null, data => {
      if (data.saved) {
        window.dispatchEvent(new CustomEvent("phase2-loaded", {detail:data.saved}));
        showPlan(data.saved.plan, true);
      } else generate();
    }, "load");
  }

  window.addEventListener("open-phase2", event => {
    endpoint = `/api/phase2/requirements/${encodeURIComponent(event.detail.id)}/plan`;
    draft = null;
    modal.showModal();
    load();
  });
  content.addEventListener("click", event => {
    if (event.target.closest("[data-close]")) modal.close();
    if (current) return;
    if (event.target.closest("[data-next]")) {
      modal.close();
      window.dispatchEvent(new Event("open-sources"));
      return;
    }
    if (event.target.closest("[data-load]")) load();
    if (event.target.closest("[data-generate]")) generate();
    const save = event.target.closest("[data-save]");
    if (!save || !draft) return;
    content.querySelector("#plan-error").hidden = true;
    save.disabled = true;
    save.textContent = "Đang lưu…";
    call("PUT", endpoint, draft, data => {
      showPlan(data.saved.plan, true);
      window.dispatchEvent(new CustomEvent("phase2-saved", {detail:data.saved}));
    }, "save");
  });
  modal.addEventListener("close", () => {
    clearInterval(elapsedTimer);
    current?.abort();
    current = null;
  });
})();
