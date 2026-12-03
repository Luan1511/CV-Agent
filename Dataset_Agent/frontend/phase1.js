"use strict";

(() => {
  const modal = document.querySelector("#create-dialog");
  const content = document.querySelector("#phase1-content");
  const types = {
    object_detection: ["Phát hiện đối tượng", "Bounding box", "bbox", ["COCO", "YOLO"]],
    classification: ["Phân loại ảnh", "Nhãn cấp ảnh", "class_label", ["CSV", "ImageFolder"]],
    segmentation: ["Phân đoạn đối tượng", "Đa giác", "polygon", ["COCO", "YOLO"]],
    keypoint: ["Phát hiện điểm mốc", "Điểm mốc", "keypoint", ["COCO", "YOLO"]]
  };
  window.phase1TaskName = type => types[type]?.[0] || type;
  const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[c]));
  const languages = {
    en: "Tiếng Anh", vi: "Tiếng Việt", zh: "Tiếng Trung", ja: "Tiếng Nhật", ko: "Tiếng Hàn",
    es: "Tiếng Tây Ban Nha", fr: "Tiếng Pháp", de: "Tiếng Đức", ru: "Tiếng Nga", ar: "Tiếng Ả Rập"
  };
  const sources = {
    huggingface: "Hugging Face", roboflow: "Roboflow", open_images: "Open Images", kaggle: "Kaggle",
    wikimedia: "Wikimedia Commons", flickr: "Flickr", laion: "LAION", web_crawl: "Tìm ảnh trên web"
  };
  let request = "";
  let searchMode = "auto";
  let clarification = [];
  let context = [];
  let result;
  let pending = null;

  const heading = (title, step) => `<header class="phase-header"><div><p class="phase-step">PHASE 1 · ${step}</p><h2 id="dialog-title">${title}</h2></div><button type="button" class="close" data-close aria-label="Đóng">×</button></header>`;
  const message = () => '<p class="phase-error" role="alert" hidden></p>';
  const inputList = value => value.split(",").map(word => word.trim()).filter(Boolean);
  const combinedRequest = entries => [request, ...entries].join("\n\n");

  function renderRequest() {
    content.innerHTML = `<form id="phase1-request">
      ${heading("Tạo dataset","YÊU CẦU")}
      <label for="phase1-description">Bạn muốn xây dựng dataset gì?</label>
      <textarea id="phase1-description" name="request" minlength="3" maxlength="3500" rows="5" required placeholder="Ví dụ: Tạo dataset 1.500 ảnh để phát hiện ô tô, xe máy và xe buýt trên đường phố Việt Nam.">${esc(request)}</textarea>
      <p class="small muted">Mô tả bài toán, các lớp và số ảnh mục tiêu nếu bạn đã biết.</p>
      <label>Phạm vi tìm ảnh
        <select name="search_mode">
          <option value="auto" ${searchMode==="auto"?"selected":""}>Tự động theo chủ đề và số lượng</option>
          <option value="focused" ${searchMode==="focused"?"selected":""}>Gọn cho chủ đề phổ biến</option>
          <option value="expanded" ${searchMode==="expanded"?"selected":""}>Mở rộng cho dữ liệu hiếm</option>
        </select>
      </label>
      ${message()}
      <footer><button type="button" class="button secondary" data-close>Hủy</button><button class="button primary" type="submit">Phân tích yêu cầu</button></footer>
    </form>`;
  }

  function renderClarification() {
    const items = clarification.map((question, index) => `<label>${esc(question)}
      <input name="answer${index}" required maxlength="800" autocomplete="off">
    </label>`).join("");
    content.innerHTML = `<form id="phase1-clarify">
      ${heading("Làm rõ yêu cầu","LÀM RÕ")}
      ${items}${message()}
      <footer><button type="button" class="button secondary" data-back>Sửa yêu cầu</button><button class="button primary" type="submit">Phân tích lại</button></footer>
    </form>`;
  }

  function keywordRow(code, values = []) {
    return `<label>${languages[code] || "Chưa phân nhóm"}<input data-language="${code}" value="${esc(values.join(", "))}"></label>`;
  }

  function renderReview() {
    const req = result.requirement;
    const groups = Object.keys(req.search_keywords_by_language || {}).length
      ? req.search_keywords_by_language : {und:req.search_keywords};
    const rows = Object.entries(groups).map(([code, values]) => keywordRow(code, values)).join("");
    const sourceList = (req.suggested_sources || []).map(source => sources[source]).filter(Boolean);
    const name = req.classes.map(c => c.replace(/_/g," ")).join(", ").slice(0,80);
    const options = Object.entries(types).map(([value,[label]])=>`<option value="${value}" ${value===req.task_type?"selected":""}>${label}</option>`).join("");
    content.innerHTML = `<form id="phase1-review">
      ${heading("Xác nhận yêu cầu","KIỂM TRA")}
      <p class="small muted">Kiểm tra đề xuất của Agent và chỉnh thông tin trước khi lưu.</p>
      <label>Tên dataset<input name="name" required maxlength="80" value="${esc(name)}"></label>
      <div class="form-row">
        <label>Bài toán<select name="task">${options}</select></label>
        <label>Kiểu nhãn<input name="annotation" readonly></label>
      </div>
      <label>Lớp mục tiêu <span>Phân cách bằng dấu phẩy</span><input name="classes" required value="${esc(req.classes.join(", "))}"></label>
      <div class="form-row">
        <label>Tổng ảnh mục tiêu<input name="target" type="number" min="100" max="1000000" required value="${req.target_images}"></label>
        <label>Định dạng xuất<select name="format"></select></label>
      </div>
      <label>Mô tả chuẩn hóa<textarea name="description" rows="2" maxlength="4000">${esc(req.description)}</textarea></label>
      <fieldset class="phase-keywords">
        <legend>Từ khóa tìm ảnh theo ngôn ngữ</legend>
        <p class="small muted">${req.search_scope==="expanded"?"Tìm mở rộng":"Tìm gọn"} · Phân cách từ khóa bằng dấu phẩy</p>
        <div class="keyword-rows">${rows}</div>
        <div class="form-row">
          <label>Ngôn ngữ bổ sung<select name="extra_language">${Object.entries(languages).map(([code,name])=>`<option value="${code}">${name}</option>`).join("")}</select></label>
          <button class="button secondary add-language" type="button" data-add-language>Thêm ngôn ngữ</button>
        </div>
        ${sourceList.length?`<p class="small muted">Nguồn gợi ý · ${sourceList.join(" · ")}</p>`:""}
      </fieldset>
      ${message()}
      <footer><button type="button" class="button secondary" data-back>Sửa yêu cầu</button><button class="button primary" type="submit">Xác nhận và lưu</button></footer>
    </form>`;
    syncTask(result.output_format);
  }

  function syncTask(preferred) {
    const fields = content.querySelector("form").elements;
    const [, label, , formats] = types[fields.task.value];
    fields.annotation.value = label;
    fields.format.replaceChildren(...formats.map(format => new Option(format === "ImageFolder" ? "Thư mục theo lớp" : format, format)));
    if (formats.includes(preferred)) fields.format.value = preferred;
  }

  function showError(form, text) {
    const error = form.querySelector(".phase-error");
    error.textContent = text;
    error.hidden = false;
  }

  function serverError(detail) {
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail) && detail[0]?.msg) return detail[0].msg.replace(/^Value error, /, "");
    return "Yêu cầu chưa được xử lý. Hãy thử lại.";
  }

  async function send(form, endpoint, data, next) {
    const button = form.querySelector('[type="submit"]');
    const label = button.textContent;
    const operation = new AbortController();
    pending = operation;
    button.disabled = true;
    button.textContent = endpoint === "analyze" ? "Đang phân tích…" : "Đang lưu…";
    form.querySelector(".phase-error").hidden = true;
    try {
      const response = await fetch(`/api/phase1/${endpoint}`, {
        method:"POST", headers:{"Content-Type":"application/json"},
        body:JSON.stringify(data), signal:operation.signal
      });
      const body = await response.json().catch(()=>null);
      if (!response.ok) throw new Error(serverError(body?.detail));
      if (!body) throw new Error("Máy chủ trả phản hồi không hợp lệ.");
      if (!operation.signal.aborted && modal.open) next(body);
    } catch (error) {
      if (!operation.signal.aborted) showError(form, error instanceof TypeError ? "Không kết nối được máy chủ Dataset Agent." : error.message);
    } finally {
      if (pending === operation) pending = null;
      button.disabled = false;
      button.textContent = label;
    }
  }

  function showResult(body) {
    if (body.status === "clarification_needed") {
      clarification = body.questions;
      renderClarification();
    } else {
      result = body;
      renderReview();
    }
  }

  content.addEventListener("click", event => {
    if (event.target.closest("[data-add-language]")) {
      const form = content.querySelector("#phase1-review");
      const code = form.elements.extra_language.value;
      let input = form.querySelector(`[data-language="${code}"]`);
      if (!input) {
        form.querySelector(".keyword-rows").insertAdjacentHTML("beforeend", keywordRow(code));
        input = form.querySelector(`[data-language="${code}"]`);
      }
      input.focus();
    }
    if (event.target.closest("[data-close]")) modal.close();
    if (event.target.closest("[data-back]")) {
      pending?.abort();
      context = [];
      renderRequest();
    }
  });
  content.addEventListener("change", event => {
    if (event.target.name === "task") syncTask();
  });
  content.addEventListener("submit", event => {
    event.preventDefault();
    if (pending) return;
    const form = event.target;
    const fields = new FormData(form);
    if (form.id === "phase1-request") {
      request = fields.get("request").trim();
      searchMode = fields.get("search_mode");
      if (request.length < 3) return showError(form, "Nhập ít nhất 3 ký tự.");
      context = [];
      send(form,"analyze",{user_request:request, search_mode:searchMode},showResult);
    } else if (form.id === "phase1-clarify") {
      const answers = clarification.map((question,index)=>[question,fields.get(`answer${index}`).trim()]);
      if (answers.some(([,answer])=>!answer)) return showError(form,"Hãy trả lời tất cả câu hỏi.");
      const newContext = [...context, ...answers.map(([question,answer])=>`${question}\n${answer}`)];
      const user_request = combinedRequest(newContext);
      if (user_request.length > 4000) return showError(form,"Yêu cầu và câu trả lời vượt 4.000 ký tự. Hãy rút gọn yêu cầu.");
      send(form,"analyze",{user_request, search_mode:searchMode},body=>{ context = newContext; showResult(body); });
    } else if (form.id === "phase1-review") {
      const task_type = fields.get("task");
      const classes = inputList(fields.get("classes"));
      const name = fields.get("name").trim();
      if (!name || !classes.length) return showError(form,"Nhập tên dataset và ít nhất một lớp.");
      const groups = Object.fromEntries(Array.from(form.querySelectorAll("[data-language]"), input =>
        [input.dataset.language, inputList(input.value)]
      ).filter(([,values]) => values.length));
      const keywords = Object.values(groups).flat();
      if (!keywords.length) return showError(form,"Nhập ít nhất một từ khóa tìm ảnh.");
      const requirement = {
        ...result.requirement, task_type, classes, annotation_type:types[task_type][2],
        target_images:Number(fields.get("target")), description:fields.get("description").trim(),
        search_keywords:keywords, search_keywords_by_language:groups
      };
      send(form,"requirements",{name, output_format:fields.get("format"), user_request:combinedRequest(context), search_mode:searchMode, requirement},record=>{
        modal.close();
        window.dispatchEvent(new CustomEvent("phase1-confirmed",{detail:record}));
      });
    }
  });
  modal.addEventListener("close",()=>pending?.abort());
  window.addEventListener("open-phase1",()=>{
    request = "";
    searchMode = "auto";
    context = [];
    renderRequest();
    modal.showModal();
  });
})();
