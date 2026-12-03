"use strict";

function boxEditorRow(b, classes) {
  const opts = classes.map(c => `<option ${c===b.label?"selected":""}>${escape(c)}</option>`).join("");
  const coords = ["x","y","w","h"].map((field,j)=>`<label>${["Tâm X","Tâm Y","Rộng","Cao"][j]} (%)
    <input type="number" step="any" min="0" max="100" data-coord="${field}" value="${Number((b[field]*100).toFixed(5))}"></label>`).join("");
  return `<fieldset data-box-row><legend>Khung đối tượng</legend><label>Lớp nguồn · ${escape(b.label)}
    <select data-box-label><option value="">Chọn lớp mục tiêu</option>${opts}</select></label><div class="coordinates">${coords}</div>
    <button type="button" data-remove-box>Bỏ khung</button></fieldset>`;
}

function annotationEditor(i) {
  const type = dataset.requirement?.requirement.task_type;
  if (type === "classification") return `<label>Nhãn cấp ảnh<select data-class-label><option value="">Chọn lớp</option>
    ${dataset.classes.map(c=>`<option ${(i.edited?.class_label ?? (i.relevance.matched_classes.length === 1 ? i.relevance.matched_classes[0] : null))===c?"selected":""}>${escape(c)}</option>`).join("")}</select></label>`;
  if (type !== "object_detection") return "<p>Có thể loại ảnh sai chủ đề hoặc ghi nhận nhãn cần sửa. Công cụ sửa mask và điểm mốc chưa khả dụng.</p>";
  return `<details><summary>Kiểm tra lớp và chỉnh bbox</summary><div data-box-rows>
    ${(i.edited?.boxes ?? i.target_boxes).map(b=>boxEditorRow(b,dataset.classes)).join("")}</div><button type="button" data-add-box>Thêm khung</button></details>`;
}

function editedAnnotation(article) {
  return {class_label:article.querySelector("[data-class-label]")?.value || null,
    boxes: Array.from(article.querySelectorAll("[data-box-row]")).map(row => {
      const b = {label:row.querySelector("[data-box-label]").value};
      for (const input of row.querySelectorAll("[data-coord]")) b[input.dataset.coord] = input.valueAsNumber/100;
      return b;
    })};
}

function syncOverlay(article) {
  const photo = article.querySelector(".sample-photo");
  photo.querySelectorAll(".sample-box").forEach(b=>b.remove());
  for (const b of editedAnnotation(article).boxes) {
    const box = document.createElement("span");
    box.className="sample-box";
    Object.assign(box.style,{left:100*(b.x-b.w/2)+"%",top:100*(b.y-b.h/2)+"%",width:100*b.w+"%",height:100*b.h+"%"});
    box.textContent=b.label; photo.append(box);
  }
}
document.addEventListener("input", event => {
  if(event.target.closest("[data-box-row]")) syncOverlay(event.target.closest("article"));
});
document.addEventListener("click", event => {
  const article = event.target.closest("[data-review-image]");
  if (!article) return;
  if (event.target.closest("[data-add-box]")) article.querySelector("[data-box-rows]").insertAdjacentHTML("beforeend",
    boxEditorRow({label:dataset.classes[0],x:0.5,y:0.5,w:0.5,h:0.5},dataset.classes));
  else if(event.target.closest("[data-remove-box]")) event.target.closest("fieldset").remove();
  else return;
  syncOverlay(article);
});
