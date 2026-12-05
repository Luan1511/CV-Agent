# CV-Agent: kế hoạch, kiến trúc và thực nghiệm

## Mục tiêu

Từ một yêu cầu bằng lời ("dataset phát hiện xe máy, 100 ảnh"), agent tự tìm nguồn, kiểm chứng,
thu thập, lọc, gán nhãn và xuất một dataset có phiên bản. Người dùng chỉ phải quyết định khi
agent không tự quyết được, và chỉ duyệt những ảnh mà hai bộ phát hiện không đồng ý với nhau.

## Câu hỏi nghiên cứu (chốt 05/12/2026)

Đề tài: *nhãn tự động từ foundation model sai ở đâu, và lỗi đó hại các họ detector khác nhau
đến mức nào?* Thiết kế, cách chạy và giả thuyết chi tiết: [`research/README.md`](../research/README.md).

| | Câu hỏi | Vì sao chưa đoán được kết quả |
|---|---|---|
| **RQ-A** | Lọc nhãn bằng đồng thuận nhiều model (6 labeler, 5 họ) có làm dataset tốt hơn không, và chính sách tối ưu có phụ thuộc vào họ detector được huấn luyện không? Thêm labeler có luôn giúp không? | Đồng thuận giảm lỗi thừa khung nhưng đổi thành lỗi sót khung và lệch về vật dễ; labeler sai tương quan có thể củng cố lỗi chung |
| **RQ-B** | Mỗi họ detector (two-stage / one-stage / transformer) nhạy với loại lỗi nhãn nào nhất (sót, thừa, lệch khung, sai lớp)? | Ba cơ chế gán nhãn khi học (lấy mẫu IoU, TAL+DFL, Hungarian 1–1) có lý do để phản ứng khác nhau; nếu thứ tự giữ nguyên thì đó là quy tắc chung |

Ba RQ cũ được giữ làm **đánh giá hệ thống**: tìm nguồn có kiểm chứng (P@5, nDCG@5 —
`evals/source_search/`), duyệt theo độ bất đồng (thành phần ứng dụng của RQ-A/RQ-B), và huấn
luyện trên dataset agent trong Lab.

COCO **val2017** chỉ dùng để kiểm tra (Lab và `research/`). Agent chỉ lấy ảnh từ COCO
**train2017**, nên không có rò rỉ giữa dữ liệu thu thập và tập kiểm tra.

## Luồng của agent

```
yêu cầu ─► phân tích (LLM: lớp, task, class_terms: tên chuẩn EN, đồng nghĩa, tên địa phương, nghĩa cần tránh)
        ─► khám phá nguồn
             1. ontology tham chiếu: COCO train2017, Open Images V7 (nhãn đầy đủ)
             2. Hugging Face + Kaggle: truy vấn theo tên chuẩn → xếp sơ bộ theo metadata
             3. kiểm tra top K: schema/tệp, đọc tên lớp (data.yaml, COCO JSON, ClassLabel, thư mục),
                khớp tên lớp CHÍNH XÁC (không khớp chuỗi con: "motorcycle helmet" ≠ motorcycle)
             4. ảnh web có giấy phép mở: Openverse, Wikimedia (mỗi truy vấn là một nguồn)
             5. probe: tải 8 ảnh/nguồn, kiểm tra liên quan (SigLIP → GDINO), chấm điểm lại
        ─► vòng lặp thu thập (src/agent/runner.py)
             chọn nguồn (điểm × mức thiếu của lớp, phạt nguồn chiếm > 60%)
             ─► tải lô ─► lọc chất lượng (kích thước, độ nét, độ sáng)
             ─► khử trùng (SHA-256 + pHash, Hamming ≤ 6)
             ─► kiểm tra liên quan (ảnh chưa có nhãn)
             ─► gán nhãn: nhãn nguồn đã ánh xạ | đồng thuận GDINO+OWLv2 | hàng đợi duyệt
             ─► bỏ nguồn có hiệu suất < 15% ─► đủ chỉ tiêu? ─► hết nguồn → lập lại kế hoạch (LLM, tối đa 2 lần)
        ─► xuất phiên bản: COCO/YOLO/CSV/ImageFolder + manifest.json (nguồn, giấy phép, cách gán nhãn),
             chia 70/15/15 theo nhóm (nguồn + pHash thô) để ảnh gần giống không nằm ở cả train và test
```

Mọi bước được ghi vào SQLite (`data/agent/runs.sqlite3`) nên có thể tạm dừng, tiếp tục và khôi
phục sau khi khởi động lại máy chủ. Ảnh lưu theo địa chỉ nội dung `data/datasets/{run}/images/`.

Mức tự chủ: `auto` (mặc định, chỉ dừng khi hết ngân sách/nguồn) hoặc `ask` (hỏi trước khi thu
thập và khi hết nguồn).

## Mã nguồn

| Thư mục | Nội dung |
|---|---|
| `src/core/terms.py` | Tên lớp, đồng nghĩa, khớp nhãn chính xác, truy vấn theo nền tảng |
| `src/sources/` | Adapter HF, Kaggle, tham chiếu (COCO/OI), ảnh web; chấm điểm; khám phá |
| `src/vision/` | Hộp (box), chất lượng, pHash, SigLIP, GDINO + OWLv2, khóa GPU |
| `src/agent/` | Spec, store, runner, labeling, coverage, replan, export |
| `src/api/runs.py` | API: tạo/tạm dừng/tiếp tục/dừng run, SSE sự kiện, duyệt ảnh, phiên bản, `/api/runs/versions` cho Lab |
| `frontend/agent-run.js`, `agent.css` | Màn “Agent thu thập”: tạo run, tiến độ, nhật ký trực tiếp, hộp quyết định, hàng đợi duyệt, phiên bản |
| `evals/` | Bộ đánh giá RQ2, hiệu chỉnh mô hình thị giác |
| `legacy/` | Code CLI cũ không được giao diện web dùng (giữ để tham khảo) |

## Hiệu chỉnh thị giác (COCO train2017, 60 ảnh dương / 60 ảnh âm khó)

`python -m evals.vision_calibration --n 60 --detectors`

| Thành phần | Kết quả |
|---|---|
| GDINO tiny (ngưỡng 0.35) | precision 0.89, recall 0.82 (IoU 0.5) |
| OWLv2 base (ngưỡng 0.25) | precision 0.64, recall 0.85 |
| SigLIP toàn ảnh, ngưỡng 0.005 | recall 35/60, nhận nhầm 1/60 (bỏ sót vật thể nhỏ trong cảnh) |
| SigLIP → GDINO (2 tầng) | recall 59/60, nhận nhầm 5/60 |

Ảnh âm là ảnh có xe đạp/ô tô/chó/người nhưng không có xe máy, nên đây là trường hợp khó.

## Chạy

```
shared/dev/run-tests.sh                       # test trong Docker có GPU
shared/dev/run-dev.sh                         # máy chủ dev ở 127.0.0.1:8767 (dữ liệu shared/dev-data)
shared/dev/run-py.sh -m evals.source_search.run_eval --out evals/source_search/runs/v1
shared/dev/run-py.sh -m evals.source_search.report evals/source_search/runs/v1
```

`evals/source_search/judgments.json` là bảng chấm. Điểm `auto-prelim` được sinh từ bằng chứng
kiểm tra và **cần người duyệt lại**: đặt `"by": "human"` cho dòng đã xác nhận rồi chạy lại `report`.

## Kết quả đến hết GĐ2 (04/12/2026, RTX 5060 Ti)

### RQ2 — tìm nguồn (`evals/source_search/runs/v2/report.md`)

| Hệ thống | P@5 strict | P@5 lenient | nDCG@5 | Không dùng được | Success@5 |
|---|---|---|---|---|---|
| baseline (tìm kiếm cũ) | 0.15 | 0.38 | 0.23 | 0.62 | 0.42 |
| search_prior (truy vấn mới, chưa kiểm tra) | 0.18 | 0.60 | 0.33 | 0.40 | 0.42 |
| no_probe (+ kiểm tra schema/nhãn) | 0.62 | 0.95 | 0.96 | 0.00 | 0.75 |
| full (+ tải thử ảnh) | 0.63 | 0.93 | 0.97 | 0.00 | 0.75 |
| full_no_ref (bỏ COCO/Open Images) | 0.55 | 0.93 | 0.92 | 0.00 | 0.75 |

Lưu ý khi đọc:
* Điểm chấm hiện là **sơ bộ tự động** dựa trên bằng chứng kiểm tra; vì hệ thống mới xếp hạng bằng
  chính loại bằng chứng này, con số đang thiên vị có lợi cho nó cho tới khi người chấm lại.
* Phần lớn lợi ích đến từ bước kiểm tra schema/nhãn. Probe gần như không đổi P@5; giá trị của nó
  là loại nguồn không tải được (ví dụ dataset Kaggle trả 404 khi tải từng tệp) trước khi thu thập.
* r10–r12 (nón lá, xe ba gác, chó Phú Quốc) không có dataset gán nhãn công khai; agent dùng ảnh
  web + tự gán nhãn, nên P@5 strict = 0 là đúng thực tế.
* API của HF/Kaggle thay đổi theo thời gian; mỗi lần chạy lưu snapshot riêng (`runs/v1`, `runs/v2`).
* v1 → v2: sửa lỗi truy vấn "pho" khớp "photos" (HF tìm chuỗi con) làm lọt dataset đúng ra ngoài.

### End-to-end (máy chủ dev, không duyệt tay)

| Yêu cầu | Thời gian | Kết quả |
|---|---|---|
| motorcycle, 100 ảnh, COCO | 90 s | 104 ảnh nhận (COCO train2017 56, Open Images 48), 0 chờ duyệt; v1 train/val/test 68/20/16 |
| nón lá, 100 ảnh, YOLO | 6 phút | 102 ảnh tự nhận, 116 chờ duyệt, 22 loại; 241 ảnh tải từ Openverse/Wikimedia |

Với nón lá, 59/116 ảnh chờ duyệt là do GDINO thấy 1 nón còn OWLv2 không thấy: OWLv2 yếu với vật
thể hiếm. Đây là đánh đổi công duyệt ↔ độ đúng nhãn mà RQ1 sẽ đo.

## Giao diện (GĐ3)

Luồng chính của người dùng: **Tạo dataset → Agent thu thập → (duyệt ảnh nếu có) → Phiên bản → Lab**.
Luồng cũ (lập kế hoạch, tìm nguồn thủ công) vẫn giữ ở mục “Tìm nguồn (thủ công)”.

* **Tổng quan**: thẻ “Bước tiếp theo” mời chạy agent hoặc mở lượt chạy gần nhất; số liệu lấy từ run (ảnh nhận / chờ duyệt / bị loại).
* **Agent thu thập** (`#agent`): form cấu hình (số ảnh, định dạng, ngân sách phút, mức tự chủ, loại nguồn, tự gán nhãn);
  trạng thái + Tạm dừng / Tiếp tục / Dừng; độ phủ theo lớp (đã nhận + chờ duyệt); nhật ký trực tiếp qua SSE
  (ẩn chi tiết kiểm tra nguồn mặc định); bảng nguồn (điểm, trạng thái, tải/nhận/loại); hộp quyết định khi agent hỏi.
* **Duyệt ảnh**: xếp theo độ bất đồng GDINO–OWLv2; xóa khung, vẽ khung mới, đổi lớp, Nhận/Loại; phím tắt
  A/R/D/Delete/↑↓. Có thể lọc “Đã nhận” / “Đã loại” để kiểm tra chéo ngẫu nhiên. `#review` tự mở hàng đợi này khi dataset có run.
* **Phiên bản**: xuất phiên bản mới (khi run tạm dừng/kết thúc), tải .zip, “Huấn luyện trong Lab” (bản COCO/YOLO phát hiện đối tượng).
* **Lab**: nguồn nhãn train “Dataset do agent tạo” → chọn phiên bản; train dùng mọi ảnh của phiên bản, validation/test
  là 15% + 15% COCO val2017 với nhãn gốc. Máy chủ kiểm tra phiên bản (tồn tại, detection, COCO/YOLO, có lớp xe máy) trước khi dùng GPU.

Kiểm tra thực tế trên máy chủ dev (05/12/2026):

| Kịch bản | Kết quả |
|---|---|
| Run mới 30 ảnh, chỉ COCO/Open Images, chế độ tự động | 23 s, 32 ảnh nhận, v1 COCO tự xuất; nhật ký cập nhật trực tiếp |
| Run 20 ảnh, chế độ “hỏi tôi” | dừng ở “Chờ bạn quyết định”, bấm “Thu thập” → hoàn tất 28 ảnh |
| Duyệt ảnh nón lá #108 | xóa 1 khung, vẽ 1 khung, nhận → lưu `manual`, chuyển ảnh kế tiếp, hàng đợi 116 → 115 |
| Lab, 1 epoch trên “Xe máy (e2e) v1” | 104 ảnh train / 224 khung; test AP50 6,1% (chỉ kiểm tra luồng, chưa phải kết quả RQ3) |
