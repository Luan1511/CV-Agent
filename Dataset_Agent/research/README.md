# Thí nghiệm RQ-A / RQ-B

**Đề tài:** nhãn tự động từ foundation model sai ở đâu, và lỗi đó hại các họ detector khác nhau
đến mức nào?

## Dữ liệu chung

- **Lớp:** 6 lớp chia thành 3 cặp dễ nhầm: bicycle↔motorcycle, car↔truck, cat↔dog. Nhiễu "sai lớp" sẽ đổi một khung sang lớp cùng cặp.
- **Train:** 2000 ảnh COCO train2017, lấy luân phiên theo từng lớp để lớp hiếm không bị lấn át (6912 khung).
- **Test:** toàn bộ ảnh COCO val2017 có ít nhất một trong 6 lớp. Tập này cố định cho mọi lượt chạy và được đánh giá bằng pycocotools.
- **Không chọn model trên tập test:** dùng checkpoint ở epoch cuối, không có bước chọn "best epoch".

## Ba họ detector (RQ-B, và phần huấn luyện của RQ-A)

| family | Model | Cách gán nhãn khi học |
|---|---|---|
| `frcnn` | Faster R-CNN R50-FPN (torchvision) | Two-stage: RPN và ROI lấy mẫu dương/âm theo IoU |
| `yolo` | YOLOv8s (Ultralytics) | One-stage, anchor-free; task-aligned assigner; box regression bằng DFL |
| `rtdetr` | RT-DETR, backbone R50 của timm (HF transformers) | Transformer; so khớp Hungarian 1–1 kèm denoising |

- **Khởi tạo:** cả ba chỉ dùng **backbone pretrain trên ImageNet-1k**. Weight detection pretrain trên COCO đã học 6 lớp này từ nhãn COCO sạch, nên sẽ che mất tác động của nhiễu. YOLO lấy backbone từ `yolov8s-cls.pt`, là classifier ImageNet.
- **Công thức huấn luyện:** mỗi họ giữ công thức quen thuộc của nó. Vì RQ-B so độ giảm AP *bên trong* từng họ, công thức giữa các họ không cần giống nhau.

## RQ-B: họ detector nào nhạy với loại lỗi nào?

- **Điều kiện nhãn:** `clean`, cộng 4 loại lỗi × 2 mức 20% và 40%. Tỉ lệ tính theo số khung GT.

  | Loại lỗi | Cách tạo |
  |---|---|
  | `missing` | Xóa khung |
  | `spurious` | Thêm khung lên vùng nền (IoU < 0.1 với mọi khung thật); kích thước và lớp chép từ một khung thật |
  | `localization` | Dời khung sao cho IoU với khung gốc nằm trong [0.35, 0.65] |
  | `class` | Đổi sang lớp cùng cặp |

- **Seed:** mỗi điều kiện chạy 3 seed. Lần rút nhiễu dùng chung seed với lượt huấn luyện.
- **Phân tích** (`research.analyze`):
  - độ giảm tương đối `AP/AP_clean − 1`;
  - độ nhạy, tức độ dốc theo tỉ lệ nhiễu;
  - ANOVA `type × family`;
  - Kendall τ giữa thứ tự loại lỗi của các họ.
- **Giả thuyết cần kiểm chứng (cả hai chiều đều có lý):**
  - **H-B1:** có tương tác loại lỗi × họ. Ví dụ RT-DETR sợ `missing` nhất, vì vật bị sót khung bị ép học thành "không có vật"; YOLO chịu được `localization` nhờ DFL.
  - **H-B0:** thứ tự loại lỗi hại nhất giống nhau ở mọi họ. Nếu đúng thì có một quy tắc ưu tiên duyệt dùng chung.

## RQ-A: lọc bằng đồng thuận có làm dataset tốt hơn không?

**6 labeler thuộc 5 họ** (`research.labelers`):

| Labeler | Họ | Ghi chú |
|---|---|---|
| Grounding DINO tiny | grounding-dino | Đang dùng trong agent |
| Grounding DINO base | grounding-dino | Mạnh hơn, cùng họ với tiny |
| OWLv2 | CLIP | Đang dùng trong agent |
| YOLO-World v2 L | CNN + text encoder của CLIP | |
| Florence-2 large | seq2seq | Không có điểm tin cậy |
| Qwen2.5-VL 3B | VLM dựa trên LLM | Không có điểm tin cậy |

Mỗi labeler chạy một lần ở ngưỡng thấp, kết quả lưu vào cache. Các chính sách gộp nhãn (`research.fusion`) như `single`, `vote1` (hợp), `vote2`, `vote3`, `vote4` và `agent` (GDINO-tiny + OWLv2 cùng đồng ý, đúng như agent hiện tại) đều tính lại từ cache, không cần GPU.

**Ba tầng đo:**

1. **Hồ sơ lỗi so với GT** (`research.label_quality`), tính cùng đơn vị với nhiễu của RQ-B: tỉ lệ missing, spurious, localization, class.
2. **Độ lệch phân phối:** recall theo kích thước vật, theo việc khung bị cắt ở mép ảnh, theo độ đông vật; cộng kiểm định KS trên diện tích khung.
3. **Huấn luyện ba họ detector** trên nhãn của các chính sách đại diện (`grid --rq A`), rồi so AP đo được với AP **dự đoán** từ độ nhạy RQ-B nhân với hồ sơ lỗi của từng chính sách.

**Câu hỏi phụ: thêm labeler có luôn tốt hơn không?** Trả lời bằng:
- ma trận *miss lift*, tức P(B sót | A sót) / P(B sót);
- *agreed-but-wrong*: tỉ lệ khung sai của A mà B cũng vẽ ra;
- nghiên cứu mọi tập con từ 2 labeler trở lên: mức tăng F1 so với labeler tốt nhất trong tập con, đặt cạnh độ tương quan lỗi và số họ khác nhau trong tập con.

**Giả thuyết đáng cược:** thêm một labeler yếu hơn nhưng khác họ giúp nhiều hơn thêm một labeler mạnh nhưng cùng họ (GDINO base so với tiny).

**Tập ngoài miền:** sau này, khi có tập ảnh khái niệm Việt Nam gán nhãn tay ở dạng COCO JSON, chạy `research.label_quality --gt <file>` để xem kết luận có còn đúng khi labeler yếu hơn không.

## Chạy (trên server, trong image `cv-agent-research:dev`)

```bash
cd ~/Luan_workspace/cv-agent/repo/Dataset_Agent
docker build -f research/Dockerfile -t cv-agent-research:dev research        # một lần
research/run.sh research.prepare_coco --train-images 2000                     # dữ liệu
research/run.sh research.labelers --labeler all                               # RQ-A: cache nhãn
research/run.sh research.label_quality                                        # RQ-A tầng 1–2
research/run.sh -d grid-b research.grid run --rq B                            # RQ-B (chạy nền)
research/run.sh -d grid-a research.grid run --rq A --policies agent,vote2_all,union_all
research/run.sh research.analyze                                              # bảng, ANOVA, hình
```

- **Dữ liệu và kết quả:** nằm ở `shared/research/`:
  - `data/`: GT train và test;
  - `labels/raw/`: cache của labeler;
  - `labels/train/`: nhãn của từng điều kiện;
  - `runs/<family>/<condition>/s<seed>/`: `metrics.json`, `detections.json`, `log.txt`;
  - `reports/`.
- **Chạy tiếp được:** `grid run` có thể chạy lại bất cứ lúc nào; lượt nào đã có `metrics.json` thì bỏ qua.
- **Số epoch mặc định:** `frcnn` 24, `yolo` 60, `rtdetr` 36. Đổi bằng `--epochs frcnn=..,yolo=..`.
- **GPU:** máy có 16 GB, prod giữ khoảng 4.5 GB. Hãy tắt container dev (`docker stop cv-agent-dev`) trước khi chạy grid.
