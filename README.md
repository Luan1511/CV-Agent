# CV-Agent

CV-Agent là đồ án Computer Vision hỗ trợ chuẩn bị bộ dữ liệu ảnh từ một yêu cầu bằng ngôn ngữ tự nhiên. Ví dụ, với yêu cầu “Tìm 100 ảnh xe máy để huấn luyện mô hình phát hiện đối tượng”, Dataset Agent giúp bạn xác nhận lớp và kiểu nhãn, tìm nguồn, lấy ảnh mẫu và kiểm tra bounding box trước khi dùng dữ liệu.

## Dataset Agent làm được gì?

| Bước | Bạn có thể làm gì trên web |
| --- | --- |
| Xác nhận yêu cầu | Nhập bài toán, lớp, số ảnh mục tiêu và định dạng dự kiến. Xem và chỉnh từ khóa nhiều ngôn ngữ trước khi lưu. |
| Lập kế hoạch | Dùng NVIDIA NIM để đề xuất nguồn theo thứ tự ưu tiên và truy vấn cho từng nguồn. Xem lại, tạo lại hoặc lưu kế hoạch. |
| Tìm nguồn | Tìm dataset ứng viên tự động trên Kaggle và Hugging Face khi có trong kế hoạch. Các nguồn khác có liên kết tra cứu. Web lưu tiến độ và lịch sử tìm. |
| Lấy mẫu và thu thập | Xem ảnh mẫu từ tệp rời hoặc ZIP và đọc nhãn YOLO nếu có. Web dùng nhãn nguồn khớp lớp hoặc NVIDIA NIM để kiểm tra chủ đề. Duyệt tay ảnh chưa rõ và chỉ đưa ảnh đạt vào dataset. Bộ lọc cũng chạy khi thu thập thêm. |
| Duyệt và kiểm định | Sửa hoặc vẽ bounding box trong trình duyệt. Màn Thí nghiệm so sánh nhãn nguồn với khung đã duyệt theo cùng lớp và IoU ≥ 0,5, rồi báo cáo precision và recall. |

Luồng web hiện tập trung vào dữ liệu cho **object detection**. Báo cáo đo chất lượng bounding box của nguồn trên ảnh đã duyệt. Chia tập train/val/test, xuất dataset thật và huấn luyện mô hình là các bước còn lại trong thiết kế.

## Chạy web preview

Cần Git và Python 3.10 trở lên. Ví dụ dưới đây dùng PowerShell và Conda.

```powershell
git clone https://github.com/Luan1511/CV-Agent.git
cd CV-Agent/Dataset_Agent
conda create -n learning_env python=3.10 -y
conda activate learning_env
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Nếu đã có môi trường `learning_env`, chuyển thẳng sang lệnh kích hoạt. Nếu đã có `.env`, giữ file hiện tại. Đặt `NVIDIA_API_KEY` trong `Dataset_Agent/.env` để dùng các bước phân tích yêu cầu và lập kế hoạch. Có thể mở dữ liệu minh họa khi chưa cấu hình khóa.

```powershell
python -B run_phase1.py
```

Mở [Dataset Agent](http://127.0.0.1:8766/) hoặc [tài liệu API](http://127.0.0.1:8766/docs). Nếu cổng đã được dùng, chạy `python -B run_phase1.py --port 8771` và mở [cổng 8771](http://127.0.0.1:8771/).

Để thử một lượt, chọn **Tạo dataset** và nhập “Tìm 100 ảnh xe máy để phát hiện đối tượng, xuất theo định dạng COCO”. Xác nhận yêu cầu, lưu kế hoạch rồi chọn **Tiếp tục tìm nguồn**. Trong danh sách ứng viên, thử lấy mẫu từ một nguồn có tệp ảnh trực tiếp.

Web preview dùng FastAPI, giao diện HTML/CSS/JavaScript và SQLite. Lần lưu đầu sẽ tạo `Dataset_Agent/data/phase1/requirements.sqlite3`. Docker Compose dành cho các dịch vụ phụ trợ. `.env` và dữ liệu phát sinh được loại khỏi Git.

## Đọc mã nguồn

| Thư mục | Nội dung |
| --- | --- |
| [Dataset_Agent/frontend](Dataset_Agent/frontend/) | Giao diện Tổng quan, tìm nguồn, duyệt nhãn và báo cáo |
| [Dataset_Agent/src/api](Dataset_Agent/src/api/) | API cho yêu cầu, kế hoạch, tìm nguồn, lấy mẫu và kiểm định |
| [Dataset_Agent/src/agents](Dataset_Agent/src/agents/) và [src/tools](Dataset_Agent/src/tools/) | Logic các agent và công cụ tìm, tải, xử lý ảnh |
| [Dataset_Agent/tests](Dataset_Agent/tests/) | Kiểm thử API, mô hình dữ liệu và luồng trình duyệt |
| [Video_Agent](Video_Agent/) | Thử nghiệm phân tích video bằng Gemini. Script dùng `GEMINI_API_KEY`. |

Từ `Dataset_Agent`, chạy bộ kiểm thử API sau khi cài dependencies.

```powershell
python -B -m unittest discover -s tests -p "test_phase*_api.py"
```

Xem thêm [hướng dẫn web và kiểm thử trình duyệt](Dataset_Agent/docs/phase1-ui.md) và [thiết kế tổng thể của Dataset Agent](Dataset_Agent/project_overview.md).

## Triển khai trên server

Xem [hướng dẫn triển khai Docker và tự cập nhật từ nhánh main](deploy/README.md).
