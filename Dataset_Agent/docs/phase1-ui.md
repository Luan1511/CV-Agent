# Phase 1 · Phân tích yêu cầu trên giao diện

Chạy từ thư mục `Dataset_Agent`:

```powershell
conda activate learning_env
python -B run_phase1.py
```

Mở `http://127.0.0.1:8766/` rồi chọn **Tạo dataset**. Ví dụ: *Tạo bộ dữ liệu 1.500 ảnh để phát hiện ô tô, xe buýt và xe máy trên đường phố.* Nếu cổng đã được dùng, chạy với `--port 8771`.

Agent dùng `NVIDIA_API_KEY` và endpoint `NVIDIA_INVOKE_URL` từ `.env`. Phase 1 ưu tiên `NVIDIA_REQUIREMENT_MODEL` nếu được đặt, rồi dùng `NVIDIA_CLASSIFY_MODEL` hoặc Nemotron 3 Nano Omni mặc định. Cấu hình chỉ được đọc ở backend. Trên máy phát triển, `run_phase1.py` cũng nhận các gói đã cài vào `.phase1-deps`. Trên máy mới, cài dependency Python của project bằng `python -m pip install -r requirements.txt`.

Giao diện hiển thị câu hỏi làm rõ nếu yêu cầu thiếu thông tin. Ở bước kiểm tra, người dùng có thể chỉnh lớp, bài toán, số ảnh, mô tả, từ khóa và định dạng xuất. **Tổng ảnh mục tiêu** là tổng ảnh của dataset. Kiểu nhãn được suy ra từ bài toán và được kiểm tra lại tại API.

- `POST /api/phase1/analyze` nhận `user_request`, trả yêu cầu có cấu trúc hoặc câu hỏi làm rõ.
- `POST /api/phase1/requirements` lưu bản đã xác nhận vào `data/phase1/requirements.sqlite3`.
- `GET /api/phase1/requirements/{id}` trả lại yêu cầu đã lưu, gồm `user_request` và `requirement` để chuyển sang Phase 2.

Sau khi xác nhận, màn Tổng quan hiển thị lớp mục tiêu và số liệu thu thập bằng 0. Phase 1 kết thúc ở yêu cầu đã lưu. Dataset phương tiện đô thị và các kết quả ở màn Thí nghiệm là dữ liệu minh họa.


Chọn **Tự động**, **Gọn** hoặc **Mở rộng** ở bước nhập yêu cầu. Chế độ mở rộng
phù hợp khi cần thêm tên gọi và ngôn ngữ để tìm dữ liệu hiếm, kể cả với mục tiêu
100 ảnh. Từ khóa nhóm theo ngôn ngữ và nguồn đề xuất được lưu cùng yêu cầu để
Dataset Planner tham khảo. Nguồn đề xuất chưa được xác minh có đủ ảnh.


## Tiếp tục từ kế hoạch đến tìm nguồn

Màn Tổng quan đặt hành động tiếp theo ngay dưới tiêu đề. Sau khi lưu kế hoạch,
chọn **Tìm nguồn dữ liệu** hoặc **Tiếp tục tìm nguồn** trong hộp kế hoạch.

Ở màn Tìm nguồn, chọn **Bắt đầu tìm nguồn** để tra cứu tự động trên Kaggle và
Hugging Face khi các nguồn này có trong kế hoạch. Các nguồn khác hiển thị liên kết
tra cứu riêng. Kết quả là dataset ứng viên từ metadata. Dùng **Lấy ảnh mẫu** để
kiểm tra ảnh từ tệp rời hoặc ZIP trên Hugging Face/Kaggle. Web dùng nhãn YOLO có tên lớp khớp làm bằng chứng ban đầu
và hỏi NVIDIA NIM khi nhãn chưa đủ. Ảnh được đánh dấu đúng lớp, sai lớp hoặc cần duyệt.
Bạn có thể lọc lại hoặc duyệt tay ảnh chưa rõ. Chỉ ảnh đúng lớp được đưa vào dataset
và tính vào mục tiêu. Ảnh cũ đã xác nhận nhãn vẫn được giữ, còn ảnh chưa duyệt có thể
lọc lại ở màn Tìm nguồn.

ZIP lớn cần hỗ trợ HTTP Range để web đọc phần chứa ảnh và nhãn. ZIP chỉ chứa
trọng số mô hình sẽ hiển thị thông báo không có ảnh. Với nguồn từng lưu mẫu rỗng,
chọn **Lấy lại mẫu** để thử mà vẫn giữ quyết định cũ.

Tiến độ đếm truy vấn đã xử lý. Kết quả và lỗi từng nguồn được lưu trong SQLite.
Tải lại trang hoặc quay về Tổng quan để xem tiếp. Với kết quả rỗng hay lỗi kết nối,
có thể tìm lại hoặc tạo lại kế hoạch. Đổi kế hoạch sẽ đánh dấu kết quả cũ và yêu cầu
một lượt tìm mới. Máy chủ khởi động lại sẽ đánh dấu lượt tìm dang dở là gián đoạn.

- `GET /api/phase3/requirements/{id}/discovery` trả kế hoạch, khả năng tìm từng nguồn và lượt tìm gần nhất.
- `POST /api/phase3/requirements/{id}/discovery` bắt đầu lượt tìm, hoặc trả lượt đang chạy khi gọi trùng.

Kiểm thử API bằng `python -B -m unittest discover -s tests -p "test_phase*_api.py"`.
Kiểm thử trình duyệt bằng `python -B -m unittest discover -s tests -p "test_web_workflow.py"`
sau khi cài Chromium của Playwright. Có thể đặt `DATASET_E2E_CHROMIUM` để chọn executable,
và `DATASET_E2E_SCREENSHOTS` để lưu ảnh kiểm tra giao diện. Test trình duyệt dùng SQLite
riêng và mô phỏng lời gọi bên ngoài.


Chạy các ca kiểm thử bộ lọc trên Chromium bằng
`python -B -m unittest discover -s tests -p "test_source_relevance_web.py"`.
Bộ kiểm thử đi qua yêu cầu, kế hoạch, tìm nguồn, lấy mẫu và duyệt trên giao diện thật.
Phản hồi từ nguồn và NIM được mô phỏng để kiểm tra cả nhánh lỗi mạng và giới hạn lượt gọi.
