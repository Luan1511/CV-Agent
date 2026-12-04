# CV-Agent

**Hệ thống tác tử AI hỗ trợ thu thập dữ liệu ảnh, xây dựng và huấn luyện mô hình thị giác máy tính**

CV-Agent tiếp nhận yêu cầu bằng ngôn ngữ tự nhiên và hỗ trợ người dùng đi từ xác định bài toán, thu thập và chuẩn bị dữ liệu đến chọn, huấn luyện và đánh giá mô hình. Kiểu nhãn, mô hình và chỉ số đánh giá được xác định theo từng bài toán.

## Hiện trạng triển khai

| Bước | Bạn có thể làm gì trên web |
| --- | --- |
| Xác nhận yêu cầu | Nhập bài toán, lớp, số ảnh mục tiêu và định dạng dự kiến. Xem và chỉnh từ khóa nhiều ngôn ngữ trước khi lưu. |
| Lập kế hoạch | Dùng NVIDIA NIM để đề xuất nguồn theo thứ tự ưu tiên và truy vấn cho từng nguồn. Xem lại, tạo lại hoặc lưu kế hoạch. |
| Tìm nguồn | Tìm dataset ứng viên tự động trên Kaggle và Hugging Face khi có trong kế hoạch. Các nguồn khác có liên kết tra cứu. Web lưu tiến độ và lịch sử tìm. |
| Lấy mẫu và thu thập | Xem ảnh mẫu từ tệp rời hoặc ZIP và đọc nhãn YOLO nếu có. Web dùng nhãn nguồn khớp lớp hoặc NVIDIA NIM để kiểm tra chủ đề. Duyệt tay ảnh chưa rõ và chỉ đưa ảnh đạt vào dataset. Bộ lọc cũng chạy khi thu thập thêm. |
| Duyệt và kiểm định | Sửa hoặc vẽ bounding box trong trình duyệt. Màn Thí nghiệm so sánh nhãn nguồn với khung đã duyệt theo cùng lớp và IoU ≥ 0,5, rồi báo cáo precision và recall. |
| Lab COCO | So sánh OWLv2 và Grounding DINO. Huấn luyện Faster R-CNN từ nhãn COCO hoặc nhãn tự động, theo dõi train/validation và tải checkpoint. |

Luồng thử nghiệm hiện tại dùng **phát hiện xe máy trên COCO** để kiểm chứng gán bounding box, huấn luyện và đánh giá trên GPU. Dataset Agent đã hỗ trợ lấy mẫu, thu thập và duyệt bounding box. Bàn giao dataset do Agent tạo sang Lab và mở rộng các loại bài toán là các mốc trong [Future plan](#future-plan).

## Future plan

Mục tiêu là xây một luồng end-to-end có thể dùng lại cho nhiều bài toán thị giác máy tính. Agent chuyển yêu cầu thành đặc tả dataset, điều phối thu thập và kiểm định nhãn, rồi bàn giao phiên bản dữ liệu cho cấu hình huấn luyện phù hợp. Đầu ra là model có checkpoint, báo cáo test và nguồn gốc dữ liệu truy xuất được.

[![Sơ đồ end-to-end của CV-Agent, từ xác nhận yêu cầu đến thử model trên ảnh mới](Dataset_Agent/docs/cv-agent-roadmap.png)](Dataset_Agent/docs/cv-agent-roadmap.png)

### Dataset phase

1. **Xác nhận yêu cầu và tìm nguồn.** Chốt lớp mục tiêu, kiểu nhãn, độ phủ mong muốn và ngân sách. Dùng từ khóa đa ngôn ngữ, kiểm tra ảnh mẫu và lưu nguồn, giấy phép cùng lý do giữ hoặc loại ảnh. Khi thiếu lớp hoặc bối cảnh, tạo truy vấn bổ sung theo đúng phần còn thiếu.
2. **Gán nhãn theo bài toán.** Tái sử dụng nhãn nguồn khi lớp và kiểu nhãn khớp yêu cầu. Với ảnh thiếu bounding box, dùng Grounding DINO để đề xuất box và dùng OWLv2 để tìm ca bất đồng. Người duyệt xác nhận hoặc sửa ca khó và kiểm tra một mẫu ngẫu nhiên trong số ca hai model đồng ý, kể cả ảnh không có box. Với các bài toán khác, Agent chọn công cụ gán và tiêu chí duyệt tương ứng với nhãn cấp ảnh hoặc mask.
3. **Chốt phiên bản dataset.** Khử trùng trước khi chia train/val/test và giữ ảnh trùng gần hoặc cùng chuỗi chụp trong một split. Xuất theo định dạng phù hợp với bài toán, chẳng hạn COCO cho bounding box hoặc tệp nhãn cấp ảnh cho phân loại. Manifest ghi loại bài toán, lớp, đường dẫn ảnh, nguồn, giấy phép, cách gán nhãn, trạng thái duyệt và split. Nếu độ phủ chưa đạt, người dùng xem lý do và chọn thu thập thêm hoặc chấp nhận mức thiếu trước khi phát hành phiên bản.

### Model phase

1. **Bàn giao dataset sang Lab.** Cho phép chọn trực tiếp phiên bản dataset đã chốt. Lưu phiên bản, cấu hình và seed với từng lượt huấn luyện để so sánh và tái chạy. Chọn mô hình tương ứng với loại bài toán và kiểu nhãn theo bảng bên dưới.
2. **Train trên GPU và chọn checkpoint bằng validation.** Giữ màn cấu hình epoch, batch size và learning rate. Hiển thị tiến độ theo batch, loss train/validation và chỉ số validation theo epoch. Dùng tập validation để chọn checkpoint và lưu cả lịch sử chạy.
3. **Đánh giá trên test và thử ảnh mới.** Đo chỉ số phù hợp trên tập test có nhãn độc lập. So sánh dự đoán với nhãn tham chiếu để tìm lỗi theo lớp, kích thước vật thể hoặc bối cảnh. Đóng gói checkpoint, cấu hình, bảng lớp và báo cáo test. Thử suy luận trên ảnh ngoài tập, rồi đưa các ca lỗi quay lại Dataset phase để tạo phiên bản tiếp theo.

### Hướng triển khai theo bài toán

| Bài toán | Kiểu nhãn | Mô hình ban đầu | Chỉ số test |
| --- | --- | --- | --- |
| Phân loại ảnh | Lớp ở cấp ảnh | ResNet hoặc MobileNet | Accuracy, macro-F1 |
| Phát hiện đối tượng | Lớp và bounding box | Faster R-CNN với ResNet-50 + FPN | Box AP50–95, AP50, AP75 |
| Phân đoạn ảnh | Mask ngữ nghĩa hoặc mask từng đối tượng | U-Net cho phân đoạn ngữ nghĩa, Mask R-CNN cho phân đoạn từng đối tượng | mIoU hoặc Dice cho phân đoạn ngữ nghĩa, mask AP cho phân đoạn từng đối tượng |

### Các mốc bàn giao

| Mốc | Kết quả cần thấy trên web |
| --- | --- |
| 1 · Kiểm chứng luồng end-to-end | Từ một yêu cầu phát hiện đối tượng, Agent thu thập, duyệt, chia và xuất dataset có phiên bản. Lab chọn phiên bản đó và train một lượt Faster R-CNN. |
| 2 · Mở rộng loại bài toán | Bổ sung luồng phân loại và phân đoạn từ đặc tả nhãn đến model và báo cáo test tương ứng. |
| 3 · So sánh cách duyệt nhãn | Giữ chung tập ảnh, split và cấu hình model. So sánh nhãn tự động, duyệt ngẫu nhiên và ưu tiên ảnh bất đồng. Hai nhóm duyệt có cùng ngân sách. Với nhánh phát hiện đối tượng, báo cáo AP50–95 trên cùng tập test và số phút duyệt. |
| 4 · Suy luận và cải thiện | Nạp checkpoint để thử ảnh mới, lưu lỗi có thể kiểm tra lại và dùng chúng để bổ sung dataset phiên bản sau. |

Các bước chạy nền cần hiển thị số đã xử lý, tổng số dự kiến và lý do dừng. Khi nguồn tải lỗi, giữ phần dữ liệu đã xác nhận và cho thử lại nguồn đó. Khi lượt train bị gián đoạn, giữ biểu đồ, cấu hình và checkpoint đã ghi để người dùng xem lại. Khôi phục huấn luyện từ checkpoint là một hạng mục kế hoạch.

### Kế hoạch thí nghiệm và kết quả dự kiến

**Câu hỏi chính.** Các quyết định của Agent ở bước tìm nguồn, lọc và duyệt nhãn có cải thiện dữ liệu và mô hình cuối với cùng lượng công sức hay không? Dùng nhánh phát hiện đối tượng để kiểm chứng trước, sau đó lặp lại các phép đo phù hợp cho phân loại và phân đoạn.

| Thí nghiệm | So sánh và điều kiện giữ cố định | Chỉ số cần đo | Kết quả dự kiến cần kiểm chứng |
| --- | --- | --- | --- |
| E1 · Tìm nguồn đa ngôn ngữ | Từ khóa một ngôn ngữ và từ khóa đa ngôn ngữ. Giữ cùng yêu cầu, nguồn tìm và tổng số truy vấn. Thử cả lớp phổ biến và lớp hiếm. | Ảnh đúng lớp sau khử trùng, số nguồn có ảnh đạt, độ phủ bối cảnh, thời gian tìm. | Đa ngôn ngữ có thể bổ sung ảnh hợp lệ và bối cảnh cho lớp hiếm. Lớp phổ biến có thể ít hưởng lợi nếu nguồn trả về ảnh trùng. |
| E2 · Lọc ảnh theo nội dung | Dùng nhãn nguồn hoặc metadata, NVIDIA NIM kiểm từng ảnh, và SigLIP lọc trước rồi gửi ca chưa rõ cho NIM. Chấm cả ba trên cùng tập ảnh đã duyệt đúng/sai lớp. | Precision, Recall, ảnh hợp lệ bị loại, số lượt gọi NIM, thời gian xử lý. | Lọc theo nội dung có thể giảm ảnh sai lớp. Dùng SigLIP trước có thể giảm số lượt NIM nếu vẫn giữ được recall ở lớp hiếm. |
| E3 · Sinh bounding box | Grounding DINO và OWLv2 trên cùng ảnh giữ riêng. Chọn ngưỡng trên validation và đưa vào test một lần. Đo riêng các ảnh có nhiều vật thể, vật thể nhỏ và ảnh đối chứng. | AP50–95, Precision–Recall, tỷ lệ box trùng, lệch và sót, giây/ảnh. | Hai model có thể mắc các lỗi khác nhau. Các ca lệch box hoặc chỉ một model phát hiện là nguồn ứng viên cho hàng duyệt ở E4. |
| E4 · Ưu tiên ảnh cần người duyệt | Duyệt ngẫu nhiên và ưu tiên ảnh hai model bất đồng. Bắt đầu từ cùng bộ nhãn tự động, dùng cùng ngân sách phút và cùng tiêu chí duyệt. | Box sai được sửa mỗi phút, đối tượng sót được bổ sung, tỷ lệ lỗi còn lại trên mẫu do người khác kiểm định. | Ưu tiên bất đồng có thể sửa được nhiều lỗi hơn trên mỗi phút. Mẫu kiểm tra ngẫu nhiên còn giúp phát hiện lỗi hai model cùng mắc. |
| E5 · Tác động của nhãn lên model | Train cùng Faster R-CNN với bốn bộ nhãn trên cùng ảnh train: tự động, duyệt ngẫu nhiên, duyệt theo bất đồng và nhãn gốc đã kiểm định làm tham chiếu. Giữ nguyên split, checkpoint khởi tạo và cấu hình giữa các nhóm. | AP50–95, AP50, AP75 trên test; số phút duyệt; lỗi theo kích thước vật thể. | Nhãn đã duyệt có thể cải thiện kết quả test, nhất là AP75 nếu sửa được box lệch. So sánh hai nhóm duyệt ở cùng chi phí cho biết ưu tiên bất đồng có đáng dùng hay không. |
| E6 · Số epoch và checkpoint | Chạy đến 40 epoch trên cùng phiên bản dataset và ghi các mốc 5, 10, 20, 40 epoch. Chọn checkpoint bằng validation. Đánh giá checkpoint đã chọn trên test. | Train loss, validation loss, AP validation theo epoch, epoch tốt nhất, thời gian train và AP test. | Train loss có thể tiếp tục giảm sau khi AP validation chững. Đường cong cho thấy nên giữ checkpoint ở mốc nào và kéo dài thêm có hiệu quả hay không. |
| E7 · Kiểm chứng trên nhiều bài toán | Chạy toàn pipeline với ba yêu cầu đại diện cho phân loại, phát hiện và phân đoạn. Mỗi yêu cầu dùng kiểu nhãn, mô hình và tập test phù hợp. So sánh quy trình Agent với quy trình thủ công trên cùng yêu cầu. | Thời gian đến dataset dùng được, tỷ lệ nhãn đúng schema, số phút sửa và chỉ số test theo bài toán. | Agent có thể giảm thời gian chuẩn bị và giữ được chất lượng đầu ra tương đương trong các nhánh đã tích hợp. Báo cáo riêng nhánh nào cần thêm can thiệp của người dùng. |

**Cách ghi kết quả.** Mỗi lượt lưu phiên bản dataset, split hoặc manifest ảnh, seed, cấu hình, trọng số khởi tạo và ngân sách gọi model hoặc thời gian duyệt. Chia dữ liệu theo nhóm ảnh liên quan để giảm rò rỉ. Dùng validation để chọn ngưỡng và checkpoint, rồi đo trên test có nhãn độc lập. Với so sánh có ngẫu nhiên, dùng cùng các seed giữa các phương án và báo cáo trung bình cùng độ biến thiên khi đã chạy lặp.

| Đầu ra dự kiến | Nội dung cần có |
| --- | --- |
| Bảng thu thập và lọc | Số ảnh ứng viên → đúng lớp → duy nhất → đạt độ phủ, kèm thời gian và lượt gọi NIM theo phương án. |
| Bảng chất lượng nhãn và công duyệt | Precision–Recall, nhóm lỗi và số lỗi sửa mỗi phút, kèm ảnh ví dụ cho box sai, lệch, trùng hoặc sót. |
| Biểu đồ huấn luyện | Train loss, validation loss, AP validation theo epoch và mốc checkpoint được chọn. |
| Bảng model cuối | Chỉ số test theo bài toán, ngân sách duyệt, thời gian train và mã phiên bản dataset cho mỗi model. |

Các xu hướng trong bảng là **giả thuyết trước khi chạy**. Các ô chỉ số trong báo cáo chỉ điền sau khi có kết quả đo. Một kết quả ngang nhau hoặc giảm vẫn trả lời được liệu bước thêm vào pipeline có đáng thời gian và chi phí hay không.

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

Web preview dùng FastAPI, giao diện HTML/CSS/JavaScript và SQLite. Lần lưu đầu sẽ tạo `Dataset_Agent/data/phase1/requirements.sqlite3`. Bản triển khai trên server dùng Docker và hỗ trợ GPU NVIDIA cho Lab. `.env` và dữ liệu phát sinh được loại khỏi Git.

## Đọc mã nguồn

| Thư mục | Nội dung |
| --- | --- |
| [Dataset_Agent/frontend](Dataset_Agent/frontend/) | Giao diện Tổng quan, tìm nguồn, duyệt nhãn, báo cáo và Lab |
| [Dataset_Agent/src/api](Dataset_Agent/src/api/) | API cho yêu cầu, kế hoạch, tìm nguồn, kiểm định và huấn luyện Lab |
| [Dataset_Agent/src/agents](Dataset_Agent/src/agents/) và [src/tools](Dataset_Agent/src/tools/) | Logic các agent và công cụ tìm, tải, xử lý ảnh |
| [Dataset_Agent/tests](Dataset_Agent/tests/) | Kiểm thử API, mô hình dữ liệu và luồng trình duyệt |
| [Video_Agent](Video_Agent/) | Thử nghiệm phân tích video bằng Gemini. Script dùng `GEMINI_API_KEY`. |

Từ `Dataset_Agent`, chạy bộ kiểm thử API sau khi cài dependencies.

```powershell
python -B -m unittest discover -s tests -p "test_phase*_api.py"
```

Xem thêm [hướng dẫn web và kiểm thử trình duyệt](Dataset_Agent/docs/phase1-ui.md) và [bản phác thảo ban đầu của Dataset Agent](Dataset_Agent/project_overview.md).

## Triển khai trên server

Xem [hướng dẫn triển khai Docker và tự cập nhật từ nhánh main](deploy/README.md).
