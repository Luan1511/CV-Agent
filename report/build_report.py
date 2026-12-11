"""Build the technical report (black text only, Times New Roman 13, A4)."""
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).parent
FIG = HERE / "figures"
OUT = HERE / "Bao_cao_ky_thuat_CV-Agent.docx"
FONT = "Times New Roman"
BLACK = RGBColor(0, 0, 0)

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin, sec.right_margin = Cm(3), Cm(2)
sec.top_margin, sec.bottom_margin = Cm(2), Cm(2)


def set_font(style_or_run, size=None, bold=None, italic=None):
    f = style_or_run.font
    f.name = FONT
    f.color.rgb = BLACK
    if size:
        f.size = Pt(size)
    if bold is not None:
        f.bold = bold
    if italic is not None:
        f.italic = italic
    rpr = style_or_run.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        fonts.set(qn(attr), FONT)
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        fonts.attrib.pop(qn(attr), None)


normal = doc.styles["Normal"]
set_font(normal, 13)
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.line_spacing = 1.3

for level, size in ((1, 14), (2, 13), (3, 13)):
    st = doc.styles[f"Heading {level}"]
    set_font(st, size, bold=True, italic=(level == 3))
    st.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    st.paragraph_format.space_after = Pt(6)
    st.paragraph_format.keep_with_next = True
    st.paragraph_format.line_spacing = 1.3


def para(text="", bold=False, italic=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=None, indent=True, after=None):
    p = doc.add_paragraph()
    p.alignment = align
    if indent and align == WD_ALIGN_PARAGRAPH.JUSTIFY:
        p.paragraph_format.first_line_indent = Cm(1)
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    _runs(p, text, bold, italic, size)
    return p


def _runs(p, text, bold=False, italic=False, size=None):
    # **text** marks bold spans
    parts = text.split("**")
    for i, part in enumerate(parts):
        if part:
            r = p.add_run(part)
            set_font(r, size, bold=bold or i % 2 == 1, italic=italic)


def bullet(text, level=0):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Cm(1 + level * 0.75)
    p.paragraph_format.first_line_indent = Cm(-0.5)
    p.paragraph_format.space_after = Pt(3)
    _runs(p, ("- " if level == 0 else "+ ") + text)


def heading(text, level):
    h = doc.add_heading(level=level)
    r = h.add_run(text)
    set_font(r, bold=True, italic=(level == 3))
    return h


fig_no = [0]
tab_no = [0]


def figure(name, caption, width=16):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(FIG / name), width=Cm(width))
    fig_no[0] += 1
    c = para(f"Hình {fig_no[0]}. {caption}", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=12)
    c.paragraph_format.space_after = Pt(10)


def table(header, rows, widths, caption, note=None):
    tab_no[0] += 1
    c = para(f"Bảng {tab_no[0]}. {caption}", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=12)
    c.paragraph_format.keep_with_next = True
    c.paragraph_format.space_after = Pt(3)
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    grid = t._tbl.tblGrid
    for gc, w in zip(grid.findall(qn("w:gridCol")), widths):
        gc.set(qn("w:w"), str(int(w * 567)))
    tblpr = t._tbl.tblPr
    tw = tblpr.find(qn("w:tblW"))
    if tw is None:
        tw = OxmlElement("w:tblW"); tblpr.append(tw)
    tw.set(qn("w:type"), "dxa"); tw.set(qn("w:w"), str(int(sum(widths) * 567)))
    for ri, row in enumerate([header, *rows]):
        for ci, value in enumerate(row):
            cell = t.cell(ri, ci)
            cell.width = Cm(widths[ci])
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.1
            p.paragraph_format.first_line_indent = Cm(0)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if (ri == 0 or ci > 0) else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(str(value))
            set_font(r, 11, bold=(ri == 0))
    # header repeats on page break
    trpr = t.rows[0]._tr.get_or_add_trPr()
    h = OxmlElement("w:tblHeader")
    h.set(qn("w:val"), "true")
    trpr.append(h)
    if note:
        n = para(note, italic=True, size=11, indent=False)
        n.paragraph_format.space_before = Pt(3)
    else:
        doc.add_paragraph().paragraph_format.space_after = Pt(2)


def page_number_footer(section):
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    set_font(run, 11)
    for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._r.append(el)


# ---------------------------------------------------------------- Bìa
for text, size, bold in (("TRƯỜNG ĐẠI HỌC ........................................", 13, True),
                         ("KHOA ........................................", 13, True)):
    para(text, bold=bold, align=WD_ALIGN_PARAGRAPH.CENTER, size=size, after=0)
para("", after=60)
para("BÁO CÁO KỸ THUẬT", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=18, after=6)
para("Học phần: Thị giác máy tính", align=WD_ALIGN_PARAGRAPH.CENTER, size=13, after=30)
para("ĐỀ TÀI", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=14, after=6)
para("ĐÁNH GIÁ CHẤT LƯỢNG NHÃN TỰ ĐỘNG TỪ CÁC MÔ HÌNH NỀN TẢNG "
     "VÀ ẢNH HƯỞNG CỦA LỖI NHÃN ĐẾN CÁC HỌ MÔ HÌNH PHÁT HIỆN ĐỐI TƯỢNG "
     "TRONG HỆ THỐNG CV-AGENT", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=15, after=60)
for label in ("Sinh viên thực hiện: ........................................",
              "Mã số sinh viên: ........................................",
              "Lớp: ........................................",
              "Giảng viên hướng dẫn: ........................................"):
    p = para(label, align=WD_ALIGN_PARAGRAPH.LEFT, size=13, after=4)
    p.paragraph_format.left_indent = Cm(3)
para("", after=80)
para("Tháng 12 năm 2026", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)

body = doc.add_section(WD_SECTION.NEW_PAGE)
body.footer.is_linked_to_previous = False
page_number_footer(body)

# ---------------------------------------------------------------- Tóm tắt
heading("TÓM TẮT", 1)
para("Báo cáo trình bày kết quả đánh giá thực nghiệm việc dùng các mô hình nền tảng phát hiện đối tượng theo từ vựng mở "
     "(Grounding DINO, OWLv2, YOLO-World, Florence-2, Qwen2.5-VL) để tự động gán nhãn dữ liệu huấn luyện trong hệ thống "
     "CV-Agent. Nghiên cứu trả lời ba câu hỏi: (i) mỗi loại lỗi nhãn ảnh hưởng thế nào đến ba họ mô hình phát hiện "
     "đối tượng (Faster R-CNN, YOLOv8, RT-DETR); (ii) việc gộp nhãn từ nhiều mô hình bằng cơ chế đồng thuận có thực sự "
     "cải thiện chất lượng dữ liệu hay không; (iii) trong thực tế, cách kết hợp nhãn tự động với một lượng nhỏ nhãn "
     "của người tiết kiệm được bao nhiêu công gán nhãn.")
para("Tổng cộng 181 lượt huấn luyện đã được thực hiện trên hai bộ dữ liệu COCO và VisDrone. Kết quả chính: "
     "(1) lỗi sai lớp gây hại nhiều nhất cho cả ba họ, còn mức độ hại của các loại lỗi khác phụ thuộc vào họ mô hình "
     "(tương tác loại lỗi × họ mô hình có ý nghĩa thống kê, p = 0,0007); (2) luật đồng thuận chặt giữa hai mô hình đang dùng "
     "trong CV-Agent làm mất 55–74% số đối tượng, chủ yếu là vật nhỏ, trong khi luật bỏ phiếu “ít nhất 2 mô hình đồng ý” "
     "cho kết quả tốt và ổn định hơn; (3) trên VisDrone, gán tay 300 ảnh kết hợp nhãn tự động cho phần còn lại đạt "
     "86–90% độ chính xác của việc gán tay toàn bộ 2000 ảnh, so với 63–68% nếu chỉ huấn luyện trên 300 ảnh gán tay.")
para("**Từ khóa:** gán nhãn tự động, nhãn nhiễu, phát hiện đối tượng, mô hình nền tảng, học có giám sát yếu.", indent=False)

# ---------------------------------------------------------------- 1
heading("1. GIỚI THIỆU", 1)
heading("1.1. Bối cảnh", 2)
para("Gán nhãn khung bao (bounding box) là khâu tốn nhiều chi phí nhất khi xây dựng mô hình phát hiện đối tượng. "
     "Các mô hình nền tảng phát hiện theo từ vựng mở cho phép tạo nhãn chỉ từ mô tả văn bản của lớp đối tượng, nhờ đó có thể "
     "thay thế một phần công gán nhãn của người. Hệ thống CV-Agent do nhóm phát triển là một tác tử tự động thu thập và gán nhãn "
     "dữ liệu: hệ thống dùng Grounding DINO và OWLv2, và chỉ giữ lại những khung mà cả hai mô hình cùng phát hiện.")
para("Tuy nhiên, nhãn tự động luôn có lỗi: bỏ sót đối tượng, khung thừa, khung lệch vị trí và sai lớp. Câu hỏi đặt ra là "
     "những lỗi này gây hại cho mô hình được huấn luyện đến mức nào, và nên gộp nhãn từ nhiều mô hình như thế nào để "
     "dữ liệu đạt chất lượng tốt nhất.")
heading("1.2. Mục tiêu và câu hỏi nghiên cứu", 2)
para("Báo cáo tập trung trả lời ba câu hỏi nghiên cứu sau:")
bullet("**RQ-A:** Lọc nhãn bằng cơ chế đồng thuận giữa nhiều mô hình gán nhãn có làm dữ liệu tốt hơn không, hay chỉ "
       "đổi lỗi khung thừa lấy lỗi bỏ sót và thiên lệch về vật dễ? Chính sách gộp nhãn tối ưu có phụ thuộc vào họ "
       "mô hình phát hiện không? Thêm mô hình gán nhãn có luôn giúp ích không?")
bullet("**RQ-B:** Mỗi loại lỗi nhãn (bỏ sót, thừa, lệch vị trí, sai lớp) gây hại thế nào đối với từng họ mô hình "
       "phát hiện (Faster R-CNN, YOLOv8, RT-DETR)?")
bullet("**RQ-C (ứng dụng):** Cần bao nhiêu công gán tay của người khi để tác tử tự gán nhãn phần dữ liệu còn lại?")
heading("1.3. Phạm vi", 2)
para("Nghiên cứu giới hạn ở bài toán phát hiện đối tượng 2D với 6 lớp, quy mô 2000 ảnh huấn luyện cho mỗi bộ dữ liệu. "
     "Toàn bộ thí nghiệm chạy trên một máy chủ có một GPU NVIDIA 16 GB; mỗi tiến trình bị giới hạn sử dụng tối đa 10 GB bộ nhớ GPU "
     "để không ảnh hưởng đến hệ thống CV-Agent đang vận hành trên cùng máy.")

# ---------------------------------------------------------------- 2
heading("2. DỮ LIỆU VÀ MÔ HÌNH", 1)
heading("2.1. Dữ liệu", 2)
table(["Bộ dữ liệu", "Lớp đối tượng", "Tập huấn luyện", "Tập kiểm tra", "Dùng cho"],
      [["COCO 2017", "bicycle, motorcycle, car, truck, cat, dog", "2000 ảnh train2017 (6912 khung)",
        "1109 ảnh val2017", "RQ-A, RQ-B"],
       ["VisDrone2019-DET", "motorcycle, bicycle, tricycle, car, truck, bus", "2000 ảnh train (74 433 khung)",
        "548 ảnh val", "RQ-C"]],
      [2.6, 4.2, 3.6, 2.6, 2.0], "Các bộ dữ liệu sử dụng")
para("Với COCO, 6 lớp được chia thành 3 cặp dễ nhầm lẫn (bicycle–motorcycle, car–truck, cat–dog) để mô phỏng lỗi sai lớp "
     "một cách thực tế. Ảnh huấn luyện được lấy luân phiên theo từng lớp để lớp hiếm không bị lấn át. Tập kiểm tra cố định "
     "cho mọi lượt chạy.")
para("Với VisDrone, các vùng “bỏ qua” (ignored region) và vùng đông người được chuyển thành khung đám đông (crowd) để "
     "không tính là lỗi khi đánh giá. Nhóm đã thử hai bộ dữ liệu giao thông Việt Nam và Ấn Độ (danny2507/vn-vehicle-yolo, UVH-26) "
     "nhưng loại bỏ vì nhãn gốc bỏ sót nhiều phương tiện, không đủ tin cậy để làm chuẩn đánh giá.")

heading("2.2. Các mô hình gán nhãn tự động", 2)
table(["Mô hình", "Họ kiến trúc", "Ngưỡng làm việc", "Ghi chú"],
      [["Grounding DINO tiny", "Grounding DINO", "0,35", "Đang dùng trong CV-Agent"],
       ["Grounding DINO base", "Grounding DINO", "0,35", "Cùng họ, lớn hơn"],
       ["OWLv2 base", "CLIP", "0,25", "Đang dùng trong CV-Agent"],
       ["YOLO-World v2 L", "CNN + bộ mã hóa văn bản CLIP", "0,25", ""],
       ["Florence-2 large", "Sinh chuỗi (seq2seq)", "–", "Tác vụ <OD>, không có điểm tin cậy"],
       ["Qwen2.5-VL 3B", "Mô hình ngôn ngữ thị giác", "–", "Chỉ dùng trên COCO"]],
      [3.8, 4.4, 2.6, 4.2], "Các mô hình gán nhãn")
para("Mỗi mô hình chạy một lần trên toàn bộ ảnh huấn luyện ở ngưỡng thấp; kết quả được lưu lại để các chính sách gộp nhãn "
     "tính toán lại mà không cần chạy GPU. Các chính sách gộp nhãn được xét gồm:")
bullet("**agent:** giữ khung mà cả Grounding DINO tiny và OWLv2 cùng phát hiện (luật hiện tại của CV-Agent);")
bullet("**single_<mô hình>:** chỉ dùng nhãn của một mô hình;")
bullet("**voteK_all:** gom các khung cùng lớp có IoU ≥ 0,5 từ tất cả mô hình, giữ cụm có ít nhất K mô hình đồng ý, "
       "khung cuối cùng là trung bình có trọng số; union_all tương ứng K = 1.")

heading("2.3. Các họ mô hình phát hiện đối tượng", 2)
table(["Họ", "Mô hình", "Cách gán mẫu khi học", "Cấu hình huấn luyện"],
      [["frcnn", "Faster R-CNN R50-FPN (torchvision)", "Hai giai đoạn; RPN và ROI lấy mẫu theo IoU",
        "SGD, lr 0,01, batch 8, 24 epoch, cạnh ngắn 512"],
       ["yolo", "YOLOv8s (Ultralytics)", "Một giai đoạn, không anchor; task-aligned assigner",
        "60 epoch, ảnh 640"],
       ["rtdetr", "RT-DETR, backbone ResNet-50 (timm)", "Transformer; so khớp Hungarian 1–1",
        "AdamW, 36 epoch, ảnh 640"]],
      [1.6, 4.4, 4.8, 4.2], "Các họ mô hình phát hiện")
para("Cả ba mô hình chỉ khởi tạo backbone từ trọng số huấn luyện trên ImageNet-1k, không dùng trọng số phát hiện huấn luyện trên COCO. "
     "Lý do: trọng số COCO đã học 6 lớp này từ nhãn sạch, sẽ che mất tác động của nhãn lỗi. Mô hình được đánh giá ở epoch cuối "
     "bằng pycocotools; không chọn mô hình dựa trên tập kiểm tra.")

# ---------------------------------------------------------------- 3
heading("3. PHƯƠNG PHÁP THỰC NGHIỆM", 1)
heading("3.1. RQ-B: Tiêm nhiễu có kiểm soát", 2)
para("Từ nhãn gốc COCO, tạo 4 loại lỗi với 2 mức 20% và 40% (tính theo số khung gốc):")
bullet("**Bỏ sót (missing):** xóa ngẫu nhiên khung;")
bullet("**Thừa khung (spurious):** thêm khung vào vùng nền (IoU < 0,1 với mọi khung thật), kích thước và lớp sao chép từ một khung thật;")
bullet("**Lệch vị trí (localization):** dời khung sao cho IoU với khung gốc nằm trong khoảng [0,35; 0,65];")
bullet("**Sai lớp (class):** đổi sang lớp cùng cặp dễ nhầm.")
para("Mỗi điều kiện huấn luyện 3 lần với 3 seed khác nhau cho cả 3 họ mô hình. Độ nhạy của một họ với một loại lỗi được "
     "tính bằng độ dốc của mức giảm AP tương đối (AP/AP_sạch − 1) theo tỉ lệ nhiễu. Sự khác biệt giữa các họ được kiểm định "
     "bằng ANOVA hai chiều (loại lỗi × họ mô hình) và hệ số Kendall τ giữa thứ tự mức hại.")
heading("3.2. RQ-A: Đánh giá chính sách gộp nhãn", 2)
para("Chất lượng nhãn của mỗi chính sách được đo so với nhãn gốc theo ba tầng:")
bullet("Hồ sơ lỗi: precision, recall, F1 và tỉ lệ từng loại lỗi, cùng đơn vị với RQ-B;")
bullet("Độ lệch phân phối: recall theo kích thước vật, kiểm định Kolmogorov–Smirnov trên diện tích khung;")
bullet("Huấn luyện ba họ mô hình trên nhãn của 5 chính sách đại diện (3 seed), so sánh AP đo được với AP dự đoán từ độ nhạy RQ-B.")
para("Để trả lời câu hỏi “thêm mô hình gán nhãn có luôn tốt hơn”, nghiên cứu đo hệ số miss lift = P(B sót | A sót) / P(B sót) "
     "cho từng cặp mô hình và đánh giá toàn bộ 79 tổ hợp con có từ 2 mô hình trở lên.")
heading("3.3. RQ-C: Chiến lược kết hợp người và tác tử", 2)
para("Trên VisDrone, công người được tính bằng số ảnh người phải gán hoặc sửa. Các chiến lược so sánh:")
table(["Chiến lược", "Ảnh người làm", "Mô tả"],
      [["clean", "2000", "Gán tay toàn bộ (mốc 100%)"],
       ["manual:100 / manual:300", "100 / 300", "Chỉ huấn luyện trên số ảnh gán tay (tăng số epoch tối đa 10 lần)"],
       ["policy:<tên>", "0", "Một chính sách gộp nhãn cố định, không cần người"],
       ["calib:100", "100", "Gán tay 100 ảnh; dùng chúng đo hồ sơ lỗi các chính sách, chọn chính sách có mức hại dự đoán nhỏ nhất "
                            "theo độ nhạy RQ-B; huấn luyện trên 100 ảnh người + nhãn tự động cho 1900 ảnh còn lại"],
       ["calib:100 + sửa 200 (có chủ đích)", "300", "Như trên, thêm sửa 200 ảnh có điểm “mức hại dự đoán” cao nhất"],
       ["calib:100 + sửa 200 (ngẫu nhiên)", "300", "Đối chứng: sửa 200 ảnh chọn ngẫu nhiên"]],
      [4.6, 2.4, 8.0], "Các chiến lược trong RQ-C")
heading("3.4. Môi trường thực nghiệm", 2)
bullet("Phần cứng: 1 GPU NVIDIA 16 GB; mỗi tiến trình giới hạn 10 GB bằng torch.cuda.set_per_process_memory_fraction;")
bullet("Phần mềm: Docker, PyTorch, Hugging Face Transformers, Ultralytics 8.4, pycocotools, statsmodels;")
bullet("Mỗi lượt huấn luyện chạy trong một tiến trình riêng; kết quả lưu dưới dạng metrics.json để có thể chạy tiếp khi gián đoạn;")
bullet("Tổng số lượt huấn luyện: 126 (COCO, RQ-A và RQ-B) và 55 (VisDrone, RQ-C), không lượt nào lỗi ở lần chạy cuối.")

# ---------------------------------------------------------------- 4
heading("4. KẾT QUẢ", 1)
heading("4.1. Quá trình huấn luyện", 2)
para("Hình 1 trình bày đường loss huấn luyện của ba họ mô hình trên nhãn sạch COCO. Cả ba mô hình hội tụ ổn định, loss giảm "
     "đều đến epoch cuối. Mức AP trên tập kiểm tra khi huấn luyện với nhãn sạch là 31,9% (YOLOv8s), 28,1% (Faster R-CNN) và "
     "20,9% (RT-DETR). Các giá trị này thấp hơn kết quả công bố trên toàn bộ COCO do chỉ dùng 2000 ảnh và không có trọng số "
     "phát hiện huấn luyện trước; điều này không ảnh hưởng đến kết luận vì nghiên cứu so sánh tương đối giữa các điều kiện.")
figure("h1_train_loss.png", "Loss huấn luyện của ba họ mô hình trên nhãn sạch COCO (trục tung RT-DETR theo thang log)")

heading("4.2. RQ-B: Ảnh hưởng của từng loại lỗi nhãn", 2)
figure("h2_noise_curves.png", "AP trên tập kiểm tra COCO theo tỉ lệ nhiễu của từng loại lỗi (trung bình 3 seed)")
table(["Họ mô hình", "Bỏ sót", "Thừa khung", "Lệch vị trí", "Sai lớp"],
      [["Faster R-CNN", "−0,52 ± 0,04", "−0,24 ± 0,03", "−0,53 ± 0,05", "−0,96 ± 0,03"],
       ["YOLOv8s", "−0,77 ± 0,04", "−0,13 ± 0,09", "−0,72 ± 0,06", "−1,07 ± 0,09"],
       ["RT-DETR", "−0,83 ± 0,23", "−1,23 ± 0,16", "−1,41 ± 0,30", "−1,50 ± 0,23"]],
      [3.4, 2.9, 2.9, 2.9, 2.9], "Độ nhạy: mức giảm AP tương đối trên mỗi đơn vị tỉ lệ nhiễu",
      note="Ví dụ: độ nhạy −1,07 nghĩa là 20% nhãn sai lớp làm AP của YOLOv8s giảm khoảng 21% so với nhãn sạch.")
figure("h3_sensitivity.png", "So sánh độ nhạy của ba họ mô hình với bốn loại lỗi nhãn", width=13)
table(["Yếu tố", "F", "p", "η² riêng phần"],
      [["Loại lỗi", "16,87", "< 0,0001", "0,46"],
       ["Họ mô hình", "50,12", "< 0,0001", "0,63"],
       ["Tỉ lệ nhiễu", "69,55", "< 0,0001", "0,54"],
       ["Loại lỗi × Họ mô hình", "4,55", "0,0007", "0,32"]],
      [5.0, 2.5, 2.5, 3.0], "Kết quả ANOVA hai chiều trên mức giảm AP tương đối")
para("Nhận xét:").paragraph_format.keep_with_next = True
bullet("Lỗi **sai lớp** gây hại nhiều nhất cho cả ba họ mô hình.")
bullet("Tương tác loại lỗi × họ mô hình có ý nghĩa thống kê (p = 0,0007), tức mức độ hại của mỗi loại lỗi khác nhau giữa các họ. "
       "Rõ nhất là lỗi **thừa khung**: gần như vô hại với YOLOv8s (−0,13) nhưng rất hại với RT-DETR (−1,23). Nguyên nhân có thể là "
       "cơ chế so khớp Hungarian 1–1 của RT-DETR buộc mô hình học dự đoán cả khung thừa, trong khi YOLO phân phối nhiều mẫu dương "
       "cho mỗi vật nên ít bị ảnh hưởng hơn.")
bullet("RT-DETR nhạy với mọi loại lỗi hơn hai họ còn lại, nhưng kết quả của RT-DETR cũng dao động lớn giữa các seed.")
bullet("Hệ số Kendall τ giữa thứ tự mức hại của các họ (0,33–0,67) không có ý nghĩa thống kê với 4 loại lỗi, nên chưa đủ cơ sở "
       "khẳng định thứ tự mức hại khác nhau hoàn toàn giữa các họ.")

heading("4.3. RQ-A: Chất lượng nhãn của các chính sách gộp", 2)
table(["Chính sách", "Precision", "Recall", "F1", "Recall vật nhỏ"],
      [["agent (luật hiện tại)", "0,871", "0,451", "0,594", "0,253"],
       ["vote2_all", "0,748", "0,735", "0,741", "0,572"],
       ["vote3_all", "0,839", "0,657", "0,737", "0,465"],
       ["vote4_all", "0,896", "0,564", "0,693", "0,349"],
       ["union_all", "0,501", "0,819", "0,622", "0,678"],
       ["single_gdino_base", "0,768", "0,686", "0,725", "0,520"],
       ["single_florence2", "0,724", "0,678", "0,700", "0,504"],
       ["single_owlv2", "0,684", "0,553", "0,612", "0,334"],
       ["single_qwen25vl", "0,574", "0,177", "0,270", "0,069"]],
      [5.0, 2.5, 2.5, 2.5, 2.5], "Chất lượng nhãn của các chính sách so với nhãn gốc COCO")
figure("h4_label_quality.png", "Precision, recall và F1 của một số chính sách gộp nhãn trên COCO")
para("Luật đồng thuận chặt của CV-Agent (agent) có precision cao (0,87) nhưng bỏ sót 55% số đối tượng; với vật nhỏ, recall chỉ còn 0,25. "
     "Trên VisDrone, tình trạng này nặng hơn: recall của agent chỉ còn 0,26 (bỏ sót 74%). Luật vote2_all cân bằng tốt nhất với F1 = 0,741.")
table(["Chính sách", "Faster R-CNN", "YOLOv8s", "RT-DETR"],
      [["Nhãn gốc (clean)", "28,1 ± 0,1", "31,9 ± 0,8", "20,9 ± 3,9"],
       ["agent", "26,3 ± 0,2", "28,8 ± 0,3", "20,0 ± 1,3"],
       ["single_gdino_base", "28,6 ± 0,0", "32,2 ± 0,3", "20,9 ± 4,4"],
       ["vote2_all", "28,9 ± 0,1", "32,9 ± 0,2", "21,0 ± 5,7"],
       ["vote3_all", "29,1 ± 0,1", "32,5 ± 0,5", "25,1 ± 1,0"],
       ["union_all", "26,5 ± 0,2", "31,9 ± 0,6", "9,1 ± 4,7"]],
      [4.4, 3.4, 3.4, 3.4], "AP (%) trên tập kiểm tra COCO khi huấn luyện bằng nhãn của từng chính sách")
figure("h5_policy_ap.png", "AP của ba họ mô hình khi huấn luyện bằng nhãn của từng chính sách (thanh sai số: độ lệch chuẩn theo seed)")
para("Nhận xét:").paragraph_format.keep_with_next = True
bullet("Luật agent cho AP thấp nhất ở Faster R-CNN và YOLOv8s, và AP vật nhỏ giảm rõ (ví dụ Faster R-CNN: 7,5 so với 12,5 của nhãn gốc).")
bullet("Chính sách tốt nhất phụ thuộc vào họ mô hình: union_all (gộp tất cả) không gây hại cho YOLOv8s (31,9, bằng nhãn gốc) nhưng "
       "làm AP của RT-DETR giảm hơn một nửa (9,1). Kết quả này nhất quán với độ nhạy cao của RT-DETR với lỗi thừa khung ở mục 4.2.")
bullet("Các chính sách vote2_all và vote3_all cho AP ngang hoặc cao hơn nhãn gốc COCO. Một phần nguyên nhân là nhãn gốc COCO cũng "
       "bỏ sót một số vật, nên một số khung bị tính là “thừa” thực ra là vật thật.")
bullet("Mức giảm AP dự đoán từ độ nhạy RQ-B xếp hạng đúng các chính sách (Spearman ρ = 0,9–1,0) nhưng ước lượng quá cao mức hại "
       "(sai số tuyệt đối trung bình 0,29–0,55). Như vậy, lỗi thật của mô hình gán nhãn ít hại hơn lỗi ngẫu nhiên cùng tỉ lệ, "
       "vì lỗi thật tập trung ở vật nhỏ và khó.")
para("Về câu hỏi thêm mô hình gán nhãn: các mô hình có xu hướng sai cùng nhau. Khi một mô hình bỏ sót một vật, khả năng mô hình khác "
     "cũng bỏ sót vật đó cao gấp 1,6–2,3 lần so với trường hợp độc lập; hai mô hình cùng họ Grounding DINO có hệ số này cao (2,18), "
     "còn OWLv2 thuộc họ khác có hệ số thấp hơn (1,63–1,74). Trong 79 tổ hợp con, chỉ 28 tổ hợp (35%) có F1 cao hơn mô hình tốt nhất "
     "trong tổ hợp. Ví dụ, ghép Grounding DINO tiny với base theo luật đồng thuận cho F1 0,678, thấp hơn base đứng riêng (0,725). "
     "Do đó, thêm mô hình không luôn giúp ích; cần gộp các mô hình khác họ và dùng luật bỏ phiếu phù hợp.")

heading("4.4. RQ-C: Tiết kiệm công gán nhãn trên VisDrone", 2)
table(["Chiến lược", "Ảnh người làm", "YOLOv8s", "Faster R-CNN"],
      [["Gán tay toàn bộ (clean)", "2000", "16,9 (100%)", "17,5 (100%)"],
       ["calib:100 + sửa 200 có chủ đích", "300", "14,6 (86%)", "15,7 (90%)"],
       ["calib:100 + sửa 200 ngẫu nhiên", "300", "14,3 (85%)", "15,1 (86%)"],
       ["manual:300", "300", "11,4 (68%)", "11,0 (63%)"],
       ["calib:100", "100", "13,9 (83%)", "14,8 (84%)"],
       ["manual:100", "100", "8,4 (50%)", "7,6 (43%)"],
       ["policy:vote2_all", "0", "13,7 (81%)", "14,2 (81%)"],
       ["policy:agent", "0", "10,1 (60%)", "10,3 (59%)"]],
      [5.6, 2.6, 3.4, 3.4], "AP (%) trên tập kiểm tra VisDrone và tỉ lệ so với gán tay toàn bộ",
      note="YOLOv8s: trung bình 3 seed; Faster R-CNN: trung bình 2 seed.")
figure("h6_rqc_cost.png", "AP theo số ảnh người phải gán hoặc sửa trên VisDrone")
figure("viz.jpg", "Ví dụ ảnh VisDrone: khung xanh lá là nhãn của người (gồm cả vùng bỏ qua), khung đỏ là nhãn tự động", width=15)
para("Nhận xét:").paragraph_format.keep_with_next = True
bullet("Với cùng 300 ảnh công người, kết hợp nhãn tự động cho 86–90% AP so với gán tay toàn bộ, trong khi chỉ huấn luyện trên "
       "300 ảnh gán tay đạt 63–68%. Tức là chỉ với khoảng 15% công sức (300/2000 ảnh) vẫn đạt gần 90% chất lượng.")
bullet("Chỉ cần đổi luật gộp từ agent sang vote2_all, AP tăng từ khoảng 60% lên 81% mà không tốn thêm công người.")
bullet("Bước hiệu chỉnh trên 100 ảnh luôn chọn vote2_all, trùng với chính sách tốt nhất khi huấn luyện thử tất cả. Tuy nhiên, trên "
       "VisDrone vote2_all vượt trội rõ ràng nên bước chọn này chưa thể hiện được giá trị riêng.")
bullet("Chọn ảnh sửa có chủ đích chỉ tốt hơn chọn ngẫu nhiên 0,3–0,6 AP, nhưng số khung người phải sửa nhiều hơn khoảng 45–50% "
       "(15 497–16 133 so với 10 704 khung), nên chưa thể kết luận cách chọn có chủ đích hiệu quả hơn khi tính theo số khung.")

# ---------------------------------------------------------------- 5
heading("5. THẢO LUẬN VÀ HẠN CHẾ", 1)
heading("5.1. Thảo luận", 2)
para("Kết quả cho thấy cách đánh giá chất lượng nhãn chỉ bằng tỉ lệ lỗi là chưa đủ. Hai bộ nhãn có cùng tỉ lệ lỗi có thể "
     "gây tác động rất khác nhau tùy vào loại lỗi, vị trí lỗi (vật nhỏ hay lớn) và họ mô hình sẽ được huấn luyện. "
     "Luật đồng thuận chặt, vốn được xem là an toàn vì giảm khung sai, thực tế lại gây hại do bỏ sót có hệ thống các vật nhỏ.")
heading("5.2. Hạn chế", 2)
bullet("Chưa thực nghiệm trên dữ liệu giao thông Việt Nam do chưa có bộ dữ liệu được gán nhãn đầy đủ; VisDrone (ảnh drone đô thị "
       "Trung Quốc) là bộ gần nhất có nhãn đầy đủ.")
bullet("Kết quả của RT-DETR dao động lớn giữa các seed, nên các con số riêng của họ này kém chắc chắn hơn.")
bullet("Công người được tính bằng số ảnh và số khung, chưa đo thời gian thao tác thực tế.")
bullet("Quy mô dữ liệu nhỏ (2000 ảnh, 6 lớp) và chỉ khởi tạo từ ImageNet; kết luận cần được kiểm chứng thêm ở quy mô lớn hơn.")
bullet("Mô hình Qwen2.5-VL 3B cho kết quả kém và không trả về khung nào trên VisDrone; chưa thử các mô hình ngôn ngữ thị giác lớn hơn.")

# ---------------------------------------------------------------- 6
heading("6. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN", 1)
heading("6.1. Kết luận", 2)
para("Báo cáo đã đánh giá có hệ thống việc dùng các mô hình nền tảng để gán nhãn tự động cho bài toán phát hiện đối tượng, "
     "với 181 lượt huấn luyện trên 3 họ mô hình và 2 bộ dữ liệu. Các kết luận chính:")
bullet("Lỗi sai lớp gây hại nhiều nhất; mức hại của các loại lỗi còn lại phụ thuộc vào họ mô hình, vì vậy chính sách gộp nhãn "
       "nên được chọn theo mô hình sẽ huấn luyện.")
bullet("Luật đồng thuận chặt giữa hai mô hình đang dùng trong CV-Agent làm mất nhiều vật nhỏ và giảm chất lượng mô hình; "
       "luật bỏ phiếu “ít nhất 2 trong 5–6 mô hình” cho kết quả tốt và ổn định trên cả hai bộ dữ liệu.")
bullet("Thêm mô hình gán nhãn không luôn giúp ích vì các mô hình có xu hướng sai cùng nhau, nhất là các mô hình cùng họ.")
bullet("Kết hợp 300 ảnh gán tay với nhãn tự động đạt 86–90% chất lượng của việc gán tay toàn bộ 2000 ảnh, tương ứng giảm khoảng "
       "85% công gán nhãn.")
heading("6.2. Hướng phát triển", 2)
bullet("Cập nhật luật gộp nhãn của CV-Agent sang bỏ phiếu ít nhất 2 mô hình trên 5–6 mô hình gán nhãn.")
bullet("Gán nhãn tay 300–500 ảnh giao thông Việt Nam để lặp lại thí nghiệm RQ-C đúng bối cảnh ứng dụng.")
bullet("Đo thời gian duyệt và sửa nhãn thực tế qua giao diện của CV-Agent để thay cho cách tính theo số ảnh.")
bullet("Bổ sung số seed cho RT-DETR để giảm độ bất định của kết quả.")

# ---------------------------------------------------------------- Ref
heading("TÀI LIỆU THAM KHẢO", 1)
refs = [
    "T.-Y. Lin et al., “Microsoft COCO: Common Objects in Context,” ECCV, 2014.",
    "P. Zhu et al., “Detection and Tracking Meet Drones Challenge,” IEEE TPAMI, 2021.",
    "S. Ren, K. He, R. Girshick, J. Sun, “Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks,” NeurIPS, 2015.",
    "G. Jocher, A. Chaurasia, J. Qiu, “Ultralytics YOLOv8,” phần mềm mã nguồn mở, 2023.",
    "Y. Zhao et al., “DETRs Beat YOLOs on Real-time Object Detection,” CVPR, 2024.",
    "S. Liu et al., “Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection,” ECCV, 2024.",
    "M. Minderer, A. Gritsenko, N. Houlsby, “Scaling Open-Vocabulary Object Detection,” NeurIPS, 2023.",
    "T. Cheng et al., “YOLO-World: Real-Time Open-Vocabulary Object Detection,” CVPR, 2024.",
    "B. Xiao et al., “Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks,” CVPR, 2024.",
    "S. Bai et al., “Qwen2.5-VL Technical Report,” arXiv:2502.13923, 2025.",
]
for i, ref in enumerate(refs, 1):
    p = para(f"[{i}] {ref}", indent=False, size=12, after=3)
    p.paragraph_format.left_indent = Cm(0.8)
    p.paragraph_format.first_line_indent = Cm(-0.8)

doc.save(OUT)
print(OUT)
