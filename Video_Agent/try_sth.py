import os
import subprocess
import time
from google import genai
from google.genai import types

# 1. Cấu hình ban đầu
SPEED_FACTOR = 1.5  # Hệ số tăng tốc (1.5x)
video_path = "YTSave_YouTube_10-Cach-tang-DE-XUAT-phien-LIVESTREAM-TI_Media_18W55D0Gom0_002_720p.mp4"
sped_up_video_path = f"spedup_{SPEED_FACTOR}x_" + os.path.basename(video_path)

# Lấy API Key từ biến môi trường (ưu tiên an toàn hơn hardcode trực tiếp)
api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("Set GEMINI_API_KEY before running this script.")
client = genai.Client(api_key=api_key)


# 2. Hàm tăng tốc video bằng ffmpeg
def speed_up_video(input_path: str, output_path: str, speed: float = 1.5):
    print(f"Đang xử lý tăng tốc video lên {speed}x...")

    # Bộ lọc ffmpeg: setpts rút ngắn hình ảnh, atempo tăng tốc âm thanh
    # Ví dụ speed = 1.5 -> setpts = 1/1.5 = 0.6667
    pts_factor = 1.0 / speed
    vf_filter = f"setpts={pts_factor}*PTS"
    af_filter = f"atempo={speed}"

    cmd = [
        "ffmpeg",
        "-y",  # Ghi đè file nếu đã tồn tại
        "-i",
        input_path,
        "-filter:v",
        vf_filter,
        "-filter:a",
        af_filter,
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "28",  # Nén nhẹ thêm dung lượng
        "-c:a",
        "aac",
        output_path,
    ]

    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        raise RuntimeError(
            f"Lỗi khi chạy ffmpeg: {result.stderr.decode('utf-8')}"
        )

    print(f"Tăng tốc hoàn tất. Đã tạo file: {output_path}")


# 3. Thực hiện tăng tốc video
speed_up_video(video_path, sped_up_video_path, speed=SPEED_FACTOR)

# 4. Tải video đã tăng tốc lên Gemini Cloud
print(f"\nĐang tải lên file: {sped_up_video_path}...")
video_file = client.files.upload(file=sped_up_video_path)
print(f"Upload hoàn tất. File URI: {video_file.uri}")

# 5. Chờ Google xử lý video
while video_file.state.name == "PROCESSING":
    print("Đang xử lý video trên cloud, vui lòng đợi trong giây lát...")
    time.sleep(5)
    video_file = client.files.get(name=video_file.name)

if video_file.state.name == "FAILED":
    raise ValueError(f"Xử lý video thất bại: {video_file.error.message}")

print("Video đã sẵn sàng. Đang gửi yêu cầu phân tích...")

# 6. Prompt hướng dẫn mô hình (Có nhắc nhở về việc quy đổi mốc thời gian gốc)
prompt = f"""
Video bạn đang xem đã được tăng tốc độ lên {SPEED_FACTOR}x so với video gốc nhằm tối ưu hóa xử lý.

Hãy thực hiện nhiệm vụ:
1. Xác định các đoạn dư thừa cần cắt bỏ như: Intro mở đầu, chào hỏi lan man, ngắt quãng nghỉ dài, nói lặp ý/thừa thãi, kêu gọi follow quá đà,... Tôi chỉ muốn giữ lại các phần kiến thức cốt lõi.
2. Trình bày danh sách đoạn cắt dạng bảng gồm các cột:
   - Mốc thời gian trên video hiện tại [MM:SS]
   - Mốc thời gian quy đổi trên VIDEO GỐC (Nhân số giây với {SPEED_FACTOR}) [MM:SS]
   - Nội dung đoạn đó
   - Lý do nên cắt bỏ
"""

# 7. Gọi mô hình phân tích
response = client.models.generate_content(
    model="gemini-3.6-flash",
    contents=[video_file, prompt],
    config=types.GenerateContentConfig(
        temperature=0.2,
    ),
)

print("\n--- KẾT QUẢ PHÂN TÍCH ĐOẠN CẮT BỎ ---\n")
print(response.text)

# 8. Thống kê token
if hasattr(response, "usage_metadata") and response.usage_metadata:
    print("\n--- THỐNG KÊ TOKEN SỬ DỤNG ---")
    print(f"- Prompt Tokens: {response.usage_metadata.prompt_token_count}")
    print(
        f"- Response Tokens: {response.usage_metadata.candidates_token_count}"
    )
    print(
        f"- Tổng số token đã sử dụng: {response.usage_metadata.total_token_count}"
    )

# 9. Dọn dẹp tài nguyên
client.files.delete(name=video_file.name)
print("\nĐã xóa file tạm trên Gemini Cloud.")

if os.path.exists(sped_up_video_path):
    os.remove(sped_up_video_path)
    print("Đã xóa file video 1.5x tạm trên máy cục bộ.")