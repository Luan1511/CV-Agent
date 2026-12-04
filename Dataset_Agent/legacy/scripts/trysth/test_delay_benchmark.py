"""
Gemini Vision API Delay Benchmark Test
══════════════════════════════════════
Thử nghiệm chạy thực tế trên toàn bộ dataset đã ghép ảnh (Grid Files)
với các mức delay khác nhau (vd: 0s, 2s, 4s, 6s, 12s) để tìm mức delay tối ưu nhất.

Cách dùng:
  python trysth/test_delay_benchmark.py --delay 2.0
  python trysth/test_delay_benchmark.py --delay 4.0 --model gemini-2.5-flash
"""
import argparse
import asyncio
import os
import sys
import time
from pathlib import Path
from dotenv import load_dotenv

# Path setup
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from image_collager import ImageCollager, IMAGE_EXTENSIONS
from src.tools.gemini_validator import GRID_CLASSIFY_PROMPT, GeminiImageClassifier


async def run_benchmark(delay_sec: float, model_name: str, class_name: str = "black soldier larvae"):
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        print("[X] GEMINI_API_KEY chưa được cài đặt trong .env!")
        return

    print("=" * 70)
    print(f"  BENCHMARK GEMINI VISION DELAY: {delay_sec:.1f}s | MODEL: {model_name}")
    print("=" * 70)

    # 1. Tìm hoặc tạo lại danh sách file Grid
    grid_dir = Path(__file__).parent / "output" / "full_grids_3x3"
    grid_files = sorted(list(grid_dir.glob("batch_*.jpg"))) if grid_dir.exists() else []

    if not grid_files:
        print("[!] Chưa có file Grid sẵn. Đang khởi tạo ghép ảnh từ raw data...")
        raw_dir = Path(__file__).parent.parent / "data" / "raw" / "webcrawl__black_soldier_larvae"
        if not raw_dir.exists():
            print(f"[X] Không tìm thấy thư mục raw ảnh: {raw_dir}")
            return
        all_imgs = sorted([p for p in raw_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS])
        collager = ImageCollager(grid_size=3, max_image_size=1200)
        grid_dir.mkdir(parents=True, exist_ok=True)
        batches = [all_imgs[i:i+9] for i in range(0, len(all_imgs), 9)]
        for idx, b in enumerate(batches, 1):
            collager.save_grid(b, grid_dir / f"batch_{idx:02d}.jpg")
        grid_files = sorted(list(grid_dir.glob("batch_*.jpg")))

    print(f"[+] Tìm thấy {len(grid_files)} file Grids để gửi cho Gemini Vision API")
    print(f"[+] Mức delay cấu hình giữa các request: {delay_sec:.1f} giây")
    print("-" * 70)

    # 2. Khởi tạo Gemini Client SDK mới
    try:
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=api_key)
    except ImportError:
        print("[X] Chưa cài google-genai. Run: pip install google-genai")
        return

    prompt = GRID_CLASSIFY_PROMPT.format(n=9, class_name=class_name)

    success_count = 0
    rate_limit_count = 0
    other_err_count = 0
    latencies = []

    t_bench_start = time.monotonic()

    for idx, grid_path in enumerate(grid_files, 1):
        # Thực hiện delay (trừ request đầu tiên)
        if idx > 1 and delay_sec > 0:
            print(f"  [Wait] Đang nghỉ {delay_sec:.1f}s trước request {idx}...")
            await asyncio.sleep(delay_sec)

        grid_bytes = grid_path.read_bytes()
        image_part = types.Part.from_bytes(data=grid_bytes, mime_type="image/jpeg")

        t0 = time.monotonic()
        try:
            response = await client.aio.models.generate_content(
                model=model_name,
                contents=[prompt, image_part],
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=128,
                ),
            )
            t1 = time.monotonic()
            elapsed_ms = (t1 - t0) * 1000
            latencies.append(elapsed_ms)

            # Extract text
            parts = getattr(response.candidates[0].content, "parts", [])
            texts = [getattr(p, "text", "") for p in parts if getattr(p, "text", None)]
            raw_text = "".join(texts).strip()

            success_count += 1
            print(f"  [Batch {idx:02d}/{len(grid_files):02d}] ✅ SUCCESS ({elapsed_ms:6.1f}ms) | Res: {raw_text[:40]}")

        except Exception as e:
            t1 = time.monotonic()
            elapsed_ms = (t1 - t0) * 1000
            err_msg = str(e)
            is_429 = any(x in err_msg for x in ("429", "RESOURCE_EXHAUSTED", "quota"))

            if is_429:
                rate_limit_count += 1
                print(f"  [Batch {idx:02d}/{len(grid_files):02d}] ⛔ 429 RATE LIMIT EXHAUSTED ({elapsed_ms:6.1f}ms) | {err_msg[:80]}")
            else:
                other_err_count += 1
                print(f"  [Batch {idx:02d}/{len(grid_files):02d}] ❌ ERROR ({elapsed_ms:6.1f}ms) | {err_msg[:80]}")

    t_bench_end = time.monotonic()
    total_sec = t_bench_end - t_bench_start

    # 3. Báo cáo kết quả Benchmark
    avg_latency = (sum(latencies) / len(latencies)) if latencies else 0

    print("-" * 70)
    print("  KẾT QUẢ BENCHMARK DÙNG THỰC TẾ (BENCHMARK SUMMARY):")
    print(f"  - Model thử nghiệm      : {model_name}")
    print(f"  - Mức delay thiết lập  : {delay_sec:.1f} giây")
    print(f"  - Tổng số file Grids   : {len(grid_files)} (tương ứng ~84 ảnh raw)")
    print(f"  - Requests THÀNH CÔNG  : {success_count} / {len(grid_files)}")
    print(f"  - Lỗi 429 RATE LIMIT   : {rate_limit_count}")
    print(f"  - Lỗi khác            : {other_err_count}")
    print(f"  - Độ trễ trung bình    : {avg_latency:.1f} ms / request")
    print(f"  - Tổng thời gian chạy  : {total_sec:.2f} giây")
    
    if rate_limit_count == 0:
        print(f"\n  [RESULT] 🎉 Mức delay {delay_sec:.1f}s HOẠT ĐỘNG HOÀN HẢO! Không chạm Rate Limit!")
    else:
        print(f"\n  [RESULT] ⚠️ Mức delay {delay_sec:.1f}s quá nhanh! Bị chạm Rate Limit {rate_limit_count} lần. Hãy tăng delay!")
    print("=" * 70)
    await asyncio.sleep(0.5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark Gemini Vision delay between batch grid requests.")
    parser.add_argument("--delay", "-d", type=float, default=2.0,
                        help="Delay in seconds between API requests (e.g. 0.0, 2.0, 4.0, 6.0, 12.0) [default: 2.0]")
    parser.add_argument("--model", "-m", type=str, default="",
                        help="Model name (default: GEMINI_CLASSIFY_MODEL from .env or gemini-2.5-flash)")
    args = parser.parse_args()

    model = args.model or os.getenv("GEMINI_CLASSIFY_MODEL", "gemini-2.5-flash")
    asyncio.run(run_benchmark(delay_sec=args.delay, model_name=model))
