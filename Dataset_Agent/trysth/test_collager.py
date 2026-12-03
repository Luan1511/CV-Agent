"""
Test Script cho Module ImageCollager — FULL DATASET TEST
═════════════════════════════════════════════════════════
Ghép TOÀN BỘ ảnh trong dataset crawl thành các bức ảnh lưới (Grid) 
để đo hiệu năng và kiểm tra chất lượng trước khi gửi Gemini Vision.
"""
import argparse
import sys
import time
from pathlib import Path

# Thêm thư mục trysth vào sys.path để import
sys.path.insert(0, str(Path(__file__).parent))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from image_collager import ImageCollager, IMAGE_EXTENSIONS


def run_full_test(grid_size: int = 3, max_image_size: int = 1200):
    print("=" * 65)
    print(f"  IMAGE COLLAGER — FULL DATASET BATCH TEST (Grid {grid_size}x{grid_size})")
    print("=" * 65)

    # 1. Định vị thư mục ảnh raw
    raw_dir = Path(__file__).parent.parent / "data" / "raw" / "webcrawl__black_soldier_larvae"
    if not raw_dir.exists():
        print(f"[X] Không tìm thấy thư mục ảnh: {raw_dir}")
        return

    # Lấy toàn bộ danh sách ảnh hỗ trợ
    all_images = sorted([
        p for p in raw_dir.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    ])

    if not all_images:
        print(f"[X] Không có ảnh nào trong {raw_dir.name}")
        return

    total_images = len(all_images)
    print(f"[+] Tìm thấy tổng cộng: {total_images} ảnh trong '{raw_dir.name}'")

    # Thống kê định dạng file
    by_suffix = {}
    total_raw_bytes = 0
    for img in all_images:
        ext = img.suffix.lower()
        by_suffix[ext] = by_suffix.get(ext, 0) + 1
        total_raw_bytes += img.stat().st_size

    print(f"[+] Định dạng: {by_suffix}")
    print(f"[+] Dung lượng gốc: {total_raw_bytes / (1024 * 1024):.2f} MB")

    # Tạo thư mục đầu ra
    output_dir = Path(__file__).parent / "output" / f"full_grids_{grid_size}x{grid_size}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Clean old batch files in target output dir
    for old_f in output_dir.glob("batch_*.jpg"):
        try:
            old_f.unlink()
        except Exception:
            pass

    # 2. Khởi tạo Collager
    collager = ImageCollager(grid_size=grid_size, max_image_size=max_image_size)
    batch_capacity = grid_size * grid_size

    # Chia toàn bộ ảnh thành các batch
    batches = [all_images[i : i + batch_capacity] for i in range(0, total_images, batch_capacity)]
    print(f"[+] Số lượng Lưới ảnh (Grid Files) sẽ tạo: {len(batches)} (Giảm {round((1 - len(batches)/total_images)*100)}% API calls)")
    print("-" * 65)

    total_grid_bytes = 0
    t_start = time.monotonic()

    # 3. Tiến hành ghép toàn bộ dataset
    for idx, batch in enumerate(batches, 1):
        out_filename = output_dir / f"batch_{idx:02d}.jpg"
        t0 = time.monotonic()
        count = collager.save_grid(batch, out_filename)
        t1 = time.monotonic()

        file_size_kb = out_filename.stat().st_size / 1024
        total_grid_bytes += out_filename.stat().st_size
        elapsed_ms = (t1 - t0) * 1000

        first_last = f"{batch[0].name} .. {batch[-1].name}" if len(batch) > 1 else batch[0].name
        print(f"  [Batch {idx:02d}/{len(batches):02d}] {count:2d} ảnh -> {out_filename.name} ({file_size_kb:5.1f} KB) | {elapsed_ms:5.1f}ms | ({first_last})")

    t_end = time.monotonic()
    total_sec = t_end - t_start

    # 4. Thống kê kết quả
    print("-" * 65)
    print("  KẾT QUẢ THỬ NGHIỆM TỔNG THỂ (FULL DATASET SUMMARY):")
    print(f"  - Tổng số ảnh đầu vào  : {total_images} ảnh")
    print(f"  - Số file Grid tạo ra  : {len(batches)} file JPEGs (tương ứng {len(batches)} API calls)")
    print(f"  - Dung lượng ảnh gốc   : {total_raw_bytes / (1024 * 1024):.2f} MB")
    print(f"  - Dung lượng Grids tạo : {total_grid_bytes / (1024 * 1024):.2f} MB")
    print(f"  - Tổng thời gian ghép  : {total_sec:.2f} giây ({total_sec / total_images * 1000:.1f} ms/ảnh)")
    print(f"  - Thư mục chứa kết quả : {output_dir.resolve()}")
    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test full dataset image grid collaging.")
    parser.add_argument("--grid-size", "-g", type=int, default=3, choices=[2, 3, 4],
                        help="Grid dimensions: 2=2x2, 3=3x3, 4=4x4 [default: 3]")
    parser.add_argument("--max-size", "-m", type=int, default=1200,
                        help="Max resolution of output grid JPEG [default: 1200]")
    args = parser.parse_args()

    run_full_test(grid_size=args.grid_size, max_image_size=args.max_size)
