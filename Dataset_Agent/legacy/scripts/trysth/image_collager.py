"""
Image Collager Module — Grid Builder cho Vision AI Models
═════════════════════════════════════════════════════════
Tách biệt module ghép ảnh grid từ Gemini Image Classifier:
- Đọc đa dạng định dạng (.jpg, .png, .webp, .bmp, .gif,...)
- Xử lý EXIF rotation (xoay đúng chiều ảnh chụp)
- Xử lý nền trong suốt của PNG/WebP (RGBA -> RGB trên nền trắng/tối)
- Ghép N ảnh thành lưới (1x1, 2x2, 3x3, 4x4) kèm nhãn số nổi bật
"""
import io
import logging
from pathlib import Path
from typing import List, Tuple, Union
from PIL import Image, ImageDraw, ImageOps

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}


class ImageCollager:
    """
    Module chuyên ghép nhiều ảnh thành 1 ảnh lưới (Grid Image) phục vụ Batch Vision Processing.
    """

    def __init__(
        self,
        grid_size: int = 2,
        max_image_size: int = 1024,
        bg_color: Tuple[int, int, int] = (30, 30, 30),
        alpha_bg_color: Tuple[int, int, int] = (255, 255, 255),
    ):
        """
        Args:
            grid_size: Kích thước lưới (2 -> 2x2 = 4 ảnh, 3 -> 3x3 = 9 ảnh)
            max_image_size: Kích thước cạnh dài tối đa của bức ảnh lưới kết quả (pixel)
            bg_color: Màu nền lưới phan cách (RGB tuple)
            alpha_bg_color: Màu nền thay thế cho vùng trong suốt của PNG/WebP (RGB tuple)
        """
        self.grid_size = max(1, min(grid_size, 5))
        self.max_image_size = max_image_size
        self.bg_color = bg_color
        self.alpha_bg_color = alpha_bg_color

    def load_and_normalize_image(self, img_path: Union[str, Path]) -> Image.Image:
        """
        Đọc và chuẩn hóa 1 ảnh bất kỳ (.jpg, .png, .webp,...):
        1. Xoay ảnh chuẩn theo EXIF orientation.
        2. Chuyển đổi RGBA / LA / P trong suốt về RGB trên nền màu alpha_bg_color.
        """
        img = Image.open(str(img_path))
        img.load()

        # 1. Tự động xoay theo EXIF tag nếu có
        try:
            img = ImageOps.exif_transpose(img)
        except Exception:
            pass

        # 2. Xử lý kịch bản ảnh có Alpha / Transparency (PNG, WebP)
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            # Convert sang RGBA chuẩn để lấy channel alpha (index 3)
            rgba_img = img.convert("RGBA")
            bg = Image.new("RGB", rgba_img.size, self.alpha_bg_color)
            bg.paste(rgba_img, mask=rgba_img.split()[3])
            img = bg
        elif img.mode != "RGB":
            img = img.convert("RGB")

        return img

    def build_grid(self, image_paths: List[Union[str, Path]]) -> Tuple[bytes, int]:
        """
        Ghép danh sách ảnh truyền vào thành 1 bức ảnh lưới dạng JPEG bytes.

        Returns:
            Tuple[jpeg_bytes, count_processed]
        """
        gs = self.grid_size
        capacity = gs * gs
        batch = image_paths[:capacity]

        cell_size = self.max_image_size // gs
        grid_w = cell_size * gs
        grid_h = cell_size * gs

        grid_img = Image.new("RGB", (grid_w, grid_h), color=self.bg_color)
        draw = ImageDraw.Draw(grid_img)

        actual_count = 0
        for i, path in enumerate(batch):
            row, col = divmod(i, gs)
            x, y = col * cell_size, row * cell_size

            try:
                img = self.load_and_normalize_image(path)
                img.thumbnail((cell_size, cell_size), Image.LANCZOS)

                # Căn giữa ảnh trong ô lưới
                px = x + (cell_size - img.width) // 2
                py = y + (cell_size - img.height) // 2
                grid_img.paste(img, (px, py))
                actual_count += 1
            except Exception as e:
                logger.warning(f"[Collager] Lỗi đọc ảnh {path}: {e}")

            # Vẽ nhãn số (1..N) góc trái-trên của từng ô (chữ to, rõ ràng cho Gemini Vision)
            label = str(i + 1)
            font_size = max(22, cell_size // 12)  # Co font phu hop voi cell (24-36px)
            try:
                from PIL import ImageFont
                font = ImageFont.load_default(size=font_size)
            except Exception:
                font = None

            pad = 6
            text_x = x + pad
            text_y = y + pad

            # Tính toán kích thước chữ chính xác theo font to
            bbox = draw.textbbox((text_x, text_y), label, font=font)
            rect_box = [bbox[0] - 5, bbox[1] - 4, bbox[2] + 5, bbox[3] + 4]

            # Khối nền đen bảo vệ + chữ vàng to nổi bật
            draw.rectangle(rect_box, fill=(0, 0, 0))
            draw.text((text_x, text_y), label, fill=(255, 220, 0), font=font)

        # Vẽ đường kẻ ngăn cách giữa các ô lưới
        for r in range(1, gs):
            draw.line([(0, r * cell_size), (grid_w, r * cell_size)], fill=(80, 80, 80), width=2)
        for c in range(1, gs):
            draw.line([(c * cell_size, 0), (c * cell_size, grid_h)], fill=(80, 80, 80), width=2)

        # Xuất ra định dạng JPEG bytes chất lượng cao 85%
        buf = io.BytesIO()
        grid_img.save(buf, format="JPEG", quality=85, optimize=True)
        return buf.getvalue(), actual_count

    def save_grid(self, image_paths: List[Union[str, Path]], output_path: Union[str, Path]) -> int:
        """
        Ghép ảnh và lưu trực tiếp ra file trên đĩa.
        """
        jpeg_bytes, count = self.build_grid(image_paths)
        output_p = Path(output_path)
        output_p.parent.mkdir(parents=True, exist_ok=True)
        output_p.write_bytes(jpeg_bytes)
        return count
