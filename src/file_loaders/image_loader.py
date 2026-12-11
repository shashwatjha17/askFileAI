from src.file_loaders.base_loader import BaseFileLoader
import os
import shutil
import sys

try:
    import pytesseract
    from PIL import Image

    # pytesseract finds `tesseract` on PATH (Homebrew, apt, etc.). The Windows
    # installer doesn't add itself to PATH, so fall back to its default location.
    if sys.platform == "win32" and shutil.which("tesseract") is None:
        _win_default = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        if os.path.exists(_win_default):
            pytesseract.pytesseract.tesseract_cmd = _win_default

    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False


class ImageLoader(BaseFileLoader):
    """Load images with OCR"""

    def load(self, file_path: str) -> str:
        if not TESSERACT_AVAILABLE:
            return "OCR not available. Install pytesseract and Pillow to process images."

        try:
            image = Image.open(file_path)
            text = pytesseract.image_to_string(image)
            return f"[OCR from image: {os.path.basename(file_path)}]\n\n{text}"
        except pytesseract.TesseractNotFoundError:
            raise Exception(
                "Tesseract is not installed or not on PATH. "
                "Install it (macOS: `brew install tesseract`, "
                "Ubuntu: `apt install tesseract-ocr`) and try again."
            )
        except Exception as e:
            raise Exception(f"Error processing image: {str(e)}")
