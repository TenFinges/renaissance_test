"""PDF page extractor — converts PDF documents to page images."""

import fitz  # PyMuPDF
from pathlib import Path
from PIL import Image
import io

# Allow large scanned document images
Image.MAX_IMAGE_PIXELS = None


def extract_pages(pdf_path: str, output_dir: str, dpi: int = 300) -> list[str]:
    """Extract all pages from a PDF as PNG images.

    Args:
        pdf_path: Path to the input PDF file.
        output_dir: Directory to save extracted page images.
        dpi: Resolution for rendering (default 300).

    Returns:
        List of paths to saved page images.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pdf_name = Path(pdf_path).stem
    doc = fitz.open(pdf_path)
    saved_paths = []

    zoom = dpi / 72  # 72 is default PDF DPI
    matrix = fitz.Matrix(zoom, zoom)

    for page_num in range(len(doc)):
        page = doc[page_num]
        pix = page.get_pixmap(matrix=matrix)

        img_bytes = pix.tobytes("png")
        img = Image.open(io.BytesIO(img_bytes))

        filename = f"{pdf_name}_page_{page_num + 1:04d}.png"
        save_path = output_dir / filename
        img.save(save_path, "PNG")
        saved_paths.append(str(save_path))

    doc.close()
    return saved_paths


def extract_pages_as_images(pdf_path: str, dpi: int = 300) -> list[Image.Image]:
    """Extract all pages from a PDF as PIL Image objects (in-memory).

    Args:
        pdf_path: Path to the input PDF file.
        dpi: Resolution for rendering.

    Returns:
        List of PIL Image objects.
    """
    doc = fitz.open(pdf_path)
    images = []

    zoom = dpi / 72
    matrix = fitz.Matrix(zoom, zoom)

    for page_num in range(len(doc)):
        page = doc[page_num]
        pix = page.get_pixmap(matrix=matrix)
        img_bytes = pix.tobytes("png")
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        images.append(img)

    doc.close()
    return images
