"""DOCX parser — extracts ground truth text from .docx transcription files."""

import re

from docx import Document
from pathlib import Path


def parse_docx(docx_path: str) -> str:
    """Extract all text from a .docx file.

    Args:
        docx_path: Path to the .docx file.

    Returns:
        Full text content as a single string.
    """
    doc = Document(docx_path)
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    return "\n".join(paragraphs)


def parse_transcription(docx_path: str) -> dict[str, str]:
    """Parse a transcription .docx file, stripping NOTES header and splitting by PDF page markers.

    These files have a NOTES section at the top followed by page transcriptions
    marked with 'PDF p1', 'PDF p2', etc.

    Args:
        docx_path: Path to the .docx transcription file.

    Returns:
        Dict mapping page IDs ('p1', 'p2', ...) to transcription text.
    """
    raw = parse_docx(docx_path)
    lines = raw.split("\n")

    # Find first 'PDF pN' marker — everything before is notes
    pages = {}
    current_page = None
    current_lines = []

    for line in lines:
        marker = re.match(r'^PDF\s+p(\d+)\s*$', line.strip(), re.IGNORECASE)
        if marker:
            if current_page is not None and current_lines:
                pages[current_page] = "\n".join(current_lines)
            current_page = f"p{marker.group(1)}"
            current_lines = []
        elif current_page is not None:
            current_lines.append(line)

    if current_page is not None and current_lines:
        pages[current_page] = "\n".join(current_lines)

    return pages


def parse_docx_by_pages(docx_path: str) -> list[str]:
    """Extract text from a .docx file, split by page breaks.

    Args:
        docx_path: Path to the .docx file.

    Returns:
        List of text strings, one per page.
    """
    doc = Document(docx_path)
    pages = []
    current_page = []

    for paragraph in doc.paragraphs:
        # Check for page breaks in paragraph runs
        has_page_break = False
        for run in paragraph.runs:
            if run._element.xml and "w:br" in run._element.xml and 'w:type="page"' in run._element.xml:
                has_page_break = True
                break

        if has_page_break and current_page:
            pages.append("\n".join(current_page))
            current_page = []

        if paragraph.text.strip():
            current_page.append(paragraph.text)

    if current_page:
        pages.append("\n".join(current_page))

    return pages


def save_ground_truth(docx_path: str, output_dir: str) -> str:
    """Parse a .docx and save as plain text.

    Args:
        docx_path: Path to the .docx file.
        output_dir: Directory to save the .txt output.

    Returns:
        Path to the saved text file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    text = parse_docx(docx_path)
    txt_name = Path(docx_path).stem + ".txt"
    save_path = output_dir / txt_name

    save_path.write_text(text, encoding="utf-8")
    return str(save_path)
