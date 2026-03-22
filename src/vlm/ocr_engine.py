"""Stage 2 — VLM-based direct OCR for handwritten text recognition."""

from PIL import Image

from src.vlm.groq_client import GroqClient


FULL_PAGE_PROMPT = """You are an expert paleographer specializing in early modern Spanish manuscripts (16th-18th century).
Carefully transcribe the MAIN BODY TEXT of this manuscript page.

Instructions:
- Read the text in the natural reading order (top to bottom, left to right)
- Preserve original spelling exactly as written — do NOT modernize or correct anything
- Preserve original capitalization and punctuation
- Maintain line breaks as they appear in the manuscript
- For characters you are unsure about, give your BEST GUESS based on context — do not skip anything
- Do NOT include page numbers, folio numbers, or archival reference numbers
- Do NOT include marginal annotations or side notes
- Do NOT use LaTeX, markdown, or any special formatting — plain text only
- Do NOT add [margin:] tags or bracket annotations

Return ONLY the body text transcription, no commentary or explanations."""


REGION_PROMPT = """You are an expert paleographer specializing in early modern Spanish manuscripts (16th-18th century).
Transcribe the handwritten text in this image exactly as written.
- Preserve original spelling, capitalization, and punctuation
- Give your best guess for any unclear characters — do not skip or leave blanks
- Maintain line breaks as they appear

Return ONLY the transcription, no commentary."""


def ocr_region(client: GroqClient, image: Image.Image) -> str:
    """Transcribe text from a manuscript image region.

    Args:
        client: GroqClient instance.
        image: Image of the text region.

    Returns:
        Transcribed text.
    """
    return client.vision_query(image, REGION_PROMPT)


def ocr_full_page(client: GroqClient, page_image: Image.Image) -> str:
    """Transcribe an entire manuscript page in one pass.

    Args:
        client: GroqClient instance.
        page_image: Full page image.

    Returns:
        Full page transcription.
    """
    return client.vision_query(page_image, FULL_PAGE_PROMPT)


def ocr_with_ensemble(client: GroqClient, image: Image.Image,
                      num_passes: int = 3) -> dict:
    """Run multiple OCR passes and return all results for comparison.

    Args:
        client: GroqClient instance.
        image: Image to transcribe.
        num_passes: Number of passes for consistency check.

    Returns:
        Dict with 'primary' and 'passes' keys.
    """
    primary = ocr_full_page(client, image)

    extra_passes = []
    for _ in range(num_passes - 1):
        extra = ocr_full_page(client, image)
        extra_passes.append(extra)

    return {
        "primary": primary,
        "extra_passes": extra_passes,
    }
