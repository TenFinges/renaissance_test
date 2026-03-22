"""Stage 4 — VLM verification pass: cross-check transcription against source image."""

import re

from PIL import Image

from src.vlm.groq_client import GroqClient


VERIFICATION_PROMPT_TEMPLATE = """You are verifying an OCR transcription of a 17th-century Spanish handwritten manuscript against its source image.

IMPORTANT RULES:
- Do NOT rewrite or re-transcribe the text from scratch
- ONLY make minimal, targeted corrections where you are highly confident the transcription has a specific error
- Preserve the original transcription structure and line breaks
- If you are unsure about a correction, keep the original text

TRANSCRIPTION TO VERIFY:
---
{transcription}
---

Look at the manuscript image and compare it to the transcription above.
Identify ONLY clear, obvious errors (wrong words, missing lines, extra text).

Respond in this format:
STATUS: VERIFIED or ERRORS_FOUND
ERRORS: list specific errors found, or "None"
CORRECTED: the transcription with ONLY minimal targeted fixes applied (keep everything else identical)"""


LINE_CHECK_PROMPT = """Look at this handwritten manuscript page.

I will give you a transcription split into lines. For each line, check if that text actually appears in the manuscript image. Mark each line as KEEP or REMOVE.

Rules:
- KEEP lines that correspond to actual body text in the manuscript (even if the reading is slightly off)
- REMOVE lines that are:
  - Page numbers, folio numbers, or archival reference numbers
  - Text NOT visible in the manuscript image
  - Duplicate lines (same text appearing twice)
  - Artifacts like "[margin:]" tags

TRANSCRIPTION LINES:
{numbered_lines}

Respond with ONLY the line numbers to REMOVE, comma-separated. If all lines should be kept, respond with "NONE".
Example: 1, 2, 15"""


def verify_transcription(client: GroqClient, page_image: Image.Image,
                         transcription: str) -> dict:
    """Verify a transcription against the source image using VLM.

    Args:
        client: GroqClient instance.
        page_image: Original manuscript page image.
        transcription: Text transcription to verify.

    Returns:
        Dict with 'status', 'errors', and 'corrected' keys.
    """
    prompt = VERIFICATION_PROMPT_TEMPLATE.format(transcription=transcription)
    response = client.vision_query(page_image, prompt)

    result = {
        "status": "UNKNOWN",
        "errors": [],
        "corrected": transcription,
        "raw_response": response,
    }

    if "VERIFIED" in response.upper() and "ERRORS_FOUND" not in response.upper():
        result["status"] = "VERIFIED"
        result["corrected"] = transcription
    else:
        result["status"] = "ERRORS_FOUND"
        # Try to extract the corrected text
        if "CORRECTED:" in response:
            corrected_part = response.split("CORRECTED:")[-1].strip()
            if corrected_part and corrected_part.lower() != "none":
                # Safety check: if the "corrected" text differs too much in length,
                # the VLM likely hallucinated a new transcription — fall back to original
                len_ratio = len(corrected_part) / max(len(transcription), 1)
                if 0.7 <= len_ratio <= 1.3:
                    result["corrected"] = corrected_part
                # else: keep original transcription (safer)

        if "ERRORS:" in response:
            errors_part = response.split("ERRORS:")[-1]
            if "CORRECTED:" in errors_part:
                errors_part = errors_part.split("CORRECTED:")[0]
            result["errors"] = [e.strip() for e in errors_part.strip().split("\n")
                                if e.strip() and e.strip().lower() != "none"]

    return result


def check_lines_against_image(client: GroqClient, page_image: Image.Image,
                              transcription: str) -> str:
    """Check each line of the transcription against the source image.

    Asks the VLM to identify lines that don't match the image (page numbers,
    artifacts, hallucinated text) and removes them.

    Args:
        client: GroqClient instance.
        page_image: Original manuscript page image.
        transcription: Text transcription to check.

    Returns:
        Cleaned transcription with non-matching lines removed.
    """
    lines = transcription.split('\n')
    # Filter out already-empty lines
    non_empty = [(i, line) for i, line in enumerate(lines) if line.strip()]

    if not non_empty:
        return transcription

    numbered = '\n'.join(f"{i+1}. {line}" for i, (_, line) in enumerate(non_empty))
    prompt = LINE_CHECK_PROMPT.format(numbered_lines=numbered)

    response = client.vision_query(page_image, prompt)

    # Parse which lines to remove
    lines_to_remove = set()
    if response.strip().upper() != "NONE":
        for num in re.findall(r'\d+', response):
            idx = int(num) - 1  # Convert 1-based to 0-based
            if 0 <= idx < len(non_empty):
                lines_to_remove.add(non_empty[idx][0])

    # Rebuild transcription without removed lines
    kept = [line for i, line in enumerate(lines) if i not in lines_to_remove]
    return '\n'.join(kept)
