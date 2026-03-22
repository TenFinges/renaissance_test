"""Stage 1 — VLM-based document layout analysis."""

import json
import re

from PIL import Image

from src.vlm.groq_client import GroqClient


LAYOUT_PROMPT = """You are analyzing a page from a historical Spanish handwritten manuscript.
Identify the MAIN BODY TEXT region — the primary block of continuous handwritten text.

Do NOT include:
- Page numbers or folio numbers
- Headers or titles above the main text
- Marginalia or side annotations
- Stamps, signatures, or decorative elements

For each text region, provide:
1. "type": one of "body_text", "marginalia", "header", "footer", "annotation"
2. "bbox": bounding box as [top, left, bottom, right] in percentage of page dimensions (0-100)
3. "reading_order": integer indicating the order this region should be read

Return ONLY a JSON array. Example:
[
  {"type": "body_text", "bbox": [10, 8, 90, 92], "reading_order": 1}
]"""


SIMPLE_LAYOUT_PROMPT = """Look at this handwritten manuscript page.
Identify the main body text area only — exclude page numbers, headers, and margin notes.
Return the bounding box as [top, left, bottom, right] in percentage of page dimensions (0-100).
Return ONLY a JSON object like: {"type": "body_text", "bbox": [10, 8, 90, 92], "reading_order": 1}"""


def analyze_layout(client: GroqClient, page_image: Image.Image,
                   simple: bool = False) -> list[dict]:
    """Detect text regions and reading order using VLM.

    Args:
        client: GroqClient instance.
        page_image: Full page image.
        simple: If True, use simplified single-region detection.

    Returns:
        List of region dicts with type, bbox, and reading_order.
    """
    prompt = SIMPLE_LAYOUT_PROMPT if simple else LAYOUT_PROMPT
    response = client.vision_query(page_image, prompt)

    try:
        # Extract JSON from response (handle markdown code blocks)
        json_match = re.search(r'[\[\{].*[\]\}]', response, re.DOTALL)
        if json_match:
            parsed = json.loads(json_match.group())
            if isinstance(parsed, dict):
                parsed = [parsed]
            return parsed
    except json.JSONDecodeError:
        pass

    # Fallback: return full page as single region
    return [{"type": "body_text", "bbox": [2, 2, 98, 98], "reading_order": 1}]

