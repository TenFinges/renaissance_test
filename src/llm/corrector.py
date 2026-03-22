"""Stage 3 — LLM contextual correction for OCR output."""

from src.vlm.groq_client import GroqClient


# Default correction model — GPT OSS 120B is the most capable on Groq
DEFAULT_CORRECTION_MODEL = "openai/gpt-oss-120b"

CORRECTION_SYSTEM_PROMPT = """You are correcting OCR output from a handwritten Spanish manuscript (16th-19th century).

CRITICAL: Be extremely conservative. Only fix errors you are 100% certain about.

Rules:
- Fix ONLY clear character-level misrecognitions where the correct letter is obvious from context
- Fix words that are clearly split wrongly (e.g., 'pa resco' → 'paresco')
- Do NOT change proper names — even if they look unusual, they may be correct historical spellings
- Do NOT change words you're unsure about — leave them as-is
- Do NOT expand abbreviations — keep them exactly as they appear
- Do NOT modernize spelling, grammar, or vocabulary
- Do NOT add, remove, or reorder any words or lines
- Do NOT change punctuation
- When in doubt, keep the original text unchanged

Return ONLY the corrected text. No explanations."""


VERIFICATION_SYSTEM_PROMPT = """You are reviewing an OCR transcription of a handwritten Spanish manuscript.
Only fix parts that are clearly garbled nonsense — sequences of characters that cannot possibly be real words.
If a word looks unusual but could be a historical spelling or proper name, KEEP IT.
Do NOT change anything you are not 100% certain about.

Return ONLY the full text with minimal fixes. No explanations."""


def correct_transcription(client: GroqClient, raw_text: str,
                          model: str = DEFAULT_CORRECTION_MODEL) -> str:
    """Apply LLM-based correction to raw OCR output. Only fixes misread characters.

    Args:
        client: GroqClient instance.
        raw_text: Raw OCR transcription to correct.
        model: LLM model ID for correction.

    Returns:
        Corrected transcription.
    """
    user_prompt = f"This is an OCR transcription from a Spanish handwritten manuscript. Fix ONLY obvious character misrecognitions where you are 100% certain of the correction. Leave everything else unchanged:\n\n{raw_text}"

    return client.text_query(
        prompt=user_prompt,
        system_prompt=CORRECTION_SYSTEM_PROMPT,
        model=model,
    )


def verify_with_llm(client: GroqClient, text: str,
                    model: str = "llama-3.3-70b-versatile") -> str:
    """Second-pass LLM verification — catches remaining garbled or nonsensical parts.

    Args:
        client: GroqClient instance.
        text: Transcription text to verify.
        model: LLM model ID.

    Returns:
        Verified/cleaned transcription.
    """
    user_prompt = f"Review this transcription of a historical Spanish manuscript. Fix any parts that are clearly garbled or nonsensical. Keep everything else exactly as-is:\n\n{text}"

    return client.text_query(
        prompt=user_prompt,
        system_prompt=VERIFICATION_SYSTEM_PROMPT,
        model=model,
    )


def correct_with_context(client: GroqClient, raw_text: str,
                         previous_text: str = "",
                         model: str = DEFAULT_CORRECTION_MODEL) -> str:
    """Apply context-aware correction using surrounding text for better accuracy.

    Args:
        client: GroqClient instance.
        raw_text: Current page/region OCR text.
        previous_text: Text from the preceding page/region for context.
        model: LLM model ID.

    Returns:
        Corrected transcription.
    """
    context_section = ""
    if previous_text:
        context_snippet = previous_text[-200:]
        context_section = f"\nPreceding text for context:\n...{context_snippet}\n"

    user_prompt = f"""Fix OCR errors in this transcription from a Spanish handwritten manuscript. Only fix misread characters and broken words, do not change anything else.
{context_section}
Text to correct:
{raw_text}"""

    return client.text_query(
        prompt=user_prompt,
        system_prompt=CORRECTION_SYSTEM_PROMPT,
        model=model,
    )


def correct_with_dual_llm(client: GroqClient, raw_text: str) -> dict:
    """Run correction with two models and return both for comparison.

    Args:
        client: GroqClient instance.
        raw_text: Raw OCR transcription.

    Returns:
        Dict with 'primary' (gpt-oss-120b) and 'secondary' (llama-3.3-70b) corrections.
    """
    primary = correct_transcription(client, raw_text, model="openai/gpt-oss-120b")
    secondary = correct_transcription(client, raw_text, model="llama-3.3-70b-versatile")

    return {
        "primary": primary,
        "secondary": secondary,
    }
