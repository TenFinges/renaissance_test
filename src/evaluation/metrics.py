"""Evaluation metrics — CER, WER, and ablation analysis."""

import re
import unicodedata

import editdistance


def normalize_text(text: str) -> str:
    """Normalize text for fair metric comparison.

    Strips artifacts that inflate error rates without reflecting real OCR quality:
    - [margin:] sections and bracket annotations
    - LaTeX math notation ($...$ and ^{...})
    - Case normalization (lowercase)
    - Multiple whitespace/blank lines collapsed
    - Leading/trailing whitespace stripped
    """
    # Remove [margin:] sections and everything after them
    text = re.sub(r'\[margin:\].*', '', text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r'\[margin:\s*\].*', '', text, flags=re.DOTALL | re.IGNORECASE)

    # Remove bracket annotations like [an], [ro], [?], etc.
    text = re.sub(r'\[.*?\]', '', text)

    # Remove LaTeX math notation: $...$, ^{...}, _{...}
    text = re.sub(r'\$[^$]*\$', '', text)
    text = re.sub(r'[\^_]\{[^}]*\}', '', text)

    # Normalize unicode (NFC form)
    text = unicodedata.normalize('NFC', text)

    # Lowercase — case differences are not real OCR errors
    text = text.lower()

    # Collapse multiple whitespace/newlines into single space
    text = re.sub(r'\s+', ' ', text)

    return text.strip()


def character_error_rate(prediction: str, ground_truth: str) -> float:
    """Compute Character Error Rate (CER).

    CER = edit_distance(pred, gt) / len(gt)

    Args:
        prediction: Predicted text.
        ground_truth: Reference text.

    Returns:
        CER as a float (0.0 = perfect, >1.0 = very bad).
    """
    if not ground_truth:
        return 0.0 if not prediction else 1.0
    distance = editdistance.eval(prediction, ground_truth)
    return distance / len(ground_truth)


def word_error_rate(prediction: str, ground_truth: str) -> float:
    """Compute Word Error Rate (WER).

    WER = edit_distance(pred_words, gt_words) / len(gt_words)

    Args:
        prediction: Predicted text.
        ground_truth: Reference text.

    Returns:
        WER as a float.
    """
    pred_words = prediction.split()
    gt_words = ground_truth.split()
    if not gt_words:
        return 0.0 if not pred_words else 1.0
    distance = editdistance.eval(pred_words, gt_words)
    return distance / len(gt_words)


def compute_metrics(prediction: str, ground_truth: str) -> dict:
    """Compute all OCR evaluation metrics.

    Args:
        prediction: Predicted text.
        ground_truth: Reference text.

    Returns:
        Dict with 'cer', 'wer', 'char_distance', 'word_distance',
        'pred_chars', 'gt_chars', 'pred_words', 'gt_words'.
    """
    pred_clean = normalize_text(prediction)
    gt_clean = normalize_text(ground_truth)

    cer = character_error_rate(pred_clean, gt_clean)
    wer = word_error_rate(pred_clean, gt_clean)

    return {
        "cer": round(cer, 4),
        "wer": round(wer, 4),
        "char_distance": editdistance.eval(pred_clean, gt_clean),
        "word_distance": editdistance.eval(pred_clean.split(), gt_clean.split()),
        "pred_chars": len(pred_clean),
        "gt_chars": len(gt_clean),
        "pred_words": len(pred_clean.split()),
        "gt_words": len(gt_clean.split()),
    }


def ablation_analysis(ground_truth: str, stage_outputs: dict[str, str]) -> dict:
    """Run ablation analysis across pipeline stages.

    Args:
        ground_truth: Reference text.
        stage_outputs: Dict mapping stage name to its output text.
            e.g., {"raw_ocr": "...", "llm_corrected": "...", "vlm_verified": "..."}

    Returns:
        Dict mapping stage name to its metrics.
    """
    results = {}
    for stage_name, output_text in stage_outputs.items():
        results[stage_name] = compute_metrics(output_text, ground_truth)
    return results


def format_ablation_table(ablation_results: dict) -> str:
    """Format ablation results as a readable table.

    Args:
        ablation_results: Output from ablation_analysis().

    Returns:
        Formatted string table.
    """
    header = f"{'Stage':<25} {'CER':>8} {'WER':>8} {'Chars':>8} {'Words':>8}"
    separator = "-" * len(header)
    rows = [header, separator]

    for stage, metrics in ablation_results.items():
        row = (f"{stage:<25} {metrics['cer']:>8.4f} {metrics['wer']:>8.4f} "
               f"{metrics['pred_chars']:>8} {metrics['pred_words']:>8}")
        rows.append(row)

    return "\n".join(rows)
