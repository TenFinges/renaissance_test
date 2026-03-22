"""End-to-end OCR pipeline — orchestrates all stages."""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from src.vlm.groq_client import GroqClient
from src.vlm.layout_analyzer import analyze_layout
from src.vlm.ocr_engine import ocr_full_page, ocr_region
from src.vlm.verifier import verify_transcription, check_lines_against_image
from src.llm.corrector import correct_transcription, correct_with_context, verify_with_llm
from src.preprocessing.image_processing import (
    preprocess_page, crop_region
)
from src.evaluation.metrics import compute_metrics, ablation_analysis


@dataclass
class PipelineResult:
    """Result from a single page through the pipeline."""
    page_id: str
    stage1_layout: list[dict] = field(default_factory=list)
    stage2_raw_ocr: str = ""
    stage3_corrected: str = ""
    stage3b_llm_verified: str = ""
    stage4_verified: str = ""
    verification_status: str = ""
    verification_errors: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "page_id": self.page_id,
            "stage1_layout": self.stage1_layout,
            "stage2_raw_ocr": self.stage2_raw_ocr,
            "stage3_corrected": self.stage3_corrected,
            "stage3b_llm_verified": self.stage3b_llm_verified,
            "stage4_verified": self.stage4_verified,
            "verification_status": self.verification_status,
            "verification_errors": self.verification_errors,
            "metrics": self.metrics,
            "timings": self.timings,
        }


class OCRPipeline:
    """End-to-end HTR pipeline using VLM/LLM at all stages."""

    def __init__(self, api_key: str | None = None,
                 vlm_model: str = "meta-llama/llama-4-scout-17b-16e-instruct",
                 llm_model: str = "openai/gpt-oss-120b",
                 rate_limit_delay: float = 2.0):
        """Initialize the pipeline.

        Args:
            api_key: Groq API key (or from .env).
            vlm_model: Vision model ID for Stages 1, 2, 4.
            llm_model: Text model ID for Stage 3.
            rate_limit_delay: Seconds to wait between API calls.
        """
        self.client = GroqClient(api_key=api_key)
        self.vlm_model = vlm_model
        self.llm_model = llm_model
        self.rate_limit_delay = rate_limit_delay

    def _delay(self):
        """Rate limit delay between API calls."""
        time.sleep(self.rate_limit_delay)

    def run_stage1(self, page_image: Image.Image) -> list[dict]:
        """Stage 1: VLM Layout Analysis."""
        layout = analyze_layout(self.client, page_image, simple=False)
        return layout

    def run_stage2(self, page_image: Image.Image,
                   layout: list[dict] | None = None,
                   mode: str = "full_page") -> str:
        """Stage 2: VLM OCR.

        Args:
            page_image: Page image.
            layout: Layout regions from Stage 1 (used in 'regions' mode).
            mode: 'full_page' for single-pass or 'regions' for per-region OCR.

        Returns:
            Raw OCR text.
        """
        if mode == "full_page":
            return ocr_full_page(self.client, page_image)

        # Region-by-region OCR
        if not layout:
            return ocr_full_page(self.client, page_image)

        sorted_regions = sorted(layout, key=lambda r: r.get("reading_order", 0))
        transcriptions = []

        for region in sorted_regions:
            bbox = region.get("bbox", [2, 2, 98, 98])
            region_img = crop_region(page_image, bbox)
            self._delay()
            text = ocr_region(self.client, region_img)
            transcriptions.append(text)

        return "\n\n".join(transcriptions)

    def run_stage3(self, raw_text: str, previous_text: str = "") -> str:
        """Stage 3: LLM Contextual Correction."""
        if previous_text:
            return correct_with_context(
                self.client, raw_text, previous_text, model=self.llm_model
            )
        return correct_transcription(self.client, raw_text, model=self.llm_model)

    def run_stage4(self, page_image: Image.Image, corrected_text: str) -> dict:
        """Stage 4: VLM Verification."""
        return verify_transcription(self.client, page_image, corrected_text)

    def process_page(self, page_image: Image.Image, page_id: str = "page",
                     ground_truth: str | None = None,
                     previous_text: str = "",
                     ocr_mode: str = "full_page",
                     skip_stages: list[int] | None = None) -> PipelineResult:
        """Run the full pipeline on a single page.

        Args:
            page_image: Input page image.
            page_id: Identifier for this page.
            ground_truth: Optional ground truth for evaluation.
            previous_text: Text from previous page for context.
            ocr_mode: 'full_page' or 'regions'.
            skip_stages: List of stage numbers to skip (e.g., [4]).

        Returns:
            PipelineResult with all stage outputs.
        """
        skip = set(skip_stages or [])
        result = PipelineResult(page_id=page_id)

        # Preprocess
        processed_image = preprocess_page(
            page_image, do_binarize=False, do_deskew=True, do_enhance=True
        )

        # Stage 1: Layout Analysis
        if 1 not in skip:
            t0 = time.time()
            print(f"  [Stage 1] Layout analysis...")
            result.stage1_layout = self.run_stage1(processed_image)
            result.timings["stage1"] = round(time.time() - t0, 2)
            print(f"    → Found {len(result.stage1_layout)} region(s) [{result.timings['stage1']}s]")
            self._delay()

        # Stage 2: VLM OCR
        if 2 not in skip:
            t0 = time.time()
            print(f"  [Stage 2] VLM OCR ({ocr_mode})...")
            result.stage2_raw_ocr = self.run_stage2(
                processed_image, result.stage1_layout, mode=ocr_mode
            )
            result.timings["stage2"] = round(time.time() - t0, 2)
            print(f"    → {len(result.stage2_raw_ocr)} chars [{result.timings['stage2']}s]")
            self._delay()

            # Line check: verify each line against the image, remove artifacts
            t0 = time.time()
            print(f"  [Stage 2b] Line check against image...")
            result.stage2_raw_ocr = check_lines_against_image(
                self.client, processed_image, result.stage2_raw_ocr
            )
            result.timings["stage2b"] = round(time.time() - t0, 2)
            print(f"    → {len(result.stage2_raw_ocr)} chars after cleanup [{result.timings['stage2b']}s]")
            self._delay()

        # Stage 3: LLM Correction
        if 3 not in skip:
            t0 = time.time()
            print(f"  [Stage 3] LLM correction...")
            result.stage3_corrected = self.run_stage3(
                result.stage2_raw_ocr, previous_text
            )
            result.timings["stage3"] = round(time.time() - t0, 2)
            print(f"    → {len(result.stage3_corrected)} chars [{result.timings['stage3']}s]")
            self._delay()

        # Stage 3b: LLM Verification (second pass)
        if 3 not in skip:
            t0 = time.time()
            print(f"  [Stage 3b] LLM verification (Llama 3.3 70B)...")
            result.stage3b_llm_verified = verify_with_llm(
                self.client, result.stage3_corrected
            )
            result.timings["stage3b"] = round(time.time() - t0, 2)
            print(f"    → {len(result.stage3b_llm_verified)} chars [{result.timings['stage3b']}s]")
            self._delay()

        # Stage 4: VLM Verification
        text_for_verification = result.stage3b_llm_verified or result.stage3_corrected
        if 4 not in skip:
            t0 = time.time()
            print(f"  [Stage 4] VLM verification...")
            verification = self.run_stage4(processed_image, text_for_verification)
            result.stage4_verified = verification["corrected"]
            result.verification_status = verification["status"]
            result.verification_errors = verification["errors"]
            result.timings["stage4"] = round(time.time() - t0, 2)
            print(f"    → Status: {result.verification_status} [{result.timings['stage4']}s]")

        # Evaluation against ground truth
        if ground_truth:
            stage_outputs = {}
            if result.stage2_raw_ocr:
                stage_outputs["stage2_raw_ocr"] = result.stage2_raw_ocr
            if result.stage3_corrected:
                stage_outputs["stage3_corrected"] = result.stage3_corrected
            if result.stage3b_llm_verified:
                stage_outputs["stage3b_llm_verified"] = result.stage3b_llm_verified
            if result.stage4_verified:
                stage_outputs["stage4_verified"] = result.stage4_verified

            result.metrics = ablation_analysis(ground_truth, stage_outputs)

        return result

    def process_document(self, page_images: list[Image.Image],
                         page_ids: list[str] | None = None,
                         ground_truths: list[str] | None = None,
                         ocr_mode: str = "full_page",
                         skip_stages: list[int] | None = None) -> list[PipelineResult]:
        """Run the pipeline on an entire document (multiple pages).

        Args:
            page_images: List of page images.
            page_ids: Optional list of page identifiers.
            ground_truths: Optional list of ground truth texts.
            ocr_mode: 'full_page' or 'regions'.
            skip_stages: Stages to skip.

        Returns:
            List of PipelineResult objects.
        """
        if page_ids is None:
            page_ids = [f"page_{i+1:04d}" for i in range(len(page_images))]
        if ground_truths is None:
            ground_truths = [None] * len(page_images)

        results = []
        previous_text = ""

        for i, (img, pid, gt) in enumerate(zip(page_images, page_ids, ground_truths)):
            print(f"\nProcessing {pid} ({i+1}/{len(page_images)})...")
            result = self.process_page(
                img, pid, gt, previous_text, ocr_mode, skip_stages
            )
            results.append(result)

            # Use this page's output as context for next page
            previous_text = result.stage4_verified or result.stage3_corrected or result.stage2_raw_ocr

        return results

    def save_results(self, results: list[PipelineResult], output_dir: str):
        """Save pipeline results to disk.

        Args:
            results: List of PipelineResult objects.
            output_dir: Directory to save outputs.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save individual page results
        for r in results:
            page_dir = output_dir / r.page_id
            page_dir.mkdir(exist_ok=True)

            (page_dir / "raw_ocr.txt").write_text(r.stage2_raw_ocr, encoding="utf-8")
            (page_dir / "corrected.txt").write_text(r.stage3_corrected, encoding="utf-8")
            (page_dir / "llm_verified.txt").write_text(r.stage3b_llm_verified, encoding="utf-8")
            (page_dir / "verified.txt").write_text(r.stage4_verified, encoding="utf-8")
            (page_dir / "result.json").write_text(
                json.dumps(r.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
            )

        # Save combined transcription
        combined = "\n\n---\n\n".join(
            r.stage4_verified or r.stage3_corrected or r.stage2_raw_ocr
            for r in results
        )
        (output_dir / "full_transcription.txt").write_text(combined, encoding="utf-8")

        # Save summary metrics
        summary = {
            "total_pages": len(results),
            "pages": [r.to_dict() for r in results],
        }
        (output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"\nResults saved to {output_dir}")
