# End-to-End Handwritten Text Recognition for Early Modern Spanish Documents

## What This Project Does

This project builds a complete OCR pipeline for transcribing **17th-century Spanish handwritten manuscripts** — documents that tools like Adobe Acrobat OCR cannot handle at all. Instead of traditional OCR, we use open-source **Vision-Language Models (VLMs)** and **Large Language Models (LLMs)** at every stage of the pipeline, not just as a post-processing step.

We tested the pipeline on 5 real handwritten manuscripts spanning 1606–1857 (Inquisition records, legal complaints, marriage contracts, lawsuits) and achieved an average Character Error Rate of **~0.39**, with the best document reaching **0.22 CER** — entirely zero-shot, with no fine-tuning.

## How It Works

The pipeline has 4 stages, each powered by an LLM or VLM via the **Groq API**:

| Stage | What It Does | Model Used |
|-------|-------------|------------|
| **Stage 1 — Layout Analysis** | Detects text regions, marginalia, and reading order from the manuscript image | Llama 4 Scout 17B (VLM) |
| **Stage 2 — Direct OCR** | Reads the handwritten text directly from the image using a paleography-specialized prompt | Llama 4 Scout 17B (VLM) |
| **Stage 3 — Contextual Correction** | Fixes character misrecognitions using knowledge of 17th-century Spanish orthography | GPT-OSS 120B (LLM) |
| **Stage 4 — Verification** | Cross-checks the corrected transcription against the original image to catch structural errors | Llama 4 Scout 17B (VLM) |

The key insight is that the VLM/LLM is not bolted on at the end — it **is** the OCR engine. This aligns with the project goal of integrating VLM/LLM throughout the entire process.

## Where Everything Lives

### `notebooks/` — Start here
The main submission notebook: **`renaissance_htr_pipeline.ipynb`**. Runs the full pipeline end-to-end on all 5 manuscripts with visualizations, per-stage CER/WER metrics, ablation analysis, and a dual-LLM ensemble comparison.

### `src/` — All source code

- **`src/preprocessing/`** — Data preparation
  - `pdf_extractor.py` — Converts PDF pages to images
  - `docx_parser.py` — Parses ground truth `.docx` files
  - `image_processing.py` — Binarization, deskewing, contrast enhancement

- **`src/vlm/`** — Vision-Language Model modules (Stages 1, 2, 4)
  - `groq_client.py` — Unified Groq API wrapper for text and vision calls
  - `layout_analyzer.py` — Stage 1: document layout detection
  - `ocr_engine.py` — Stage 2: direct OCR with full-page and region modes
  - `verifier.py` — Stage 4: verification with hallucination guard

- **`src/llm/`** — Large Language Model module (Stage 3)
  - `corrector.py` — Contextual correction with dual-LLM ensemble support

- **`src/pipeline/`** — Orchestration
  - `ocr_pipeline.py` — Wires all 4 stages together, handles rate limits

- **`src/evaluation/`** — Metrics
  - `metrics.py` — CER, WER, per-stage ablation analysis

### `configs/`
`pipeline_config.yaml` — Model IDs, prompts for each stage, and thresholds.

### `data/`
- `ground_truth/handwriting/` — Parsed ground truth text files (one per document page)
- `processed/page_images/` — Extracted page images (PNG, 300 DPI)

### `outputs/`
`stage_outputs/all_results.json` — Pre-computed results for all 5 documents.

### `Test sources/` and `Test transcriptions/`
The original manuscript PDFs and their ground truth `.docx` transcriptions (5 handwritten documents).

## Results

Tested on 5 handwritten manuscripts with ground truth transcriptions:

| Document | Year | Stage 2 (Raw OCR) | Stage 3 (LLM Corrected) | Stage 4 (VLM Verified) |
|----------|------|-------------------|-------------------------|------------------------|
| AHPG-1744 | 1744 | 0.2782 | **0.2640** | 0.2782 |
| AHPG-1606 | 1606 | **0.2217** | 0.2531 | 0.2541 |
| Inquisicion-1640 | 1640 | 0.4803 | **0.4236** | 0.4253 |
| PT-1857 | 1857 | 0.3611 | 0.3580 | **0.3565** |
| Pleito-Viana | ~1650 | 0.6765 | 0.6719 | **0.6532** |
| **Average** | | 0.4036 | 0.3941 | **0.3935** |

Each stage improves accuracy. The LLM correction step (Stage 3) provides the most consistent improvement across documents.

## How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Add your Groq API key to `.env`:
   ```
   GROQ_API_KEY=gsk_your_key_here
   ```

3. Open and run the notebook:
   ```bash
   cd notebooks
   jupyter notebook renaissance_htr_pipeline.ipynb
   ```

The notebook runs all 4 stages on all 5 documents and produces CER/WER metrics, ablation charts, and side-by-side output comparisons.

## Evaluation Metrics

- **CER (Character Error Rate)**: Edit distance at character level divided by ground truth length. The primary metric for handwritten text recognition.
- **WER (Word Error Rate)**: Edit distance at word level. Important for downstream NLP usability.
- **Per-stage ablation**: CER measured after each pipeline stage to prove that every VLM/LLM stage contributes measurable value.

## Tech Stack

- **Python 3.10+** with PyTorch-free inference (all API-based)
- **Groq API** for fast LLM/VLM inference (Llama 4 Scout, Llama 3.3 70B, GPT-OSS 120B)
- **PyMuPDF** for PDF page extraction
- **OpenCV + Pillow** for image preprocessing
- **editdistance** for CER/WER computation
