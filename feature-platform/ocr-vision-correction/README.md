# Vision OCR Correction (feature: `ocr-vision-correction`)

Vision-LLM correction of OCR output, as an installable IDP Accelerator feature.
Part of the IDP-v2 → Accelerator integration (workstream **P2 — Vision OCR
correction**). See `aidlc-docs/idp-v2-integration/PLAN.md`.

## What it does
For each page of a processed document, immediately after the host **OCRStep**:
- Reads the page image (`pages/<n>/image.jpg`) and the current OCR text
  (`pages/<n>/result.json`, format `{"text": ...}`).
- Sends image + text to a vision-capable Claude model (Bedrock **Converse**)
  with a correction prompt: fix OCR misreads, reconstruct tables as Markdown,
  preserve numbers/units/IDs **verbatim**.
- Rewrites `result.json` in place with the corrected Markdown
  (`{"text": <corrected>}`).

Because downstream **Classification/Extraction re-read page text from
`parsed_text_uri` (`result.json`)**, overwriting that object is what makes the
correction flow downstream. The OCR engine and the Document state are left
untouched — so this feature is **engine-agnostic** (works over Textract today,
or PaddleOCR after the P1 engine swap) and independent of both.

## How it integrates (additive, no core fork)
- Registered as a **pipeline hook** at `postOcr` (see `feature.yaml`).
- The host pipeline-hooks dispatcher invokes `VisionCorrectionHookFunction` with:
  ```json
  { "hookPoint": "postOcr", "featureId": "ocr-vision-correction",
    "document": { ... } | {"compressed": true, "s3_uri": "s3://.../ocr/..."},
    "executionArn": "arn:...:execution:..." }
  ```
  The hook resolves the (possibly compressed) Document, corrects each page, and
  writes back to the Output bucket. It is registered `onError=continue` and
  **never raises** into the host pipeline (missing data ⇒ `{"skipped": true}`;
  a per-page Bedrock failure leaves that page's original OCR text intact).

## Parameters (`defaultParameters` / template)
| Parameter | Default | Meaning |
|---|---|---|
| `VisionModelId` | `global.anthropic.claude-sonnet-4-6` | Vision-capable correction model. |
| `MaxPages` | `0` | Cap pages corrected per document (cost guard; `0` = all). |
| `OverwriteOcr` | `true` | `true`: overwrite `result.json` (downstream consumes corrected text). `false`: **shadow mode** — write sibling `result.vision.json` audit copy only, never mutate OCR output (safe A/B). |

## Models (Seoul / ap-northeast-2)
- `global.anthropic.claude-sonnet-4-6` — vision-capable cross-region inference
  profile, confirmed available in ap-northeast-2.

## Layering with other workstreams
- **P1 (PaddleOCR engine)**: independent — correction runs over whichever
  engine produced `result.json`.
- **P3 (Document Narrative)**: narratives built after summarization
  automatically benefit from the corrected OCR text (same input path).
- **P5 (OpenSearch)**: corrected page text is a cleaner indexing source.

## Tests
`hook/tests/test_handler.py` — all AWS calls faked (no network/credentials):
overwrite vs shadow mode, image+text Converse payload, `MaxPages` cap,
compressed-document resolution, and non-destructive skip on missing image /
Bedrock failure. Run: `cd hook && pytest -q`.

## License
New code is authored for this MIT-0 repository (`SPDX-License-Identifier:
MIT-0`). Logic is **reimplemented** from IDP-v2 concepts (segment-analyzer /
`image_analyzer` Vision-correction); no Amazon Software License (ASL) source is
copied. Prompts are original wording. See `LICENSE-REVIEW-DETAIL.md`.
