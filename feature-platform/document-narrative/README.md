# Document Narrative Analysis (feature: `document-narrative`)

Rich Markdown narratives for processed documents, as an installable IDP
Accelerator feature. Part of the IDP-v2 → Accelerator integration (workstream
**P3 — markdown narrative**). See `aidlc-docs/idp-v2-integration/PLAN.md`.

## What it produces
For each processed document, after the host **SummarizationStep**:
- **Per-page narrative** (`narrative/page-XXXX.md`): faithful Markdown
  reconstruction of each page (tables preserved, values verbatim) + Key
  Information + reviewer Notes.
- **Document narrative** (`narrative/document.md`): a consolidated prose
  summary for review and search/RAG.
- A small index JSON (`narrative/narrative.json`) with URIs + metadata.

## How it integrates (additive, no core fork)
- Registered as a **pipeline hook** at `postSummarization` (see `feature.yaml`).
- The host pipeline-hooks dispatcher invokes `NarrativeHookFunction` with:
  ```json
  { "hookPoint": "postSummarization", "featureId": "document-narrative",
    "document": { ... } | {"compressed": true, "s3_uri": "s3://.../compressed_documents/..."},
    "executionArn": "arn:...:execution:..." }
  ```
  The hook resolves the (possibly compressed) Document, reads per-page OCR /
  extracted text, generates narratives via Amazon Bedrock, and writes artifacts
  to the document's output location. It is registered `onError=continue` and
  never raises into the host pipeline (missing data ⇒ `{"skipped": true}`).

## Models (Seoul / ap-northeast-2)
- Document narrative: `global.anthropic.claude-sonnet-4-6`
- Page narrative: `global.anthropic.claude-haiku-4-5-20251001-v1:0`
(cross-region inference profiles — confirmed available in ap-northeast-2.)

## Layering with other workstreams
- **P2 (Vision OCR correction)**: once OCR text is Vision-corrected, these
  narratives improve automatically (same input path). No change needed here.
- **P5 (OpenSearch)**: `narrative/*.md` are high-quality chunks to index.

## Status
Scaffold in progress — `feature.yaml` + prompts done; `hook/handler.py`,
`hook/tests/`, `template.yaml`, optional `feature-ui/` to follow. See
`aidlc-docs/idp-v2-integration/PROGRESS.md`.

## License
New code is authored for this MIT-0 repository (`SPDX-License-Identifier:
MIT-0`). Logic is **reimplemented** from IDP-v2 concepts; no Amazon Software
License (ASL) source is copied. Prompts are original wording. See
`LICENSE-REVIEW-DETAIL.md` (item C1).
