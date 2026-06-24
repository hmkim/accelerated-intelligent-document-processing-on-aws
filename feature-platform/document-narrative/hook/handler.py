# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""postSummarization pipeline hook — Document Narrative Analysis.

The host pipeline-hooks dispatcher invokes this Lambda after the
SummarizationStep completes for each document, with the payload:

    {
      "hookPoint": "postSummarization",
      "featureId": "document-narrative",
      "document": { ... } | {"compressed": true, "s3_uri": "s3://<working>/compressed_documents/..."},
      "executionArn": "arn:...:execution:..."
    }

It produces, per document:
  - per-page narrative   -> s3://<output>/<input_key>/narrative/page-XXXX.md
  - document narrative   -> s3://<output>/<input_key>/narrative/document.md
  - index                -> s3://<output>/<input_key>/narrative/narrative.json

Design notes
------------
* The `document` payload is usually a *compressed reference* — the host
  serialises Document state to its Working bucket. We resolve it with a small
  inline helper (mirroring idp_common.models.Document.load_document) so this
  feature's Lambda needs no repo-relative package layer.
* Narratives are generated with the Bedrock **Converse** API directly (no
  Strands/agent dependency) to keep the feature Lambda light.
* The hook is registered onError=continue and NEVER raises into the host
  pipeline: any missing/partial data yields {"skipped": true, ...}.
* Logic is reimplemented (MIT-0) from IDP-v2 page-description / document-
  summarizer concepts; no Amazon Software License source is copied.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import boto3
import yaml

logger = logging.getLogger()
logger.setLevel(os.environ.get("LOG_LEVEL", "INFO"))

_DOC_MODEL_ID = os.environ.get("DOCUMENT_NARRATIVE_MODEL_ID", "global.anthropic.claude-sonnet-4-6")
_PAGE_MODEL_ID = os.environ.get("PAGE_NARRATIVE_MODEL_ID", "global.anthropic.claude-haiku-4-5-20251001-v1:0")
_MAX_PAGE_NARRATIVES = int(os.environ.get("MAX_PAGE_NARRATIVES", "0") or "0")  # 0 = all
_OUTPUT_BUCKET = os.environ.get("OUTPUT_BUCKET", "")

_PROMPT_DIR = os.path.join(os.path.dirname(__file__), "prompts")

_REGION = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "ap-northeast-2"
_s3 = boto3.client("s3", region_name=_REGION)
_bedrock = boto3.client("bedrock-runtime", region_name=_REGION)

_PROMPTS: Dict[str, Dict[str, str]] = {}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _load_prompts(name: str) -> Dict[str, str]:
    if name not in _PROMPTS:
        with open(os.path.join(_PROMPT_DIR, f"{name}.yaml"), "r") as fh:
            _PROMPTS[name] = yaml.safe_load(fh)
    return _PROMPTS[name]


# --------------------------------------------------------------------------- #
# S3 helpers
# --------------------------------------------------------------------------- #
def _read_s3(uri: str) -> Optional[bytes]:
    parsed = urlparse(uri)
    try:
        resp = _s3.get_object(Bucket=parsed.netloc, Key=parsed.path.lstrip("/"))
        return resp["Body"].read()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read %s: %s", uri, exc)
        return None


def _read_s3_json(uri: str) -> Optional[Any]:
    raw = _read_s3(uri)
    if raw is None:
        return None
    try:
        return json.loads(raw.decode("utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _write_s3(bucket: str, key: str, body: str, content_type: str) -> str:
    _s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=body.encode("utf-8"),
        ContentType=content_type,
    )
    return f"s3://{bucket}/{key}"


# --------------------------------------------------------------------------- #
# Document resolution
# --------------------------------------------------------------------------- #
def _load_document(raw: Any) -> Optional[Dict[str, Any]]:
    """Resolve the hook payload's document to a plain dict (handles compression)."""
    if not isinstance(raw, dict):
        return None
    if raw.get("compressed") is True:
        uri = raw.get("s3_uri")
        if not uri:
            logger.warning("Compressed document reference without s3_uri")
            return None
        doc = _read_s3_json(uri)
        return doc if isinstance(doc, dict) else None
    return raw


def _page_sort_key(page_id: str) -> Tuple[int, str]:
    try:
        return (int(page_id), "")
    except (TypeError, ValueError):
        return (10**9, str(page_id))


# --------------------------------------------------------------------------- #
# Text extraction from OCR/parsed artifacts
# --------------------------------------------------------------------------- #
def _coerce_text(value: Any) -> str:
    """Best-effort extraction of human text from a parsed/OCR artifact payload."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("markdown", "text", "content", "parsed_text", "rawText"):
            if isinstance(value.get(key), str) and value[key].strip():
                return value[key]
        # Textract-style: {"Blocks": [{"BlockType": "LINE", "Text": "..."}]}
        blocks = value.get("Blocks")
        if isinstance(blocks, list):
            lines = [
                b.get("Text", "")
                for b in blocks
                if isinstance(b, dict) and b.get("BlockType") == "LINE"
            ]
            if lines:
                return "\n".join(lines)
        return ""
    if isinstance(value, list):
        return "\n".join(_coerce_text(v) for v in value)
    return ""


def _page_text(page: Dict[str, Any]) -> str:
    """Read page text, preferring parsed_text_uri (markdown) over raw_text_uri (OCR JSON)."""
    for uri_key in ("parsed_text_uri", "raw_text_uri"):
        uri = page.get(uri_key)
        if not uri:
            continue
        raw = _read_s3(uri)
        if raw is None:
            continue
        text = raw.decode("utf-8", "replace")
        try:
            text = _coerce_text(json.loads(text))
        except Exception:  # noqa: BLE001
            pass  # not JSON -> treat as plain text
        if text and text.strip():
            return text.strip()
    return ""


def _sections_by_page(document: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    """Map page_id -> list of section dicts that include that page."""
    mapping: Dict[str, List[Dict[str, Any]]] = {}
    for section in document.get("sections", []) or []:
        for pid in section.get("page_ids", []) or []:
            mapping.setdefault(str(pid), []).append(section)
    return mapping


def _build_page_content(page_id: str, page: Dict[str, Any], sections: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    text = _page_text(page)
    if text:
        parts.append(f"[OCR / Parsed Text]\n{text}")
    for section in sections:
        attrs = section.get("attributes")
        if attrs:
            parts.append(
                f"[Extracted Fields — {section.get('classification', 'section')}]\n"
                + json.dumps(attrs, ensure_ascii=False, indent=2)
            )
    return "\n\n".join(parts).strip()


# --------------------------------------------------------------------------- #
# Bedrock Converse
# --------------------------------------------------------------------------- #
def _converse(model_id: str, system_text: str, user_text: str, max_tokens: int) -> str:
    resp = _bedrock.converse(
        modelId=model_id,
        system=[{"text": system_text}],
        messages=[{"role": "user", "content": [{"text": user_text}]}],
        inferenceConfig={"maxTokens": max_tokens, "temperature": 0.0},
    )
    return resp["output"]["message"]["content"][0]["text"].strip()


def _page_narrative(page_number: int, content: str, language: str) -> str:
    if not content.strip():
        return f"## Page {page_number}\n\n(no substantive content on this page)"
    prompts = _load_prompts("page_narrative")
    system_text = prompts["page_narrative_system"].format(language=language, page_number=page_number)
    user_text = prompts["page_narrative_user"].format(page_number=page_number, page_content=content)
    try:
        return _converse(_PAGE_MODEL_ID, system_text, user_text, max_tokens=4000)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Page %s narrative failed: %s", page_number, exc)
        return f"## Page {page_number}\n\n_(narrative generation failed)_"


def _document_narrative(page_narratives: List[str], total_pages: int, language: str) -> str:
    if not page_narratives:
        return ""
    prompts = _load_prompts("document_narrative")
    system_text = prompts["document_narrative_system"].format(language=language)
    joined = "\n\n---\n\n".join(page_narratives)
    user_text = prompts["document_narrative_user"].format(
        total_pages=total_pages, page_narratives=joined
    )
    try:
        return _converse(_DOC_MODEL_ID, system_text, user_text, max_tokens=4000)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Document narrative failed: %s", exc)
        return ""


# --------------------------------------------------------------------------- #
# Handler
# --------------------------------------------------------------------------- #
def _skip(document_id: Optional[str], reason: str) -> Dict[str, Any]:
    logger.info("Skipping narrative for %s: %s", document_id, reason)
    return {"skipped": True, "documentId": document_id, "reason": reason}


def lambda_handler(event: Dict[str, Any], _context: Any) -> Dict[str, Any]:
    logger.info(
        "document-narrative hook invoked: hookPoint=%s executionArn=%s",
        event.get("hookPoint"),
        event.get("executionArn"),
    )
    try:
        document = _load_document(event.get("document"))
        if not document:
            return _skip(None, "document payload missing or unresolvable")

        document_id = document.get("id") or document.get("input_key")
        input_key = document.get("input_key") or document_id
        output_bucket = document.get("output_bucket") or _OUTPUT_BUCKET
        if not document_id or not input_key or not output_bucket:
            return _skip(document_id, "missing id/input_key/output_bucket")

        language = (document.get("metadata") or {}).get("language") or os.environ.get(
            "DEFAULT_LANGUAGE", "en"
        )

        pages: Dict[str, Any] = document.get("pages") or {}
        if not pages:
            return _skip(document_id, "document has no pages")

        ordered_ids = sorted(pages.keys(), key=_page_sort_key)
        if _MAX_PAGE_NARRATIVES > 0:
            ordered_ids = ordered_ids[: _MAX_PAGE_NARRATIVES]
        section_map = _sections_by_page(document)
        total_pages = len(ordered_ids)

        prefix = f"{input_key}/narrative"
        page_index: List[Dict[str, Any]] = []
        page_narratives: List[str] = []

        for idx, page_id in enumerate(ordered_ids):
            page_number = idx + 1
            content = _build_page_content(page_id, pages[page_id], section_map.get(str(page_id), []))
            narrative_md = _page_narrative(page_number, content, language)
            page_narratives.append(narrative_md)
            key = f"{prefix}/page-{page_number:04d}.md"
            uri = _write_s3(output_bucket, key, narrative_md, "text/markdown")
            page_index.append({"page": page_number, "page_id": page_id, "narrative_uri": uri})

        document_narrative = _document_narrative(page_narratives, total_pages, language)
        doc_md_uri = _write_s3(
            output_bucket, f"{prefix}/document.md", document_narrative, "text/markdown"
        )

        index = {
            "documentId": document_id,
            "language": language,
            "total_pages": total_pages,
            "document_narrative_uri": doc_md_uri,
            "document_narrative": document_narrative,
            "pages": page_index,
            "generatedAt": _now(),
            "executionArn": event.get("executionArn") or "",
        }
        index_uri = _write_s3(
            output_bucket,
            f"{prefix}/narrative.json",
            json.dumps(index, ensure_ascii=False, indent=2),
            "application/json",
        )

        logger.info(
            "document-narrative complete: %s pages=%s -> %s",
            document_id,
            total_pages,
            index_uri,
        )
        return {
            "documentId": document_id,
            "status": "completed",
            "total_pages": total_pages,
            "narrativeIndexUri": index_uri,
            "documentNarrativeUri": doc_md_uri,
        }
    except Exception as exc:  # noqa: BLE001  — never break the host pipeline
        logger.exception("document-narrative hook error: %s", exc)
        return _skip(None, f"unexpected error: {exc}")
