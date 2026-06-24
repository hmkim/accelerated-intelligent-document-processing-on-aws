# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""postOcr pipeline hook — Vision OCR Correction.

The host pipeline-hooks dispatcher invokes this Lambda after the OCRStep
completes (before ClassificationStep), with the payload:

    {
      "hookPoint": "postOcr",
      "featureId": "ocr-vision-correction",
      "document": { ... } | {"compressed": true, "s3_uri": "s3://<working>/.../ocr/..."},
      "executionArn": "arn:...:execution:..."
    }

For each page it sends the page IMAGE (``image_uri``, JPEG/PNG) plus the
current OCR text (``parsed_text_uri`` → ``result.json`` = ``{"text": ...}``)
to a vision-capable Claude model via the Bedrock **Converse** API, and rewrites
``result.json`` in place with the corrected GitHub-flavored Markdown. Because
downstream Classification/Extraction re-read page text from ``parsed_text_uri``
(``result.json``), overwriting that object is what makes the correction flow
downstream — the engine and the document state are left untouched, so this is
independent of the (later) PaddleOCR engine swap.

Design notes
------------
* Engine-agnostic: works over Textract output today, or PaddleOCR output later.
* ``OverwriteOcr=true`` (default) rewrites ``result.json``; ``false`` is a
  shadow/audit mode that writes a sibling ``result.vision.json`` only and never
  mutates the OCR output (safe A/B without disturbing the pipeline).
* The hook is registered onError=continue and NEVER raises into the host
  pipeline: any missing/partial data yields {"skipped": true, ...} and any
  per-page failure leaves that page's original OCR text intact.
* Logic is reimplemented (MIT-0) from the IDP-v2 segment-analyzer /
  image_analyzer Vision-correction concept; no Amazon Software License source
  is copied.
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

_VISION_MODEL_ID = os.environ.get("VISION_MODEL_ID", "global.anthropic.claude-sonnet-4-6")
# 0 = correct every page; >0 caps pages per document (cost guard).
_MAX_PAGES = int(os.environ.get("MAX_PAGES", "0") or "0")
# "true": overwrite result.json (downstream consumes corrected text).
# "false": shadow mode — write result.vision.json audit copy only.
_OVERWRITE_OCR = os.environ.get("OVERWRITE_OCR", "true").strip().lower() == "true"
_MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "8000") or "8000")

_PROMPT_DIR = os.path.join(os.path.dirname(__file__), "prompts")

_REGION = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "ap-northeast-2"
_s3 = boto3.client("s3", region_name=_REGION)
_bedrock = boto3.client("bedrock-runtime", region_name=_REGION)

_PROMPTS: Dict[str, Dict[str, str]] = {}

# Bedrock Converse image content blocks accept these formats only.
_IMAGE_FORMATS = {
    "jpg": "jpeg",
    "jpeg": "jpeg",
    "png": "png",
    "gif": "gif",
    "webp": "webp",
}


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
def _split_uri(uri: str) -> Tuple[str, str]:
    parsed = urlparse(uri)
    return parsed.netloc, parsed.path.lstrip("/")


def _read_s3(uri: str) -> Optional[bytes]:
    try:
        bucket, key = _split_uri(uri)
        resp = _s3.get_object(Bucket=bucket, Key=key)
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


def _write_s3_uri(uri: str, body: str, content_type: str) -> str:
    bucket, key = _split_uri(uri)
    _s3.put_object(Bucket=bucket, Key=key, Body=body.encode("utf-8"), ContentType=content_type)
    return uri


def _shadow_uri(parsed_text_uri: str) -> str:
    """Sibling audit object next to result.json (shadow mode)."""
    if parsed_text_uri.endswith(".json"):
        return parsed_text_uri[: -len(".json")] + ".vision.json"
    return parsed_text_uri + ".vision.json"


# --------------------------------------------------------------------------- #
# Document resolution (mirrors idp_common.models.Document.load_document)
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
# OCR text / image extraction
# --------------------------------------------------------------------------- #
def _ocr_text(parsed_text_uri: str) -> Optional[str]:
    """Read current page OCR text from result.json ({"text": ...}) or plain text."""
    raw = _read_s3(parsed_text_uri)
    if raw is None:
        return None
    text = raw.decode("utf-8", "replace")
    try:
        payload = json.loads(text)
    except Exception:  # noqa: BLE001
        return text  # not JSON → treat as plain text
    if isinstance(payload, dict):
        for key in ("text", "markdown", "content"):
            val = payload.get(key)
            if isinstance(val, str):
                return val
        return ""
    if isinstance(payload, str):
        return payload
    return ""


def _image_block(image_uri: str) -> Optional[Dict[str, Any]]:
    raw = _read_s3(image_uri)
    if raw is None:
        return None
    ext = os.path.splitext(urlparse(image_uri).path)[1].lstrip(".").lower()
    fmt = _IMAGE_FORMATS.get(ext, "jpeg")
    return {"image": {"format": fmt, "source": {"bytes": raw}}}


# --------------------------------------------------------------------------- #
# Bedrock Converse (image + text)
# --------------------------------------------------------------------------- #
def _converse_vision(system_text: str, user_text: str, image_block: Dict[str, Any]) -> str:
    resp = _bedrock.converse(
        modelId=_VISION_MODEL_ID,
        system=[{"text": system_text}],
        messages=[{"role": "user", "content": [image_block, {"text": user_text}]}],
        inferenceConfig={"maxTokens": _MAX_TOKENS, "temperature": 0.0},
    )
    return resp["output"]["message"]["content"][0]["text"]


def _correct_page(raw_ocr_text: str, image_block: Dict[str, Any], language: str) -> str:
    prompts = _load_prompts("ocr_correction")
    system_text = prompts["ocr_correction_system"].format(language=language)
    user_text = prompts["ocr_correction_user"].format(raw_ocr_text=raw_ocr_text)
    return _converse_vision(system_text, user_text, image_block).strip()


# --------------------------------------------------------------------------- #
# Handler
# --------------------------------------------------------------------------- #
def _skip(document_id: Optional[str], reason: str) -> Dict[str, Any]:
    logger.info("Skipping vision-correction for %s: %s", document_id, reason)
    return {"skipped": True, "documentId": document_id, "reason": reason}


def lambda_handler(event: Dict[str, Any], _context: Any) -> Dict[str, Any]:
    logger.info(
        "ocr-vision-correction hook invoked: hookPoint=%s executionArn=%s",
        event.get("hookPoint"),
        event.get("executionArn"),
    )
    try:
        document = _load_document(event.get("document"))
        if not document:
            return _skip(None, "document payload missing or unresolvable")

        document_id = document.get("id") or document.get("input_key")
        pages: Dict[str, Any] = document.get("pages") or {}
        if not pages:
            return _skip(document_id, "document has no pages")

        language = (document.get("metadata") or {}).get("language") or os.environ.get(
            "DEFAULT_LANGUAGE", "en"
        )

        ordered_ids = sorted(pages.keys(), key=_page_sort_key)
        if _MAX_PAGES > 0:
            ordered_ids = ordered_ids[:_MAX_PAGES]

        corrected = 0
        skipped: List[str] = []
        results: List[Dict[str, Any]] = []

        for page_id in ordered_ids:
            page = pages[page_id] or {}
            image_uri = page.get("image_uri")
            parsed_text_uri = page.get("parsed_text_uri")
            if not image_uri or not parsed_text_uri:
                skipped.append(page_id)
                continue

            image_block = _image_block(image_uri)
            if image_block is None:
                skipped.append(page_id)
                continue

            raw_ocr_text = _ocr_text(parsed_text_uri)
            if raw_ocr_text is None:
                # Could not read existing OCR text — do not risk overwriting.
                skipped.append(page_id)
                continue

            try:
                corrected_text = _correct_page(raw_ocr_text, image_block, language)
            except Exception as exc:  # noqa: BLE001 — never lose original OCR text
                logger.warning("Page %s vision-correction failed: %s", page_id, exc)
                skipped.append(page_id)
                continue

            target_uri = parsed_text_uri if _OVERWRITE_OCR else _shadow_uri(parsed_text_uri)
            _write_s3_uri(
                target_uri,
                json.dumps({"text": corrected_text}, ensure_ascii=False),
                "application/json",
            )
            corrected += 1
            results.append(
                {"page_id": page_id, "target_uri": target_uri, "chars": len(corrected_text)}
            )

        logger.info(
            "ocr-vision-correction complete: %s corrected=%s skipped=%s overwrite=%s",
            document_id,
            corrected,
            len(skipped),
            _OVERWRITE_OCR,
        )
        return {
            "documentId": document_id,
            "status": "completed",
            "overwrite": _OVERWRITE_OCR,
            "pagesCorrected": corrected,
            "pagesSkipped": skipped,
            "results": results,
            "completedAt": _now(),
        }
    except Exception as exc:  # noqa: BLE001 — never break the host pipeline
        logger.exception("ocr-vision-correction hook error: %s", exc)
        return _skip(None, f"unexpected error: {exc}")
