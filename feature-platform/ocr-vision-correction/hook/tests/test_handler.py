# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Unit tests for the ocr-vision-correction postOcr hook.

Run: cd feature-platform/ocr-vision-correction/hook && pytest -q
All AWS calls are faked; no network/credentials required.
"""

import io
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import handler  # noqa: E402


class FakeS3:
    def __init__(self):
        self.objects = {}  # "s3://bucket/key" -> bytes
        self.puts = []      # (uri, body_str, content_type)

    def put(self, uri, data):
        self.objects[uri] = data.encode("utf-8") if isinstance(data, str) else data

    def get_object(self, Bucket, Key):
        uri = f"s3://{Bucket}/{Key}"
        if uri not in self.objects:
            raise RuntimeError(f"NoSuchKey: {uri}")
        return {"Body": io.BytesIO(self.objects[uri])}

    def put_object(self, Bucket, Key, Body, ContentType):
        uri = f"s3://{Bucket}/{Key}"
        body = Body.decode("utf-8") if isinstance(Body, (bytes, bytearray)) else Body
        self.objects[uri] = body.encode("utf-8")
        self.puts.append((uri, body, ContentType))


class FakeBedrock:
    def __init__(self, text="# Corrected\n\npH: 5.9"):
        self.calls = []
        self.text = text

    def converse(self, **kw):
        self.calls.append(kw)
        return {"output": {"message": {"content": [{"text": self.text}]}}}


@pytest.fixture
def fakes(monkeypatch):
    s3 = FakeS3()
    br = FakeBedrock()
    monkeypatch.setattr(handler, "_s3", s3)
    monkeypatch.setattr(handler, "_bedrock", br)
    # Defaults: correct all pages, overwrite result.json.
    monkeypatch.setattr(handler, "_MAX_PAGES", 0)
    monkeypatch.setattr(handler, "_OVERWRITE_OCR", True)
    return s3, br


def _doc(output_bucket="out", input_key="CoA/d1.pdf"):
    return {
        "id": "d1",
        "input_key": input_key,
        "output_bucket": output_bucket,
        "metadata": {"language": "en"},
        "pages": {
            "1": {
                "page_id": "1",
                "image_uri": f"s3://{output_bucket}/{input_key}/pages/1/image.jpg",
                "parsed_text_uri": f"s3://{output_bucket}/{input_key}/pages/1/result.json",
            },
            "2": {
                "page_id": "2",
                "image_uri": f"s3://{output_bucket}/{input_key}/pages/2/image.jpg",
                "parsed_text_uri": f"s3://{output_bucket}/{input_key}/pages/2/result.json",
            },
        },
    }


def _seed_pages(s3, doc):
    for page in doc["pages"].values():
        s3.put(page["image_uri"], b"\xff\xd8\xff\xe0JPEGBYTES")
        s3.put(page["parsed_text_uri"], json.dumps({"text": "pH: 5,9 (raw ocr)"}))


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #
def test_ocr_text_reads_result_json(fakes):
    s3, _br = fakes
    s3.put("s3://out/r.json", json.dumps({"text": "hello"}))
    assert handler._ocr_text("s3://out/r.json") == "hello"


def test_ocr_text_plain_text_fallback(fakes):
    s3, _br = fakes
    s3.put("s3://out/r.txt", "plain markdown")
    assert handler._ocr_text("s3://out/r.txt") == "plain markdown"


def test_ocr_text_missing_returns_none(fakes):
    assert handler._ocr_text("s3://out/missing.json") is None


def test_image_block_format_detection(fakes):
    s3, _br = fakes
    s3.put("s3://out/p/image.png", b"PNGDATA")
    block = handler._image_block("s3://out/p/image.png")
    assert block["image"]["format"] == "png"
    assert block["image"]["source"]["bytes"] == b"PNGDATA"


def test_shadow_uri():
    assert handler._shadow_uri("s3://b/p/result.json") == "s3://b/p/result.vision.json"
    assert handler._shadow_uri("s3://b/p/result") == "s3://b/p/result.vision.json"


def test_page_sort_key_numeric_order():
    assert sorted(["10", "2", "1"], key=handler._page_sort_key) == ["1", "2", "10"]


# --------------------------------------------------------------------------- #
# Handler behaviour
# --------------------------------------------------------------------------- #
def test_skip_when_no_document(fakes):
    out = handler.lambda_handler({"hookPoint": "postOcr"}, None)
    assert out["skipped"] is True


def test_skip_when_no_pages(fakes):
    out = handler.lambda_handler(
        {"document": {"id": "d1", "input_key": "k", "output_bucket": "out", "pages": {}}}, None
    )
    assert out["skipped"] is True
    assert out["documentId"] == "d1"


def test_overwrite_mode_rewrites_result_json(fakes):
    s3, br = fakes
    doc = _doc()
    _seed_pages(s3, doc)
    out = handler.lambda_handler({"document": doc, "executionArn": "arn:exec"}, None)

    assert out["status"] == "completed"
    assert out["overwrite"] is True
    assert out["pagesCorrected"] == 2
    assert out["pagesSkipped"] == []

    # result.json overwritten in place with {"text": corrected}
    written = s3.objects["s3://out/CoA/d1.pdf/pages/1/result.json"].decode("utf-8")
    assert json.loads(written)["text"] == "# Corrected\n\npH: 5.9"

    # Each page sent image + text to Bedrock Converse
    assert len(br.calls) == 2
    content = br.calls[0]["messages"][0]["content"]
    assert any("image" in block for block in content)
    assert any("text" in block for block in content)


def test_shadow_mode_does_not_mutate_result_json(fakes, monkeypatch):
    monkeypatch.setattr(handler, "_OVERWRITE_OCR", False)
    s3, _br = fakes
    doc = _doc()
    _seed_pages(s3, doc)
    out = handler.lambda_handler({"document": doc}, None)

    assert out["overwrite"] is False
    assert out["pagesCorrected"] == 2
    # original result.json untouched
    orig = json.loads(s3.objects["s3://out/CoA/d1.pdf/pages/1/result.json"].decode("utf-8"))
    assert orig["text"] == "pH: 5,9 (raw ocr)"
    # audit copy written instead
    assert "s3://out/CoA/d1.pdf/pages/1/result.vision.json" in s3.objects


def test_max_pages_caps_processing(fakes, monkeypatch):
    monkeypatch.setattr(handler, "_MAX_PAGES", 1)
    s3, br = fakes
    doc = _doc()
    _seed_pages(s3, doc)
    out = handler.lambda_handler({"document": doc}, None)
    assert out["pagesCorrected"] == 1
    assert len(br.calls) == 1


def test_page_without_image_is_skipped_not_failed(fakes):
    s3, br = fakes
    doc = _doc()
    _seed_pages(s3, doc)
    doc["pages"]["2"].pop("image_uri")  # page 2 missing image
    out = handler.lambda_handler({"document": doc}, None)
    assert out["status"] == "completed"
    assert out["pagesCorrected"] == 1
    assert "2" in out["pagesSkipped"]


def test_bedrock_failure_leaves_ocr_intact(fakes, monkeypatch):
    s3, _br = fakes
    doc = _doc()
    _seed_pages(s3, doc)

    def boom(**_kw):
        raise RuntimeError("bedrock down")

    monkeypatch.setattr(handler._bedrock, "converse", boom)
    out = handler.lambda_handler({"document": doc}, None)
    assert out["status"] == "completed"
    assert out["pagesCorrected"] == 0
    assert out["pagesSkipped"] == ["1", "2"]
    # original OCR text preserved
    orig = json.loads(s3.objects["s3://out/CoA/d1.pdf/pages/1/result.json"].decode("utf-8"))
    assert orig["text"] == "pH: 5,9 (raw ocr)"


def test_compressed_document_reference_is_resolved(fakes):
    s3, _br = fakes
    inner = _doc(input_key="CoA/d2.pdf")
    inner["id"] = "d2"
    _seed_pages(s3, inner)
    s3.put("s3://working/compressed_documents/d2.json", json.dumps(inner))
    out = handler.lambda_handler(
        {"document": {"compressed": True, "s3_uri": "s3://working/compressed_documents/d2.json"}},
        None,
    )
    assert out["status"] == "completed"
    assert out["documentId"] == "d2"
    assert out["pagesCorrected"] == 2
