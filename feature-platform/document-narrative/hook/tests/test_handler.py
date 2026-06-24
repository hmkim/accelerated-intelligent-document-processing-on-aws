# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Unit tests for the document-narrative postSummarization hook.

Run: cd feature-platform/document-narrative/hook && pytest -q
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
        self.puts = []      # (bucket, key, body_str, content_type)

    def put(self, uri, data):
        self.objects[uri] = data.encode("utf-8") if isinstance(data, str) else data

    def get_object(self, Bucket, Key):
        uri = f"s3://{Bucket}/{Key}"
        if uri not in self.objects:
            raise RuntimeError(f"NoSuchKey: {uri}")
        return {"Body": io.BytesIO(self.objects[uri])}

    def put_object(self, Bucket, Key, Body, ContentType):
        body = Body.decode("utf-8") if isinstance(Body, (bytes, bytearray)) else Body
        self.puts.append((Bucket, Key, body, ContentType))


class FakeBedrock:
    def __init__(self):
        self.calls = []

    def converse(self, **kw):
        self.calls.append(kw)
        model = kw.get("modelId", "")
        text = "DOC-NARRATIVE" if "sonnet" in model else "PAGE-NARRATIVE"
        return {"output": {"message": {"content": [{"text": text}]}}}


@pytest.fixture
def fakes(monkeypatch):
    s3 = FakeS3()
    br = FakeBedrock()
    monkeypatch.setattr(handler, "_s3", s3)
    monkeypatch.setattr(handler, "_bedrock", br)
    return s3, br


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #
def test_coerce_text_variants():
    assert handler._coerce_text("hello") == "hello"
    assert handler._coerce_text({"markdown": "# H"}) == "# H"
    assert handler._coerce_text({"text": "plain"}) == "plain"
    assert handler._coerce_text(
        {"Blocks": [{"BlockType": "LINE", "Text": "a"}, {"BlockType": "LINE", "Text": "b"}]}
    ) == "a\nb"
    assert handler._coerce_text(["x", {"text": "y"}]) == "x\ny"
    assert handler._coerce_text(None) == ""


def test_page_sort_key_numeric_order():
    ids = ["10", "2", "1"]
    assert sorted(ids, key=handler._page_sort_key) == ["1", "2", "10"]


def test_sections_by_page():
    doc = {"sections": [{"section_id": "s1", "page_ids": ["1", "2"]}, {"section_id": "s2", "page_ids": ["2"]}]}
    m = handler._sections_by_page(doc)
    assert [s["section_id"] for s in m["2"]] == ["s1", "s2"]
    assert [s["section_id"] for s in m["1"]] == ["s1"]


# --------------------------------------------------------------------------- #
# Handler behaviour
# --------------------------------------------------------------------------- #
def test_skip_when_no_document(fakes):
    out = handler.lambda_handler({"hookPoint": "postSummarization"}, None)
    assert out["skipped"] is True


def test_skip_when_no_pages(fakes):
    doc = {"id": "d1", "input_key": "CoA/d1.pdf", "output_bucket": "out", "pages": {}}
    out = handler.lambda_handler({"document": doc}, None)
    assert out["skipped"] is True
    assert out["documentId"] == "d1"


def test_happy_path_generates_artifacts(fakes):
    s3, br = fakes
    s3.put("s3://out/CoA/d1.pdf/p1.txt", "Lot Number: P2302237\npH: 5.9")
    s3.put("s3://out/CoA/d1.pdf/p2.txt", "Protein: 103 mg/vial")
    doc = {
        "id": "d1",
        "input_key": "CoA/d1.pdf",
        "output_bucket": "out",
        "metadata": {"language": "en"},
        "pages": {
            "1": {"page_id": "1", "parsed_text_uri": "s3://out/CoA/d1.pdf/p1.txt"},
            "2": {"page_id": "2", "parsed_text_uri": "s3://out/CoA/d1.pdf/p2.txt"},
        },
        "sections": [
            {"section_id": "s1", "classification": "CoA", "page_ids": ["1"], "attributes": {"lot": "P2302237"}}
        ],
    }
    out = handler.lambda_handler({"document": doc, "executionArn": "arn:exec"}, None)

    assert out["status"] == "completed"
    assert out["total_pages"] == 2

    keys = [k for (_b, k, _body, _ct) in s3.puts]
    assert "CoA/d1.pdf/narrative/page-0001.md" in keys
    assert "CoA/d1.pdf/narrative/page-0002.md" in keys
    assert "CoA/d1.pdf/narrative/document.md" in keys
    assert "CoA/d1.pdf/narrative/narrative.json" in keys

    # index json is valid and references both pages + doc narrative
    idx_body = next(body for (_b, k, body, _ct) in s3.puts if k.endswith("narrative.json"))
    idx = json.loads(idx_body)
    assert idx["total_pages"] == 2
    assert idx["document_narrative"] == "DOC-NARRATIVE"
    assert len(idx["pages"]) == 2

    # page model used for pages, doc model used once for the document narrative
    models = [c["modelId"] for c in br.calls]
    assert sum(1 for m in models if "sonnet" in m) == 1  # document narrative
    assert sum(1 for m in models if "haiku" in m) == 2   # two pages


def test_compressed_document_reference_is_resolved(fakes):
    s3, _br = fakes
    inner = {
        "id": "d2",
        "input_key": "CoA/d2.pdf",
        "output_bucket": "out",
        "pages": {"1": {"page_id": "1", "parsed_text_uri": "s3://out/x.txt"}},
        "sections": [],
    }
    s3.put("s3://working/compressed_documents/d2.json", json.dumps(inner))
    s3.put("s3://out/x.txt", "some page text")
    out = handler.lambda_handler(
        {"document": {"compressed": True, "s3_uri": "s3://working/compressed_documents/d2.json"}},
        None,
    )
    assert out["status"] == "completed"
    assert out["documentId"] == "d2"


def test_max_page_narratives_limit(fakes, monkeypatch):
    monkeypatch.setattr(handler, "_MAX_PAGE_NARRATIVES", 1)
    s3, _br = fakes
    s3.put("s3://out/a.txt", "page one")
    s3.put("s3://out/b.txt", "page two")
    doc = {
        "id": "d3",
        "input_key": "CoA/d3.pdf",
        "output_bucket": "out",
        "pages": {
            "1": {"page_id": "1", "parsed_text_uri": "s3://out/a.txt"},
            "2": {"page_id": "2", "parsed_text_uri": "s3://out/b.txt"},
        },
        "sections": [],
    }
    out = handler.lambda_handler({"document": doc}, None)
    assert out["total_pages"] == 1
