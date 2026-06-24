# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""CloudFormation custom-resource Lambda for the document-narrative feature.

Runs on Create / Update / Delete and wires this feature into the host:

On Create / Update:
  1. (optional) Copies the UMD UI bundle from
     s3://<FEATURE_BUCKET>/<FEATURE_ARTIFACT_PREFIX>/<FEATURE_VERSION>/ui-bundle.js
     into s3://<WEBUI_BUCKET>/features/<FEATURE_ID>/v<FEATURE_VERSION>/ui-bundle.js.
     This feature is hook-only by default — if no bundle is published, the copy
     is skipped and the feature registers without a UI tab.
  2. registerFeature  — adds/updates the InstalledFeatures row (IAM-auth AppSync).
  3. registerFeatureHooks — registers the postSummarization hook so the host's
     pipeline-hooks dispatcher invokes NarrativeHookFunction after summarization.

On Delete:
  1. unregisterFeatureHooks, then unregisterFeature (failures logged, never block).
  2. Deletes the copied UI bundle (best-effort).

The execution role is tagged `idp:feature-id=<FEATURE_ID>` (template.yaml) so the
host WebUIBucket policy scopes writes to features/<FEATURE_ID>/*.

MIT-0; structure adapted from the in-repo feature-platform samples (no Amazon
Software License source used).
"""

from __future__ import annotations

import json
import logging
import os
import urllib.request
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import boto3
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.exceptions import ClientError
from botocore.session import Session

logger = logging.getLogger()
logger.setLevel(os.environ.get("LOG_LEVEL", "INFO"))

_FEATURE_ID = os.environ["FEATURE_ID"]
_FEATURE_DISPLAY_NAME = os.environ["FEATURE_DISPLAY_NAME"]
_FEATURE_VERSION = os.environ["FEATURE_VERSION"]
_WEBUI_BUCKET = os.environ["WEBUI_BUCKET"]
_FEATURE_BUCKET = os.environ["FEATURE_BUCKET"]
_FEATURE_ARTIFACT_PREFIX = os.environ.get("FEATURE_ARTIFACT_PREFIX", "").rstrip("/")
_APPSYNC_URL = os.environ["APPSYNC_API_URL"]
_FEATURE_API_ENDPOINT = os.environ.get("FEATURE_API_ENDPOINT", "")
_HOOK_FUNCTION_ARN = os.environ.get("HOOK_FUNCTION_ARN", "")
# Hook point this feature contributes (matches feature.yaml -> pipelineHooks).
_HOOK_POINT = os.environ.get("HOOK_POINT", "postSummarization")

_s3 = boto3.client("s3")


def _artifact_prefix() -> str:
    return f"{_FEATURE_ARTIFACT_PREFIX}/{_FEATURE_VERSION}"


def _assert_substituted() -> None:
    """Guard against unsubstituted publish-time tokens (clear CW message)."""
    for name, val in (
        ("FEATURE_VERSION", _FEATURE_VERSION),
        ("FEATURE_ARTIFACT_PREFIX", _FEATURE_ARTIFACT_PREFIX),
    ):
        if not val or "TOKEN" in val:
            raise RuntimeError(
                f"{name} env var is unsubstituted/empty ({val!r}). Re-run the "
                f"feature publish step so template.yaml's <..._TOKEN> placeholders "
                f"are baked, then redeploy."
            )


# --------------------------------------------------------------------------- #
# UI bundle (optional — hook-only features publish no bundle)
# --------------------------------------------------------------------------- #
def _bundle_ui(request_type: str) -> Optional[str]:
    src_key = f"{_artifact_prefix()}/ui-bundle.js"
    dst_key = f"features/{_FEATURE_ID}/v{_FEATURE_VERSION}/ui-bundle.js"

    if request_type in ("Create", "Update"):
        try:
            _s3.copy_object(
                CopySource={"Bucket": _FEATURE_BUCKET, "Key": src_key},
                Bucket=_WEBUI_BUCKET,
                Key=dst_key,
                MetadataDirective="REPLACE",
                ContentType="application/javascript",
                CacheControl="public,max-age=31536000,immutable",
            )
            logger.info("Copied UI bundle -> s3://%s/%s", _WEBUI_BUCKET, dst_key)
            return f"features/{_FEATURE_ID}/v{_FEATURE_VERSION}/"
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code in ("NoSuchKey", "404", "NoSuchBucket", "AccessDenied"):
                logger.info("No UI bundle (%s) — registering hook-only feature", code)
                return None
            raise
    if request_type == "Delete":
        try:
            _s3.delete_object(Bucket=_WEBUI_BUCKET, Key=dst_key)
        except Exception as exc:  # noqa: BLE001
            logger.warning("UI bundle delete failed (ignored): %s", exc)
    return None


# --------------------------------------------------------------------------- #
# AppSync (IAM-signed GraphQL)
# --------------------------------------------------------------------------- #
_REGISTER_QUERY = """
mutation Register($input: RegisterFeatureInput!) {
  registerFeature(input: $input) { featureId installedVersion installedAt }
}
"""
_UNREGISTER_QUERY = """
mutation Unregister($featureId: String!) { unregisterFeature(featureId: $featureId) }
"""
_REGISTER_HOOKS_QUERY = """
mutation RegisterHooks($input: RegisterFeatureHooksInput!) {
  registerFeatureHooks(input: $input) { featureId hookCount registeredAt }
}
"""
_UNREGISTER_HOOKS_QUERY = """
mutation UnregisterHooks($featureId: String!) { unregisterFeatureHooks(featureId: $featureId) }
"""


def _call_appsync(query: str, variables: Dict[str, Any]) -> Dict[str, Any]:
    session = Session()
    creds = session.get_credentials()
    parsed = urlparse(_APPSYNC_URL)
    region = os.environ.get("AWS_REGION") or (
        parsed.hostname.split(".")[-3] if parsed.hostname else "ap-northeast-2"
    )
    body = json.dumps({"query": query, "variables": variables}).encode("utf-8")
    aws_req = AWSRequest(
        method="POST", url=_APPSYNC_URL, data=body,
        headers={"Content-Type": "application/json"},
    )
    SigV4Auth(creds, "appsync", region).add_auth(aws_req)
    req = urllib.request.Request(
        _APPSYNC_URL, data=body, headers=dict(aws_req.headers.items()), method="POST"
    )
    with urllib.request.urlopen(req, timeout=15) as resp:  # noqa: S310
        parsed_body = json.loads(resp.read().decode("utf-8"))
    if parsed_body.get("errors"):
        raise RuntimeError(f"AppSync errors: {parsed_body['errors']}")
    return parsed_body.get("data") or {}


def _register(ui_bundle_path: Optional[str], stack_id: str) -> None:
    caller = boto3.client("sts").get_caller_identity()
    region = os.environ.get("AWS_REGION", "ap-northeast-2")
    stack_name = stack_id.split("/")[-2] if "/" in stack_id else stack_id
    feature_input: Dict[str, Any] = {
        "featureId": _FEATURE_ID,
        "displayName": _FEATURE_DISPLAY_NAME,
        "installedVersion": _FEATURE_VERSION,
        "stackName": os.environ.get("AWS_STACK_NAME", stack_name),
        "stackId": stack_id,
        "stackRegion": region,
        "featureApiEndpoint": _FEATURE_API_ENDPOINT or None,
        "installedBy": caller.get("Arn", "unknown"),
    }
    if ui_bundle_path:
        feature_input["uiBundlePath"] = ui_bundle_path
    _call_appsync(_REGISTER_QUERY, {"input": feature_input})


def _register_hooks() -> None:
    if not _HOOK_FUNCTION_ARN:
        logger.warning("HOOK_FUNCTION_ARN unset — skipping registerFeatureHooks")
        return
    hooks: List[Dict[str, Any]] = [
        {
            "point": _HOOK_POINT,
            "arn": _HOOK_FUNCTION_ARN,
            "order": 100,
            "onError": "continue",
            "enabled": True,
        }
    ]
    result = _call_appsync(
        _REGISTER_HOOKS_QUERY, {"input": {"featureId": _FEATURE_ID, "hooks": hooks}}
    )
    logger.info("registerFeatureHooks: %s", result)


def _unregister() -> None:
    _call_appsync(_UNREGISTER_QUERY, {"featureId": _FEATURE_ID})


def _unregister_hooks() -> None:
    _call_appsync(_UNREGISTER_HOOKS_QUERY, {"featureId": _FEATURE_ID})


# --------------------------------------------------------------------------- #
# CloudFormation custom-resource protocol
# --------------------------------------------------------------------------- #
def _send_response(event: Dict[str, Any], status: str, reason: str) -> None:
    body = json.dumps(
        {
            "Status": status,
            "Reason": reason,
            "PhysicalResourceId": event.get("PhysicalResourceId")
            or f"{_FEATURE_ID}-{event['LogicalResourceId']}",
            "StackId": event["StackId"],
            "RequestId": event["RequestId"],
            "LogicalResourceId": event["LogicalResourceId"],
            "Data": {},
        }
    ).encode("utf-8")
    req = urllib.request.Request(event["ResponseURL"], data=body, method="PUT")
    with urllib.request.urlopen(req, timeout=15) as resp:  # noqa: S310
        resp.read()


def lambda_handler(event: Dict[str, Any], _context: Any) -> None:
    logger.info("CFN custom resource: %s", event.get("RequestType"))
    try:
        request_type = event["RequestType"]
        if request_type in ("Create", "Update"):
            _assert_substituted()
            bundle_path = _bundle_ui(request_type)
            _register(bundle_path, event["StackId"])
            _register_hooks()
        elif request_type == "Delete":
            _bundle_ui(request_type)
            for label, fn in (
                ("unregisterFeatureHooks", _unregister_hooks),
                ("unregisterFeature", _unregister),
            ):
                try:
                    fn()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("%s failed (ignored): %s", label, exc)
        _send_response(event, "SUCCESS", "OK")
    except Exception as exc:  # noqa: BLE001
        logger.exception("Custom resource failed")
        _send_response(event, "FAILED", str(exc))
