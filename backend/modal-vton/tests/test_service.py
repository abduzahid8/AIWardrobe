import base64
import json
import sys
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import RequestError, process_signed_request
from check_licenses import inspect_licenses
from contract import ContractError, render_outfit, validate_payload
from fashn_runtime import install_parser_stub
from security import ReplayWindow, signature_for


def image_b64(color):
    buffer = BytesIO()
    Image.new("RGB", (32, 64), color).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def payload():
    candidate = [[0.5, 0.02 + index / 20] for index in range(18)]
    return {
        "requestId": "f74e1265-4e31-4f4e-9db3-9bc5a995e72f",
        "mannequinBucketId": "m_h1_sh1_wt1_b1",
        "photoProcessingConsent": True,
        "numTimesteps": 20,
        "personImageBase64": image_b64((128, 128, 128)),
        "precomputedDwpose": {
            "schemaVersion": "dwpose-keypoints/v1",
            "bucketId": "m_h1_sh1_wt1_b1",
            "coordinateSpace": "normalized_image_xy_0_to_1",
            "image": {"file": "front_rgb.png", "width": 32, "height": 64},
            "visibleBodyKeypoints": 18,
            "pose": {
                "bodies": {"candidate": candidate, "subset": [[index for index in range(18)]]},
                "hands": [],
                "faces": [],
            },
        },
        "garments": [
            {"category": "tops", "garmentPhotoType": "flat-lay", "imageBase64": image_b64((255, 255, 255))},
            {"category": "bottoms", "garmentPhotoType": "flat-lay", "imageBase64": image_b64((120, 80, 60))},
        ],
    }


def signed_headers(body, timestamp="1700000000", nonce="f74e1265-4e31-4f4e-9db3-9bc5a995e72e", secret="test-secret"):
    return {
        "x-modal-timestamp": timestamp,
        "x-modal-nonce": nonce,
        "x-modal-signature": signature_for(secret, timestamp, nonce, body),
    }


def test_signed_request_returns_webp_and_uses_precomputed_pose_payload():
    raw = json.dumps(payload(), separators=(",", ":")).encode()
    calls = []

    def fake_inference(validated):
        calls.append(validated)
        return Image.new("RGB", (32, 64), (120, 100, 80)), [
            {"category": "bottoms", "elapsedMs": 12},
            {"category": "tops", "elapsedMs": 14},
        ]

    result, telemetry = process_signed_request(
        raw,
        signed_headers(raw),
        "test-secret",
        fake_inference,
        ReplayWindow(),
        now=1_700_000_000,
    )

    assert result[:4] == b"RIFF"
    assert result[8:12] == b"WEBP"
    assert telemetry["passes"][0]["category"] == "bottoms"
    assert calls[0]["garments"][0][0] == "bottoms"
    assert calls[0]["pose"]["bodies"]["candidate"][0] == [0.5, 0.02]


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda data: data.update(photoProcessingConsent=False), "photoProcessingConsent"),
        (lambda data: data.update(numTimesteps=21), "numTimesteps"),
        (
            lambda data: data.update(
                garments=[
                    {"category": "one-pieces", "garmentPhotoType": "flat-lay", "imageBase64": image_b64((1, 2, 3))},
                    {"category": "tops", "garmentPhotoType": "flat-lay", "imageBase64": image_b64((1, 2, 3))},
                ]
            ),
            "one-pieces",
        ),
    ],
)
def test_payload_rejects_contract_violations(change, message):
    data = payload()
    change(data)
    with pytest.raises(ContractError, match=message):
        validate_payload(data)


def test_hmac_rejects_wrong_signature_and_stale_timestamp():
    raw = json.dumps(payload(), separators=(",", ":")).encode()
    with pytest.raises(RequestError, match="signature"):
        process_signed_request(
            raw,
            {**signed_headers(raw), "x-modal-signature": "0" * 64},
            "test-secret",
            lambda _: pytest.fail("inference must not run"),
            ReplayWindow(),
            now=1_700_000_000,
        )
    with pytest.raises(RequestError, match="replay window"):
        process_signed_request(
            raw,
            signed_headers(raw),
            "test-secret",
            lambda _: pytest.fail("inference must not run"),
            ReplayWindow(),
            now=1_700_000_400,
        )


def test_hmac_rejects_nonce_replay():
    raw = json.dumps(payload(), separators=(",", ":")).encode()
    replay_window = ReplayWindow()
    for _ in range(2):
        headers = signed_headers(raw)
        if _:
            with pytest.raises(RequestError, match="already been used"):
                process_signed_request(
                    raw,
                    headers,
                    "test-secret",
                    lambda _: (Image.new("RGB", (32, 64)), []),
                    replay_window,
                    now=1_700_000_000,
                )
        else:
            process_signed_request(
                raw,
                headers,
                "test-secret",
                lambda _: (Image.new("RGB", (32, 64)), []),
                replay_window,
                now=1_700_000_000,
            )


def test_parser_stub_replaces_upstream_dependency_without_model_weights():
    stub = install_parser_stub()
    parser = stub.FashnHumanParser()
    parsed = parser.predict(type("ImageArray", (), {"shape": (7, 9, 3)})())

    assert sys.modules["fashn_human_parser"].__aiwardrobe_stub__ is True
    assert sys.modules["fashn_human_parser"].__file__ == "<in-memory-parser-stub>"
    assert parsed.shape == (7, 9)
    assert parser.predict_calls == 1
    requirements = [
        line.strip().lower()
        for line in (ROOT / "requirements-runtime.txt").read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert not any("fashn-human-parser" in line for line in requirements)


def test_outfit_passes_are_ordered_bottoms_then_tops_and_segmentation_free():
    validated = validate_payload(payload())
    calls = []

    class FakePipeline:
        class Pose:
            def set_pose(self, value):
                calls.append(("pose", value))

        pose_model = Pose()

        def __call__(self, **kwargs):
            calls.append((kwargs["category"], kwargs["segmentation_free"], kwargs["garment_photo_type"]))
            return type("Output", (), {"images": [Image.new("RGB", (32, 64))]})()

    _, timings = render_outfit(FakePipeline(), validated)
    assert [call[0] for call in calls if call[0] != "pose"] == ["bottoms", "tops"]
    assert all(call[1:] == (True, "flat-lay") for call in calls if call[0] != "pose")
    assert [item["category"] for item in timings] == ["bottoms", "tops"]


def test_license_policy_requires_apache_fashn_and_rejects_parser_or_noncommercial():
    policy = json.loads((ROOT / "license_policy.json").read_text())
    packages = [
        {"Name": "fashn-vton", "Version": "1.5.0", "License": "Apache-2.0"},
        {"Name": "numpy", "Version": "1.26.4", "License": "BSD-3-Clause"},
    ]
    assert inspect_licenses(packages, policy) == ([], [])
    failures, _ = inspect_licenses(
        packages
        + [{"Name": "fashn-human-parser", "Version": "0.1.1", "License": "See LICENSE"}],
        policy,
    )
    assert any("forbidden distribution" in failure for failure in failures)
    failures, _ = inspect_licenses(
        [
            {"Name": "fashn-vton", "Version": "1.5.0", "License": "Apache-2.0"},
            {"Name": "sample-model", "Version": "1.0", "License": "CC BY-NC 4.0"},
        ],
        policy,
    )
    assert any("non-commercial license" in failure for failure in failures)


def test_one_piece_and_invalid_pose_index():
    data = payload()
    data["garments"] = [{**data["garments"][0], "category": "one-pieces"}]
    assert validate_payload(data)["garments"][0][0] == "one-pieces"
    data["precomputedDwpose"]["pose"]["bodies"]["subset"][0][0] = 99
    with pytest.raises(ContractError, match="joint index"):
        validate_payload(data)


def test_future_skew_nonce_lives_until_end_of_valid_window():
    from security import AuthenticationError, verify_request
    body = b"{}"
    headers = signed_headers(body)
    replay = ReplayWindow()
    def authenticate(now):
        return verify_request("test-secret", headers["x-modal-timestamp"], headers["x-modal-nonce"],
                              headers["x-modal-signature"], body, replay, now=now)
    assert authenticate(1_699_999_710)
    with pytest.raises(AuthenticationError, match="already been used"):
        authenticate(1_700_000_200)


def test_signed_continuation_never_dispatches_new_inference():
    raw = b'{"callId":"fc-example"}'
    def poll(call_id):
        assert call_id == "fc-example"
        return Image.new("RGB", (32, 64)), [{"category": "tops", "elapsedMs": 14}], "original"
    _, telemetry = process_signed_request(
        raw, signed_headers(raw), "test-secret", lambda _: pytest.fail("must not dispatch"),
        ReplayWindow(), now=1_700_000_000, poll_fn=poll,
    )
    assert telemetry["passes"][0]["category"] == "tops"
    assert telemetry["requestId"] == "original"


def test_four_slot_outfit_ordering_and_layer_shoes_execution():
    data = payload()
    data.pop("numTimesteps", None)
    data["garments"] = [
        {"category": "shoes", "garmentPhotoType": "flat-lay", "imageBase64": image_b64((90, 60, 40))},
        {"category": "layer", "garmentPhotoType": "flat-lay", "imageBase64": image_b64((20, 30, 50))},
        {"category": "tops", "garmentPhotoType": "flat-lay", "imageBase64": image_b64((245, 245, 245))},
        {"category": "bottoms", "garmentPhotoType": "flat-lay", "imageBase64": image_b64((110, 80, 60))},
    ]
    validated = validate_payload(data)
    assert validated["numTimesteps"] == 10
    assert [g[0] for g in validated["garments"]] == ["bottoms", "tops", "layer", "shoes"]

    calls = []

    class FakePipeline:
        class Pose:
            def set_pose(self, value):
                calls.append(("pose", value))

        pose_model = Pose()

        def __call__(self, **kwargs):
            calls.append((kwargs["category"], kwargs["segmentation_free"], kwargs["garment_photo_type"]))
            return type("Output", (), {"images": [Image.new("RGB", (32, 64), (100, 100, 100))]})()

    out_img, timings = render_outfit(FakePipeline(), validated)
    assert out_img.size == (32, 64)
    assert [c[0] for c in calls if c[0] != "pose"] == ["bottoms", "tops", "tops"]
    assert [t["category"] for t in timings] == ["bottoms", "tops", "layer", "shoes"]


def test_rejects_removed_female_and_personal_with_410():
    for mutator in [
        lambda d: d.update(mannequinBucketId="f_h1_sh1_wt1_b1"),
        lambda d: d.update(mode="personal"),
        lambda d: d.update(action="derive"),
    ]:
        data = payload()
        mutator(data)
        with pytest.raises(ContractError) as exc_info:
            validate_payload(data)
        assert exc_info.value.status_code == 410


def test_one_piece_allows_layer_and_shoes():
    data = payload()
    data["garments"] = [
        {"category": "one-pieces", "garmentPhotoType": "flat-lay", "imageBase64": image_b64((10, 20, 30))},
        {"category": "layer", "garmentPhotoType": "flat-lay", "imageBase64": image_b64((20, 30, 40))},
        {"category": "shoes", "garmentPhotoType": "flat-lay", "imageBase64": image_b64((50, 40, 30))},
    ]
    validated = validate_payload(data)
    assert [g[0] for g in validated["garments"]] == ["one-pieces", "layer", "shoes"]


def test_preserve_inner_placket_protects_jacket_lapels_and_restores_bare_gap():
    from contract import _preserve_inner_placket
    import numpy as np

    w, h = 64, 128
    # Flat-lay navy jacket (20, 30, 70) on white studio background
    jacket_flat = Image.new("RGB", (w, h), (255, 255, 255))
    j_arr = np.asarray(jacket_flat, dtype=np.uint8).copy()
    j_arr[16:100, 12:52] = (20, 30, 70)
    jacket_flat = Image.fromarray(j_arr, mode="RGB")

    # Shirt pass: brown/tan shirt (160, 110, 70)
    shirt_img = Image.new("RGB", (w, h), (160, 110, 70))

    # Layer out: navy jacket lapels on left/right of chest, bare grey mannequin skin (150, 150, 150) in center gap
    layer_arr = np.full((h, w, 3), (20, 30, 70), dtype=np.uint8)
    layer_arr[24:36, 29:35] = (150, 150, 150)  # bare grey mannequin gap
    layer_out = Image.fromarray(layer_arr, mode="RGB")

    pose = {
        "bodies": {
            "candidate": [[0.5, 0.14], [0.5, 0.20], [0.35, 0.22], [0.3, 0.35], [0.3, 0.45], [0.65, 0.22]],
            "subset": [[0, 1, 2, 3, 4, 5]],
        }
    }
    out = _preserve_inner_placket(layer_out, shirt_img, None, pose, layer_garment=jacket_flat)
    out_arr = np.asarray(out)
    # Center bare grey gap should be restored toward shirt color (R > 120)
    assert out_arr[30, 32, 0] > 120
    # Navy jacket lapel pixel (away from gap) must NOT be overwritten by brown shirt
    assert out_arr[30, 20, 2] > out_arr[30, 20, 0]
    assert tuple(int(c) for c in out_arr[30, 20]) == (20, 30, 70)
