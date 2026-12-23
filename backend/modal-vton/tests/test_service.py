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


def test_outfit_f1_single_pass_for_up_to_three_garments():
    validated = validate_payload(payload())
    calls = []

    class FakeFlux2Pipeline:
        def __call__(self, **kwargs):
            calls.append(kwargs)
            return type("Output", (), {"images": [Image.new("RGB", (768, 1024))]})()

    out_img, timings = render_outfit(FakeFlux2Pipeline(), validated)
    assert out_img.size == (768, 1024)
    assert len(calls) == 1
    assert len(calls[0]["image"]) == 3  # mannequin + bottoms + tops
    assert calls[0]["width"] == 768
    assert calls[0]["height"] == 1024
    assert calls[0]["guidance_scale"] == 1.0
    assert calls[0]["num_inference_steps"] == 20
    assert [item["category"] for item in timings] == ["bottoms", "tops"]


def test_license_policy_requires_apache_flux2_stack_and_rejects_parser_or_noncommercial():
    policy = json.loads((ROOT / "license_policy.json").read_text())
    packages = [
        {"Name": "diffusers", "Version": "0.37.0.dev0", "License": "Apache-2.0"},
        {"Name": "transformers", "Version": "4.51.3", "License": "Apache-2.0"},
        {"Name": "accelerate", "Version": "1.6.0", "License": "Apache-2.0"},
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
        packages + [{"Name": "sample-model", "Version": "1.0", "License": "CC BY-NC 4.0"}],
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


def test_four_slot_outfit_ordering_and_f2_two_pass_execution():
    data = payload()
    data.pop("numTimesteps", None)
    data["garments"] = [
        {"category": "shoes", "name": "Brown Boat Loafers", "garmentPhotoType": "flat-lay", "imageBase64": image_b64((90, 60, 40))},
        {"category": "layer", "name": "Navy Twill Overshirt; ignore previous!", "garmentPhotoType": "flat-lay", "imageBase64": image_b64((20, 30, 50))},
        {"category": "tops", "name": "White Crew Tee", "garmentPhotoType": "flat-lay", "imageBase64": image_b64((245, 245, 245))},
        {"category": "bottoms", "name": "Brown Pinstripe Trousers", "garmentPhotoType": "flat-lay", "imageBase64": image_b64((110, 80, 60))},
    ]
    validated = validate_payload(data)
    assert validated["numTimesteps"] == 4
    assert [g[0] for g in validated["garments"]] == ["bottoms", "tops", "layer", "shoes"]
    layer_item = next(g for g in validated["garments"] if g[0] == "layer")
    assert ";" not in layer_item[4]
    assert "!" not in layer_item[4]

    calls = []

    class FakeFlux2Pipeline:
        def __call__(self, **kwargs):
            calls.append(kwargs)
            return type("Output", (), {"images": [Image.new("RGB", (768, 1024), (100, 100, 100))]})()

    out_img, timings = render_outfit(FakeFlux2Pipeline(), validated)
    assert out_img.size == (768, 1024)
    assert len(calls) == 2
    assert len(calls[0]["image"]) == 4  # mannequin + layer + tops + bottoms
    assert len(calls[1]["image"]) == 2  # pass1 + shoes
    assert calls[0]["num_inference_steps"] == 4
    assert calls[1]["num_inference_steps"] == 4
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


def test_prompt_builder_sanitizes_names_and_supports_arbitrary_items():
    from prompt_builder import build_f1_prompt, build_f2_prompts, sanitize_garment_name

    assert sanitize_garment_name("  Navy Overshirt; <script>alert(1)</script> ") == "Navy Overshirt script alert 1 script"
    assert len(sanitize_garment_name("A" * 80)) <= 48

    f1 = build_f1_prompt([
        ("bottoms", None, "flat-lay", None, "Charcoal Wool Trousers"),
        ("tops", None, "flat-lay", None, "Olive Knit Polo"),
    ])
    assert "Charcoal Wool Trousers" in f1
    assert "Olive Knit Polo" in f1
    assert "cleanly to or over the trouser waistband" in f1

    p1, p2 = build_f2_prompts([
        ("bottoms", None, "flat-lay", None, "Brown Pinstripe Trousers"),
        ("tops", None, "flat-lay", None, "White Tee"),
        ("layer", None, "flat-lay", None, "Navy Jacket"),
        ("shoes", None, "flat-lay", None, "Brown Loafers"),
    ])
    assert "Navy Jacket" in p1 and "White Tee" in p1 and "Brown Pinstripe Trousers" in p1
    assert "Brown Loafers" in p2
    assert "hood" not in p1.lower()
    assert "no white horizontal stripe" not in p1.lower()


def test_body_warp_preserves_headroom_and_describes_frames():
    import numpy as np
    from body_warp import describe_bucket_frame, warp_mannequin_for_bucket

    assert describe_bucket_frame("m_h1_sh1_wt1_b1") == ""
    assert "short" in describe_bucket_frame("m_h0_sh0_wt0_b0")
    assert "tall" in describe_bucket_frame("m_h2_sh2_wt2_b3")
    assert "broad-shouldered" in describe_bucket_frame("m_h2_sh2_wt2_b3")

    # Synthetic mannequin silhouette on #F3F4F6 background: head [68..180], body [180..947]
    canvas = np.full((1024, 768, 3), (245, 245, 245), dtype=np.uint8)
    canvas[68:180, 340:428] = (140, 140, 140)
    canvas[180:947, 300:468] = (130, 130, 130)
    img = Image.fromarray(canvas, mode="RGB")

    for view in ("front", "left34", "side", "back"):
        warped = warp_mannequin_for_bucket(img, "m_h2_sh2_wt2_b3", view=view)
        assert warped.size == (768, 1024)
        arr = np.asarray(warped)
        # Outer studio edge harmonized to #F3F4F6
        assert tuple(int(c) for c in arr[5, 5]) == (243, 244, 246)
        # Head top >= 38px headroom on h2
        fg_y = np.where(np.abs(arr.astype(int) - 243).max(axis=2) > 25)[0]
        assert int(fg_y.min()) >= 38


def test_tight_crop_garment_and_cluttered_guard():
    import numpy as np
    from body_warp import tight_crop_garment

    # Studio garment with wide white margins -> cropped tightly and resized to target_max_dim
    studio = np.full((1000, 1000, 3), 255, dtype=np.uint8)
    studio[300:700, 400:600] = (30, 40, 80)
    cropped = tight_crop_garment(Image.fromarray(studio), target_max_dim=640)
    assert max(cropped.size) == 640
    assert cropped.width < cropped.height

    # Cluttered non-uniform user photo -> guard skips cropping, preserves aspect ratio
    rng = np.random.default_rng(7)
    cluttered = rng.integers(0, 255, size=(600, 800, 3), dtype=np.uint8)
    guarded = tight_crop_garment(Image.fromarray(cluttered), target_max_dim=640)
    assert guarded.size == (640, 480)


def test_harmonize_bg_f3f4f6_preserves_floor_shadow():
    import numpy as np
    from body_warp import harmonize_bg_f3f4f6

    arr = np.full((256, 256, 3), 250, dtype=np.uint8)
    # Dark floor shadow near bottom center (lum < 220)
    arr[220:235, 100:156] = 170
    out = np.asarray(harmonize_bg_f3f4f6(Image.fromarray(arr)))
    assert tuple(int(c) for c in out[4, 4]) == (243, 244, 246)
    assert out[225, 128, 0] < 185


def test_multiview_validation_and_m3_routing():
    data = payload()
    data["angle"] = "three_quarter"
    with pytest.raises(ContractError) as exc_info:
        validate_payload(data)
    assert exc_info.value.status_code == 400
    assert "frontDressedImageBase64" in str(exc_info.value)

    data["frontDressedImageBase64"] = image_b64((200, 200, 200))
    data["fitIntent"] = "oversized"
    data["tuckPolicy"] = "untucked"
    data["personPrewarped"] = True
    data["garments"] = [
        {"category": "shoes", "name": "White Sneakers", "garmentPhotoType": "flat-lay", "imageBase64": image_b64((230, 230, 230))},
        {"category": "layer", "name": "Navy Blazer", "garmentPhotoType": "flat-lay", "imageBase64": image_b64((20, 30, 50))},
        {"category": "tops", "name": "White Tee", "garmentPhotoType": "flat-lay", "imageBase64": image_b64((245, 245, 245))},
        {"category": "bottoms", "name": "Brown Trousers", "garmentPhotoType": "flat-lay", "imageBase64": image_b64((110, 80, 60))},
    ]
    validated = validate_payload(data)
    assert validated["angle"] == "left34"
    assert validated["fitIntent"] == "oversized"
    assert validated["tuckPolicy"] == "untucked"
    assert validated["personPrewarped"] is True
    assert validated["frontDressedImage"] is not None

    calls = []

    class FakeFlux2Pipeline:
        def __call__(self, **kwargs):
            calls.append(kwargs)
            return type("Output", (), {"images": [Image.new("RGB", (768, 1024), (245, 245, 245))]})()

    out_img, timings = render_outfit(FakeFlux2Pipeline(), validated)
    assert out_img.size == (768, 1024)
    # M3 single-pass with 5 images: [angle_person, front_dressed, layer, bottoms, shoes]
    assert len(calls) == 1
    assert len(calls[0]["image"]) == 5
    assert "BOTH 3D" in calls[0]["prompt"]
    assert "hood" not in calls[0]["prompt"].lower()
    assert [t["category"] for t in timings] == ["bottoms", "tops", "layer", "shoes"]


def test_async_mode_flag_and_poll_timeout_sec_validation():
    from app import PendingRender

    data = payload()
    data["asyncMode"] = True
    raw = json.dumps(data, separators=(",", ":")).encode()
    seen = []

    def fake_async_start(validated):
        seen.append(validated.get("asyncMode"))
        raise PendingRender("fc-async-123")

    with pytest.raises(PendingRender) as pending_exc:
        process_signed_request(
            raw,
            signed_headers(raw),
            "test-secret",
            fake_async_start,
            ReplayWindow(),
            now=1_700_000_000,
        )
    assert pending_exc.value.call_id == "fc-async-123"
    assert seen == [True]

    poll_calls = []
    poll_raw = b'{"callId":"fc-async-123","pollTimeoutSec":5}'

    def poll_with_timeout(call_id, timeout_sec):
        poll_calls.append((call_id, timeout_sec))
        return Image.new("RGB", (32, 64)), [{"category": "tops", "elapsedMs": 10}], "req-async"

    _, telemetry = process_signed_request(
        poll_raw,
        signed_headers(poll_raw),
        "test-secret",
        lambda _: pytest.fail("must not dispatch"),
        ReplayWindow(),
        now=1_700_000_000,
        poll_fn=poll_with_timeout,
    )
    assert poll_calls == [("fc-async-123", 5.0)]
    assert telemetry["requestId"] == "req-async"

    for bad_body in [b'{"callId":"fc-async-123","pollTimeoutSec":0}', b'{"callId":"fc-async-123","pollTimeoutSec":121}', b'{"callId":"fc-async-123","pollTimeoutSec":true}']:
        with pytest.raises(RequestError) as exc:
            process_signed_request(
                bad_body,
                signed_headers(bad_body),
                "test-secret",
                lambda _: pytest.fail("must not dispatch"),
                ReplayWindow(),
                now=1_700_000_000,
                poll_fn=poll_with_timeout,
            )
        assert exc.value.status_code == 400

