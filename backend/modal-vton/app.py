import base64
import io
import json
import logging
import os
import subprocess
import threading
import time
from pathlib import Path

from contract import ContractError, render_outfit, validate_payload
from security import AuthenticationError, ReplayWindow, verify_request

MODEL_ID = "fashn-ai/fashn-vton-1.5"
MODEL_REVISION = "b56146615d758bcdfa0af3083b567c459ac8cde5"
FASHN_SOURCE_REF = "194a30deb69ebf9acc445a13a8695a0d85aa16ea"
WEIGHTS_DIR = os.environ.get("FASHN_WEIGHTS_DIR", "/model-cache/fashn-vton-1.5")
MEDIAPIPE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"
)
MEDIAPIPE_MODEL_SHA256 = "64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b"
MAX_REQUEST_BYTES = 40 * 1024 * 1024
_PIPELINE = None
_PIPELINE_LOCK = threading.Lock()
_INFERENCE_LOCK = threading.Lock()
_REPLAY_WINDOW = ReplayWindow()


class PendingRender(Exception):
    def __init__(self, call_id):
        self.call_id = call_id


class DeriveResponse(Exception):
    def __init__(self, body_spec):
        self.body_spec = body_spec


class RequestError(ValueError):
    def __init__(self, message, status_code):
        super().__init__(message)
        self.status_code = status_code


def ensure_model_weights(weights_dir=WEIGHTS_DIR):
    path = Path(weights_dir)
    model_path = path / "model.safetensors"
    if model_path.is_file():
        return model_path
    path.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=MODEL_ID,
            filename="model.safetensors",
            revision=MODEL_REVISION,
            local_dir=str(path),
        )
    except Exception as exc:
        raise RuntimeError("Unable to download pinned Apache-2.0 FASHN VTON weights") from exc
    if not Path(downloaded).is_file():
        raise RuntimeError("Pinned FASHN model download did not produce model.safetensors")
    return Path(downloaded)


def check_runtime_licenses(skip_required=False):
    cmd = [
        "python",
        "/opt/aiwardrobe/check_licenses.py",
        "--policy",
        "/opt/aiwardrobe/license_policy.json",
    ]
    if skip_required:
        cmd.append("--skip-required")
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"Runtime license policy check failed: {result.stderr}")


def get_pipeline():
    global _PIPELINE
    if _PIPELINE is not None:
        return _PIPELINE
    with _PIPELINE_LOCK:
        if _PIPELINE is None:
            check_runtime_licenses()
            ensure_model_weights()
            volume = globals().get("model_volume")
            if volume is not None:
                volume.commit()
            from fashn_runtime import create_fashn_pipeline

            pipeline = create_fashn_pipeline(WEIGHTS_DIR)
            if str(pipeline.inference_dtype) != "torch.bfloat16":
                raise RuntimeError("Modal L4 did not enable the required bf16 inference dtype")
            if not getattr(__import__("sys").modules.get("fashn_human_parser"), "__aiwardrobe_stub__", False):
                raise RuntimeError("FASHN parser stub was not installed before pipeline import")
            _PIPELINE = pipeline
    return _PIPELINE


def _json_loads_strict(raw_body):
    def reject_constant(value):
        raise ValueError(f"Invalid JSON constant: {value}")

    try:
        return json.loads(raw_body, parse_constant=reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise RequestError("Request body must be valid JSON", 400) from exc


def process_signed_request(
    raw_body,
    headers,
    secret,
    inference_fn,
    replay_window=None,
    now=None,
    poll_fn=None,
    pose_prep_fn=None,
    derive_fn=None,
):
    if len(raw_body) > MAX_REQUEST_BYTES:
        raise RequestError("Request body exceeds the 40 MiB limit", 413)
    try:
        verify_request(
            secret=secret,
            timestamp=headers.get("x-modal-timestamp", ""),
            nonce=headers.get("x-modal-nonce", ""),
            signature=headers.get("x-modal-signature", ""),
            body=raw_body,
            replay_window=replay_window or _REPLAY_WINDOW,
            now=now,
        )
    except AuthenticationError as exc:
        raise RequestError(str(exc), 401) from exc
    payload = _json_loads_strict(raw_body)

    if derive_fn and isinstance(payload, dict) and payload.get("action") == "derive":
        if payload.get("photoProcessingConsent") is not True:
            raise RequestError("photoProcessingConsent must be true", 400)
        gender_model = payload.get("genderModel")
        if gender_model not in ("male", "female"):
            raise RequestError("genderModel must be male or female", 400)
        photo_b64 = payload.get("photoBase64")
        if not isinstance(photo_b64, str) or not photo_b64:
            raise RequestError("photoBase64 is required", 400)
        height_cm = payload.get("heightCm")
        try:
            body_spec = derive_fn(photo_b64, gender_model, height_cm)
        except ValueError as exc:
            raise RequestError(str(exc), 422) from exc
        except Exception as exc:
            logging.getLogger("aiwardrobe.modal_vton").exception("Derive failed")
            raise RequestError("Body spec derivation failed", 502) from exc
        raise DeriveResponse(body_spec)

    started = time.perf_counter()
    if poll_fn and isinstance(payload, dict) and "callId" in payload:
        call_id = payload["callId"]
        if not isinstance(call_id, str) or not call_id.startswith("fc-") or len(call_id) > 100:
            raise RequestError("Invalid call ID", 400)
        image, pass_timings, request_id = poll_fn(call_id)
    else:
        if pose_prep_fn and isinstance(payload, dict):
            needs_person_pose = (
                payload.get("mode") == "personal" or not payload.get("precomputedDwpose")
            )
            garments = payload.get("garments") if isinstance(payload.get("garments"), list) else []
            needs_garment_prep = any(
                isinstance(g, dict) and g.get("garmentPhotoType") in ("auto", "model") and not g.get("garmentPose")
                for g in garments
            )
            if needs_person_pose or needs_garment_prep:
                try:
                    payload = pose_prep_fn(payload)
                except ValueError as exc:
                    raise RequestError(str(exc), 422) from exc
        try:
            validated = validate_payload(payload)
        except ContractError as exc:
            raise RequestError(str(exc), exc.status_code) from exc
        request_id = validated["requestId"]
        try:
            image, pass_timings = inference_fn(validated)
        except PendingRender:
            raise
        except Exception as exc:
            logging.getLogger("aiwardrobe.modal_vton").exception(
                "FASHN inference failed request_id=%s", request_id,
            )
            raise RequestError("FASHN inference failed", 502) from exc
    output = io.BytesIO()
    try:
        image.save(output, format="WEBP", quality=90, method=4)
    except (OSError, ValueError) as exc:
        raise RequestError("FASHN output could not be encoded as WebP", 502) from exc
    telemetry = {
        "requestId": request_id,
        "model": MODEL_ID,
        "modelRevision": MODEL_REVISION,
        "sourceRevision": FASHN_SOURCE_REF,
        "totalMs": round((time.perf_counter() - started) * 1000),
        "passes": pass_timings,
        "dtype": "bf16",
    }
    return output.getvalue(), telemetry


def _run_inference(validated, pipeline=None):
    import torch

    active_pipeline = pipeline or get_pipeline()
    with _INFERENCE_LOCK, torch.inference_mode():
        return render_outfit(active_pipeline, validated)


try:
    import modal
    from fastapi import Request
    from fastapi.responses import JSONResponse, Response
except ModuleNotFoundError:
    modal = None


if modal is not None:
    app = modal.App("aiwardrobe-fashn-vton")
    model_volume = modal.Volume.from_name(
        "aiwardrobe-fashn-vton-weights",
        create_if_missing=True,
        version=2,
    )
    source = Path(__file__).resolve().parent
    stage1_source = source.parent / "mannequin-stage1"

    _req_file = Path(__file__).with_name("requirements-runtime.txt")
    _runtime_reqs = (
        [
            line.strip()
            for line in _req_file.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        if _req_file.is_file()
        else []
    )

    image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("git", "libgl1", "libglib2.0-0")
        .pip_install(
            "torch==2.5.1",
            "torchvision==0.20.1",
            extra_options="--index-url https://download.pytorch.org/whl/cu121",
        )
        .pip_install(*_runtime_reqs)
        .pip_install(
            f"fashn-vton @ git+https://github.com/fashn-AI/fashn-vton-1.5.git@{FASHN_SOURCE_REF}",
            extra_options="--no-deps",
        )
        .add_local_file(
            Path(__file__).with_name("check_licenses.py"),
            remote_path="/opt/aiwardrobe/check_licenses.py",
            copy=True,
        )
        .add_local_file(
            Path(__file__).with_name("license_policy.json"),
            remote_path="/opt/aiwardrobe/license_policy.json",
            copy=True,
        )
        .run_commands(
            "python /opt/aiwardrobe/check_licenses.py --policy /opt/aiwardrobe/license_policy.json"
        )
        .add_local_python_source("contract", "security", "fashn_runtime")
        .add_local_file(source / "requirements-runtime.txt", "/root/requirements-runtime.txt")
    )

    pose_image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("libgl1", "libglib2.0-0", "curl")
        .pip_install(
            "mediapipe==0.10.21",
            "numpy==1.26.4",
            "pillow==11.1.0",
            "fastapi==0.115.8",
            "pip-licenses==5.0.0",
        )
        .run_commands(
            "mkdir -p /opt/aiwardrobe/models && "
            f"curl -fsSL '{MEDIAPIPE_MODEL_URL}' -o /opt/aiwardrobe/models/pose_landmarker_heavy.task && "
            f"echo '{MEDIAPIPE_MODEL_SHA256}  /opt/aiwardrobe/models/pose_landmarker_heavy.task' | sha256sum -c -"
        )
        .add_local_file(
            Path(__file__).with_name("check_licenses.py"),
            remote_path="/opt/aiwardrobe/check_licenses.py",
            copy=True,
        )
        .add_local_file(
            Path(__file__).with_name("license_policy.json"),
            remote_path="/opt/aiwardrobe/license_policy.json",
            copy=True,
        )
        .run_commands(
            "python /opt/aiwardrobe/check_licenses.py --policy /opt/aiwardrobe/license_policy.json --skip-required"
        )
        .add_local_file(stage1_source / "pose_analysis.py", "/opt/aiwardrobe/stage1/pose_analysis.py")
        .add_local_file(stage1_source / "observable_ratios.py", "/opt/aiwardrobe/stage1/observable_ratios.py")
        .add_local_file(stage1_source / "bucket_parameters.json", "/opt/aiwardrobe/stage1/bucket_parameters.json")
        .add_local_python_source("contract", "security", "pose_cpu")
    )

    @app.function(image=image, timeout=60)
    def audit_runtime():
        check_runtime_licenses()
        from fashn_runtime import install_parser_stub
        install_parser_stub()
        from fashn_vton.pipeline import TryOnPipeline
        assert TryOnPipeline and not Path("/model-cache/fashn-human-parser").exists()
        return "pip-licenses passed, pinned FASHN import passed with parser stub"

    @app.function(image=pose_image, timeout=60)
    def audit_pose_runtime():
        check_runtime_licenses(skip_required=True)
        import mediapipe as mp
        assert mp.__version__ == "0.10.21"
        return "mediapipe 0.10.21 Apache-2.0 license check passed"

    @app.local_entrypoint()
    def verify():
        print(audit_runtime.remote())
        print(audit_pose_runtime.remote())

    _cls_kwargs = dict(
        image=image,
        gpu="L4",
        cpu=(2, 4),
        memory=(16384, 24576),
        timeout=840,
        startup_timeout=180,
        retries=0,
        max_containers=1,
        scaledown_window=120,
        volumes={WEIGHTS_DIR: model_volume},
        enable_memory_snapshot=True,
        experimental_options={"enable_gpu_snapshot": True},
    )
    try:
        _worker_cls_dec = app.cls(**_cls_kwargs)
    except TypeError:
        _cls_kwargs.pop("experimental_options", None)
        _worker_cls_dec = app.cls(**_cls_kwargs)

    @_worker_cls_dec
    class FashnVtonWorker:
        @modal.enter(snap=True)
        def load_pipeline(self):
            self.pipeline = get_pipeline()

        @modal.method()
        def drape(self, validated):
            result_img, passes = _run_inference(validated, pipeline=self.pipeline)
            return result_img, passes, validated["requestId"]

    @app.function(
        image=pose_image,
        cpu=1,
        memory=1024,
        timeout=60,
        max_containers=2,
        scaledown_window=60,
    )
    def derive_body_spec_fn(photo_b64: str, gender_model: str, height_cm=None):
        from pose_cpu import derive_body_spec

        if photo_b64.startswith("data:"):
            photo_b64 = photo_b64.split(",", 1)[1]
        raw_bytes = base64.b64decode(photo_b64, validate=True)
        return derive_body_spec(raw_bytes, gender_model, height_cm=height_cm)

    @app.function(
        image=pose_image,
        cpu=1,
        memory=1024,
        timeout=60,
        max_containers=2,
        scaledown_window=60,
    )
    def prepare_pose_fn(payload: dict):
        from pose_cpu import classify_garment_photo_type, extract_dwpose_from_image

        updated = dict(payload)
        if updated.get("mode") == "personal" or not updated.get("precomputedDwpose"):
            person_b64 = updated.get("personImageBase64", "")
            if person_b64.startswith("data:"):
                person_b64 = person_b64.split(",", 1)[1]
            person_bytes = base64.b64decode(person_b64, validate=True)
            updated["precomputedDwpose"] = extract_dwpose_from_image(
                person_bytes,
                bucket_id=updated.get("mannequinBucketId", "personal"),
            )
        garments = []
        for g in updated.get("garments", []):
            g_copy = dict(g)
            ptype = g_copy.get("garmentPhotoType", "flat-lay")
            if ptype in ("auto", "model") and not g_copy.get("garmentPose"):
                gb64 = g_copy.get("imageBase64", "")
                if gb64.startswith("data:"):
                    gb64 = gb64.split(",", 1)[1]
                g_bytes = base64.b64decode(gb64, validate=True)
                detected_type, g_pose = classify_garment_photo_type(g_bytes)
                if ptype == "auto":
                    g_copy["garmentPhotoType"] = detected_type
                if g_copy["garmentPhotoType"] == "model":
                    g_copy["garmentPose"] = g_pose
            garments.append(g_copy)
        updated["garments"] = garments
        return updated

    def wait_for_result(call_id):
        try:
            return modal.FunctionCall.from_id(call_id).get(timeout=40)
        except TimeoutError as exc:
            raise PendingRender(call_id) from exc
        except Exception as exc:
            raise RequestError("Could not retrieve inference result", 502) from exc

    def start_render(validated):
        call = FashnVtonWorker().drape.spawn(validated)
        image_out, passes, request_id = wait_for_result(call.object_id)
        if request_id != validated["requestId"]:
            raise RuntimeError("Unexpected inference result")
        return image_out, passes

    @app.function(
        image=image,
        cpu=(0.25, 1),
        memory=(512, 2048),
        timeout=900,
        startup_timeout=180,
        max_containers=1,
        scaledown_window=2,
        secrets=[modal.Secret.from_name("aiwardrobe-modal")],
    )
    @modal.fastapi_endpoint(method="POST", label="fashn-vton")
    async def render_endpoint(request: Request):
        from starlette.concurrency import run_in_threadpool

        raw_body = bytearray()
        async for chunk in request.stream():
            if len(chunk) + len(raw_body) > MAX_REQUEST_BYTES:
                return JSONResponse(status_code=413, content={"error": "Request too large"})
            raw_body.extend(chunk)
        try:
            result, telemetry = await run_in_threadpool(
                process_signed_request,
                raw_body=bytes(raw_body),
                headers={key.lower(): value for key, value in request.headers.items()},
                secret=os.environ.get("MODAL_SHARED_SECRET", ""),
                inference_fn=start_render,
                poll_fn=wait_for_result,
                pose_prep_fn=lambda p: prepare_pose_fn.remote(p),
                derive_fn=lambda photo, gender, h: derive_body_spec_fn.remote(photo, gender, h),
            )
        except DeriveResponse as derived:
            return JSONResponse(status_code=200, content={"success": True, "bodySpec": derived.body_spec})
        except PendingRender as pending:
            return JSONResponse(status_code=202, content={"callId": pending.call_id})
        except RequestError as exc:
            return JSONResponse(status_code=exc.status_code, content={"error": str(exc)})
        return Response(
            content=result,
            media_type="image/webp",
            headers={"X-Modal-Telemetry": json.dumps(telemetry, separators=(",", ":"))},
        )
