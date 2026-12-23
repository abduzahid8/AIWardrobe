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

MODEL_ID = "black-forest-labs/FLUX.2-klein-4B"
MODEL_REVISION = "e7b7dc27f91deacad38e78976d1f2b499d76a294"
DIFFUSERS_REF = "40992e4044186e292c46c3e4a4c9350d51e1b99e"
WEIGHTS_DIR = os.environ.get("FLUX2_WEIGHTS_DIR", "/model-cache/flux2-klein-4b")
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


class RequestError(ValueError):
    def __init__(self, message, status_code):
        super().__init__(message)
        self.status_code = status_code


def ensure_model_weights(weights_dir=WEIGHTS_DIR):
    path = Path(weights_dir)
    index_path = path / "model_index.json"
    if index_path.is_file():
        return path
    path.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=MODEL_ID,
            revision=MODEL_REVISION,
            local_dir=str(path),
        )
    except Exception as exc:
        raise RuntimeError("Unable to download pinned Apache-2.0 FLUX.2-klein-4B weights") from exc
    if not index_path.is_file():
        raise RuntimeError("Pinned FLUX.2-klein-4B download did not produce model_index.json")
    return path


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
            import torch

            if torch.cuda.is_available():
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            from flux2_runtime import create_flux2_pipeline

            pipeline = create_flux2_pipeline(WEIGHTS_DIR, MODEL_ID, MODEL_REVISION)
            transformer_dtype = getattr(getattr(pipeline, "transformer", None), "dtype", None)
            if transformer_dtype is not None and str(transformer_dtype) != "torch.bfloat16":
                raise RuntimeError("Modal L4 did not enable the required bf16 inference dtype")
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

    if isinstance(payload, dict) and (payload.get("action") == "derive" or payload.get("mode") == "personal"):
        raise RequestError("Personal mode and body derivation have been removed", 410)

    started = time.perf_counter()
    if poll_fn and isinstance(payload, dict) and "callId" in payload:
        call_id = payload["callId"]
        if not isinstance(call_id, str) or not call_id.startswith("fc-") or len(call_id) > 100:
            raise RequestError("Invalid call ID", 400)
        raw_poll_timeout = payload.get("pollTimeoutSec")
        poll_timeout_sec = None
        if raw_poll_timeout is not None:
            if isinstance(raw_poll_timeout, bool) or not isinstance(raw_poll_timeout, (int, float)):
                raise RequestError("pollTimeoutSec must be a number between 1 and 120", 400)
            if raw_poll_timeout < 1 or raw_poll_timeout > 120:
                raise RequestError("pollTimeoutSec must be between 1 and 120", 400)
            poll_timeout_sec = float(raw_poll_timeout)
        image, pass_timings, request_id = (
            poll_fn(call_id, poll_timeout_sec) if poll_timeout_sec is not None else poll_fn(call_id)
        )
    else:
        raw_async_mode = payload.get("asyncMode", False) if isinstance(payload, dict) else False
        if not isinstance(raw_async_mode, bool):
            raise RequestError("asyncMode must be a boolean", 400)
        try:
            validated = validate_payload(payload)
        except ContractError as exc:
            raise RequestError(str(exc), exc.status_code) from exc
        if raw_async_mode:
            validated["asyncMode"] = True
        request_id = validated["requestId"]
        try:
            image, pass_timings = inference_fn(validated)
        except PendingRender:
            raise
        except Exception as exc:
            logging.getLogger("aiwardrobe.modal_vton").exception(
                "FLUX.2-klein-4B inference failed request_id=%s", request_id,
            )
            raise RequestError("FLUX.2-klein-4B inference failed", 502) from exc
    output = io.BytesIO()
    try:
        image.save(output, format="WEBP", quality=93, method=2)
    except (OSError, ValueError) as exc:
        raise RequestError("FLUX.2-klein-4B output could not be encoded as WebP", 502) from exc
    telemetry = {
        "requestId": request_id,
        "model": MODEL_ID,
        "modelRevision": MODEL_REVISION,
        "sourceRevision": DIFFUSERS_REF,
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
        "aiwardrobe-flux2-klein-weights",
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
            "torch==2.6.0",
            "torchvision==0.21.0",
            extra_options="--index-url https://download.pytorch.org/whl/cu124",
        )
        .pip_install(*_runtime_reqs)
        .pip_install(
            f"diffusers @ git+https://github.com/huggingface/diffusers.git@{DIFFUSERS_REF}",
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
        .add_local_python_source("contract", "security", "flux2_runtime", "prompt_builder", "body_warp")
        .add_local_file(source / "bucket_parameters.json", "/root/bucket_parameters.json")
        .add_local_file(source / "requirements-runtime.txt", "/root/requirements-runtime.txt")
    )

    @app.function(image=image, timeout=60)
    def audit_runtime():
        check_runtime_licenses()
        from diffusers import Flux2KleinPipeline
        from diffusers.utils import is_torch_available
        assert is_torch_available(), "diffusers disabled torch"
        assert Flux2KleinPipeline and not Path("/model-cache/fashn-human-parser").exists()
        return "pip-licenses passed, pinned Flux2KleinPipeline import passed"

    @app.local_entrypoint()
    def verify():
        print(audit_runtime.remote())

    _cls_kwargs = dict(
        image=image,
        gpu="L4",
        cpu=(2, 4),
        memory=(16384, 24576),
        timeout=840,
        startup_timeout=300,
        retries=0,
        max_containers=max(1, int(os.environ.get("MODAL_VTON_MAX_CONTAINERS", "4"))),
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

    def wait_for_result(call_id, timeout=120):
        try:
            return modal.FunctionCall.from_id(call_id).get(timeout=timeout)
        except TimeoutError as exc:
            raise PendingRender(call_id) from exc
        except Exception as exc:
            raise RequestError("Could not retrieve inference result", 502) from exc

    def start_render(validated):
        async_mode = bool(validated.pop("asyncMode", False)) if isinstance(validated, dict) else False
        call = FashnVtonWorker().drape.spawn(validated)
        image_out, passes, request_id = wait_for_result(
            call.object_id,
            timeout=0.5 if async_mode else 120,
        )
        if request_id != validated["requestId"]:
            raise RuntimeError("Unexpected inference result")
        return image_out, passes

    @app.function(
        image=image,
        cpu=(0.25, 1),
        memory=(512, 2048),
        timeout=900,
        startup_timeout=180,
        max_containers=8,
        scaledown_window=120,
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
            )
        except PendingRender as pending:
            return JSONResponse(status_code=202, content={"callId": pending.call_id})
        except RequestError as exc:
            return JSONResponse(status_code=exc.status_code, content={"error": str(exc)})
        return Response(
            content=result,
            media_type="image/webp",
            headers={"X-Modal-Telemetry": json.dumps(telemetry, separators=(",", ":"))},
        )
