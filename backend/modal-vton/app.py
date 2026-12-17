import io
import json
import logging
import os
import subprocess
import threading
import time
from pathlib import Path

from contract import ContractError, render_outfit, validate_payload
from fashn_runtime import create_fashn_pipeline
from security import AuthenticationError, ReplayWindow, verify_request

MODEL_ID = "fashn-ai/fashn-vton-1.5"
MODEL_REVISION = "b56146615d758bcdfa0af3083b567c459ac8cde5"
FASHN_SOURCE_REF = "194a30deb69ebf9acc445a13a8695a0d85aa16ea"
WEIGHTS_DIR = os.environ.get("FASHN_WEIGHTS_DIR", "/model-cache/fashn-vton-1.5")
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


def check_runtime_licenses():
    result = subprocess.run(
        [
            "python",
            "/opt/aiwardrobe/check_licenses.py",
            "--policy",
            "/opt/aiwardrobe/license_policy.json",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise RuntimeError("Runtime license policy check failed")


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
    started = time.perf_counter()
    if poll_fn and isinstance(payload, dict) and "callId" in payload:
        call_id = payload["callId"]
        if not isinstance(call_id, str) or not call_id.startswith("fc-") or len(call_id) > 100:
            raise RequestError("Invalid call ID", 400)
        image, pass_timings, request_id = poll_fn(call_id)
    else:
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


def _run_inference(validated):
    pipeline = get_pipeline()
    with _INFERENCE_LOCK:
        return render_outfit(pipeline, validated)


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
    source = Path(__file__).parent
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("git", "libgl1", "libglib2.0-0")
        .pip_install(
            "torch==2.5.1",
            "torchvision==0.20.1",
            extra_options="--index-url https://download.pytorch.org/whl/cu121",
        )
        .pip_install(
            *(
                line.strip()
                for line in Path(__file__).with_name("requirements-runtime.txt").read_text().splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            )
        )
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
        # Modal no longer auto-mounts sibling modules. Keep the explicit list
        # narrow so the image never contains local weights, tests or secrets.
        .add_local_python_source("contract", "security", "fashn_runtime")
        .add_local_file(source / "requirements-runtime.txt", "/root/requirements-runtime.txt")
    )

    @app.function(image=image, timeout=60)
    def audit_runtime():
        check_runtime_licenses()
        from fashn_runtime import install_parser_stub
        install_parser_stub()
        from fashn_vton.pipeline import TryOnPipeline
        assert TryOnPipeline and not Path("/model-cache/fashn-human-parser").exists()
        return "pip-licenses passed, pinned FASHN import passed with parser stub"

    @app.local_entrypoint()
    def verify():
        print(audit_runtime.remote())

    @app.function(
        image=image, gpu="L4", cpu=(2, 4), memory=(16384, 24576),
        timeout=840, startup_timeout=180, retries=0,
        max_containers=1, scaledown_window=60,
        volumes={WEIGHTS_DIR: model_volume},
    )
    def drape(validated):
        image, passes = _run_inference(validated)
        return image, passes, validated["requestId"]

    def wait_for_result(call_id):
        # Bound every HTTP hop below the proxy read timeout. A continuation
        # fetches this same call and cannot start another paid inference.
        try:
            return modal.FunctionCall.from_id(call_id).get(timeout=40)
        except TimeoutError as exc:
            raise PendingRender(call_id) from exc
        except Exception as exc:
            raise RequestError("Could not retrieve inference result", 502) from exc

    def start_render(validated):
        call = drape.spawn(validated)
        image, passes, request_id = wait_for_result(call.object_id)
        if request_id != validated["requestId"]:
            raise RuntimeError("Unexpected inference result")
        return image, passes

    # Reject invalid requests before allocating an L4. The public endpoint
    # holds the HMAC secret, the GPU worker only sees validated inputs.
    @app.function(
        image=image, cpu=(0.25, 1), memory=(512, 2048),
        timeout=900, startup_timeout=180,
        max_containers=1, scaledown_window=2,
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
