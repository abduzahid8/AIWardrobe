import importlib.machinery
import sys
import types


def install_parser_stub():
    module = types.ModuleType("fashn_human_parser")
    module.__spec__ = importlib.machinery.ModuleSpec("fashn_human_parser", loader=None)
    module.__file__ = "<in-memory-parser-stub>"
    module.__aiwardrobe_stub__ = True
    module.CATEGORY_TO_BODY_COVERAGE = {
        "tops": "upper",
        "bottoms": "lower",
        "one-pieces": "full",
    }
    module.BODY_COVERAGE_TO_LABELS = {"upper": [], "lower": [], "full": []}
    module.LABELS_TO_IDS = {}
    module.IDENTITY_LABELS = []

    class FashnHumanParserStub:
        def __init__(self, *args, **kwargs):
            self.predict_calls = 0

        def predict(self, image):
            import numpy as np

            self.predict_calls += 1
            return np.zeros(image.shape[:2], dtype=np.uint8)

    module.FashnHumanParser = FashnHumanParserStub
    sys.modules["fashn_human_parser"] = module
    return module


class PrecomputedPoseModel:
    """Provides precomputed person DWPose (and optional garment DWPose for model photos)."""

    def __init__(self):
        self._person_pose = None
        self._garment_pose = None
        self._call_index = 0

    def set_pose(self, person_pose, garment_pose=None):
        self._person_pose = person_pose
        self._garment_pose = garment_pose
        self._call_index = 0

    def __call__(self, _image):
        if self._person_pose is None:
            raise RuntimeError("Precomputed DWPose data was not set for this request")
        idx = self._call_index
        self._call_index += 1
        if idx == 0:
            return self._person_pose
        if self._garment_pose is not None:
            return self._garment_pose
        from fashn_vton.dwpose import get_dummy_dw_keypoints

        return get_dummy_dw_keypoints()


def create_fashn_pipeline(weights_dir):
    parser_stub = install_parser_stub()
    from fashn_vton.pipeline import TryOnPipeline

    class PrecomputedFashnPipeline(TryOnPipeline):
        def _validate_weights(self):
            import os

            model_path = os.path.join(self.weights_dir, "model.safetensors")
            if not os.path.isfile(model_path):
                raise FileNotFoundError(f"FASHN model weights are missing: {model_path}")

        def _setup_pose_model(self):
            self.pose_model = PrecomputedPoseModel()

        def _setup_hp_model(self):
            self.hp_model = parser_stub.FashnHumanParser()

    return PrecomputedFashnPipeline(weights_dir=weights_dir, device="cuda")


def batch_drape_pair(pipeline, person_image, person_pose, items, num_timesteps, seed):
    """Run two (category, garment_image, photo_type, garment_pose) items in a single B=2 denoiser pass."""
    import cv2
    import numpy as np
    import torch
    from fashn_human_parser import CATEGORY_TO_BODY_COVERAGE
    from fashn_vton.dwpose import draw_pose
    from fashn_vton.preprocessing import (
        BODY_COVERAGE_TO_FASHN_LABELS,
        FASHN_LABELS_TO_IDS,
        create_clothing_agnostic_image,
        create_garment_image,
    )
    from fashn_vton.utils import get_dummy_dw_keypoints, normalize_uint8_to_neg1_1, numpy_to_torch

    torch.manual_seed(seed)
    if pipeline.device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    person_resized = pipeline.pre_resize(person_image, allow_upsampling=False)
    person_np = np.array(person_resized)
    person_pose_img = draw_pose(person_pose, person_np.shape[0], person_np.shape[1], grayscale=True)
    person_pose_padded = pipeline.resize_pad_fn(person_pose_img, interpolation=cv2.INTER_NEAREST_EXACT)
    person_seg_pred = pipeline.hp_model.predict(person_np)

    def _to_tensor(img):
        t = numpy_to_torch(img).unsqueeze(0)
        if t.ndim == 3:
            t = t.unsqueeze(1)
        return normalize_uint8_to_neg1_1(t).to(device=pipeline.device, dtype=pipeline.inference_dtype)

    ca_list = []
    garment_list = []
    person_pose_list = []
    garment_pose_list = []
    cat_list = []

    person_pose_tensor = _to_tensor(person_pose_padded)

    for category, garment_img, photo_type, garment_pose in items:
        effective_type = "model" if photo_type == "model" else "flat-lay"
        g_resized = pipeline.pre_resize(garment_img, allow_upsampling=False)
        g_np = np.array(g_resized)
        g_pose = (
            garment_pose
            if (effective_type == "model" and garment_pose is not None)
            else get_dummy_dw_keypoints()
        )
        g_pose_img = draw_pose(g_pose, g_np.shape[0], g_np.shape[1], grayscale=True)
        g_seg_pred = pipeline.hp_model.predict(g_np)

        body_coverage = CATEGORY_TO_BODY_COVERAGE.get(category)
        labels_to_segment = BODY_COVERAGE_TO_FASHN_LABELS.get(body_coverage)
        labels_to_segment_indices = [FASHN_LABELS_TO_IDS[label] for label in labels_to_segment]

        ca_image = create_clothing_agnostic_image(
            img_np=person_np.copy(),
            seg_pred=person_seg_pred.copy(),
            labels_to_segment_indices=labels_to_segment_indices.copy(),
            body_coverage=body_coverage,
            disable_masking=True,
            logger=pipeline.logger,
        )
        g_processed = create_garment_image(
            img_np=g_np,
            seg_pred=g_seg_pred,
            labels_to_segment_indices=labels_to_segment_indices.copy(),
            disable_masking=effective_type == "flat-lay",
        )

        ca_padded = pipeline.resize_pad_fn(ca_image, mem_padding=True)
        g_padded = pipeline.resize_pad_fn(g_processed)
        g_pose_padded = pipeline.resize_pad_fn(g_pose_img, interpolation=cv2.INTER_NEAREST_EXACT)

        ca_list.append(_to_tensor(ca_padded))
        garment_list.append(_to_tensor(g_padded))
        person_pose_list.append(person_pose_tensor)
        garment_pose_list.append(_to_tensor(g_pose_padded))
        cat_list.append(pipeline.CATEGORY_TO_LABEL[category])

    images = pipeline._sample(
        ca_images=torch.cat(ca_list, dim=0),
        garment_images=torch.cat(garment_list, dim=0),
        person_poses=torch.cat(person_pose_list, dim=0),
        garment_poses=torch.cat(garment_pose_list, dim=0),
        garment_categories=torch.tensor(cat_list, device=pipeline.device),
        num_timesteps=num_timesteps,
        guidance_scale=1.5,
        skip_cfg_last_n_steps=1,
        use_tqdm=False,
    )
    return [pipeline.resize_pad_fn.unpad(img).convert("RGB") for img in images]
