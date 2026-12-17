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
