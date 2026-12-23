"""Step 1: Extract keypoints/descriptors and match correspondences in RAM."""

from __future__ import annotations

import sys

from pipeline.common import PROJECT_ROOT, resolve_path
from pipeline.step3_depth_trt import load_tensorrt


def _reciprocal_pairs(first: dict, second: dict, score_threshold: float) -> list[dict]:
    import torch

    if len(first["descriptors"]) == 0 or len(second["descriptors"]) == 0:
        return []
    similarity = first["descriptors"] @ second["descriptors"].T
    scores, nearest_b = similarity.max(dim=1)
    nearest_a = similarity.argmax(dim=0)
    index_a = torch.arange(len(nearest_b), device=similarity.device)
    keep = (nearest_a[nearest_b] == index_a) & (scores > score_threshold)
    uv_a = first["keypoints"][keep].cpu().tolist()
    uv_b = second["keypoints"][nearest_b[keep]].cpu().tolist()
    confidence = scores[keep].clamp(max=1).cpu().tolist()
    return [{"reference_uv": a, "current_uv": b, "score": s} for a, b, s in zip(uv_a, uv_b, confidence)]


def _build_xfeat_trt_backbone(engine_path):
    import torch

    trt = load_tensorrt()

    class _TensorRTXFeat(torch.nn.Module):
        def __init__(self, path):
            super().__init__()
            self.logger = trt.Logger(trt.Logger.WARNING)
            if not trt.init_libnvinfer_plugins(self.logger, ""):
                raise RuntimeError("TensorRT plugin initialization failed.")
            self.runtime = trt.Runtime(self.logger)
            self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
            if self.engine is None or self.engine.has_implicit_batch_dimension or self.engine.num_bindings != 4:
                raise RuntimeError("Expected the static XFeat engine with four bindings.")
            self.context = self.engine.create_execution_context()
            if self.context is None:
                raise RuntimeError("Could not create the XFeat engine context.")
            self.bindings = [0] * 4
            self.tensors = {}
            for name, channels, is_input in (
                ("image", 3, True),
                ("features", 64, False),
                ("keypoints", 65, False),
                ("reliability", 1, False),
            ):
                shape = (1, channels, 480, 640) if is_input else (1, channels, 60, 80)
                index = self.engine.get_binding_index(name)
                if (
                    index < 0
                    or self.engine.binding_is_input(index) != is_input
                    or self.engine.get_binding_dtype(index) != trt.float32
                    or self.engine.get_binding_format(index) != trt.TensorFormat.LINEAR
                    or tuple(self.engine.get_binding_shape(index)) != shape
                ):
                    raise RuntimeError(f"Unexpected XFeat binding for {name}.")
                if is_input:
                    self.input_index = index
                else:
                    tensor = torch.empty(shape, device="cuda", dtype=torch.float32)
                    self.tensors[name] = tensor
                    self.bindings[index] = tensor.data_ptr()

        def forward(self, image):
            if image.shape != (1, 3, 480, 640):
                raise ValueError("The XFeat TensorRT engine expects a 640x480 image.")
            image = image.contiguous()
            self.bindings[self.input_index] = image.data_ptr()
            if not self.context.execute_async_v2(self.bindings, torch.cuda.current_stream().cuda_stream):
                raise RuntimeError("XFeat TensorRT execution failed.")
            return tuple(self.tensors[name] for name in ("features", "keypoints", "reliability"))

    return _TensorRTXFeat(engine_path)


class FeatureMatcher:
    """Loads the configured AI feature extractor/matcher once and runs on image pairs."""

    def __init__(self, config: dict):
        feat_cfg = config["features"]
        self.matcher_name = feat_cfg["matcher"]
        if self.matcher_name == "superpoint-lightglue":
            from run_motion_stereo import infer_correspondences, prepare_models

            self._infer = infer_correspondences
            self._sp_config = {
                "weights_directory": resolve_path(feat_cfg["weights_directory"]),
                "max_keypoints": int(feat_cfg["max_keypoints"]),
                "match_threshold": float(feat_cfg["match_threshold"]),
                "torch_threads": int(feat_cfg["torch_threads"]),
                "device": feat_cfg["device"],
            }
            self._models = prepare_models(self._sp_config)
            return

        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("XFeat requires CUDA.")
        torch.cuda.set_device(0)
        vendor = PROJECT_ROOT / "motion_stereo/third_party"
        if str(vendor) not in sys.path:
            sys.path.insert(0, str(vendor))
        from xfeat.modules.xfeat import XFeat

        engine = feat_cfg.get("xfeat_engine")
        top_k = int(feat_cfg.get("xfeat_top_k", 512))
        self._score_threshold = float(feat_cfg.get("xfeat_score_threshold", 0.82))
        if engine:
            model = XFeat(weights=None, top_k=top_k)
            model.net = _build_xfeat_trt_backbone(resolve_path(engine))
        else:
            model = XFeat(weights=str(vendor / "xfeat/weights/xfeat.pt"), top_k=top_k)
        self._xfeat = model
        self._torch = torch

    def run(self, pair) -> list[dict]:
        """Return candidate matches as [{'reference_uv': [u, v], 'current_uv': [u, v], 'score': s}]."""
        if self.matcher_name == "superpoint-lightglue":
            return self._infer(pair, self._models, self._sp_config)["matches"]

        with self._torch.inference_mode():
            features = [
                self._xfeat.detectAndCompute(self._xfeat.parse_input(img[:, :, ::-1].copy()))[0]
                for img in (pair.reference, pair.current)
            ]
            matches = _reciprocal_pairs(*features, self._score_threshold)
            self._torch.cuda.synchronize()
            return matches
