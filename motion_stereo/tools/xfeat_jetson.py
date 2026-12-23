"""Extract XFeat features and match reciprocal neighbors on CUDA."""
import sys
import time
from pathlib import Path

import torch

from run_depth_trt_jetson import load_tensorrt

VENDOR = Path(__file__).resolve().parents[1] / "third_party"
sys.path.insert(0, str(VENDOR))
from xfeat.modules.xfeat import XFeat


class TensorRTXFeat(torch.nn.Module):
    """Keep dense XFeat outputs on the GPU for sparse decoding and matching."""
    def __init__(self, path):
        super().__init__()
        trt = load_tensorrt()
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
            ("image", 3, True), ("features", 64, False),
            ("keypoints", 65, False), ("reliability", 1, False),
        ):
            shape = (1, channels, 480, 640) if is_input else (1, channels, 60, 80)
            index = self.engine.get_binding_index(name)
            if (index < 0 or self.engine.binding_is_input(index) != is_input
                or self.engine.get_binding_dtype(index) != trt.float32
                or self.engine.get_binding_format(index) != trt.TensorFormat.LINEAR
                or tuple(self.engine.get_binding_shape(index)) != shape):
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


def reciprocal_pairs(first, second):
    if len(first["descriptors"]) == 0 or len(second["descriptors"]) == 0:
        return []
    similarity = first["descriptors"] @ second["descriptors"].T
    scores, nearest_b = similarity.max(dim=1)
    nearest_a = similarity.argmax(dim=0)
    index_a = torch.arange(len(nearest_b), device=similarity.device)
    keep = (nearest_a[nearest_b] == index_a) & (scores > 0.82)
    uv_a = first["keypoints"][keep].cpu().tolist()
    uv_b = second["keypoints"][nearest_b[keep]].cpu().tolist()
    confidence = scores[keep].clamp(max=1).cpu().tolist()
    return [{"reference_uv": a, "current_uv": b, "score": s}
            for a, b, s in zip(uv_a, uv_b, confidence)]


@torch.inference_mode()
def match_pair(pair, engine_path, report):
    start = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("XFeat requires CUDA on this Jetson.")
    torch.cuda.set_device(0)
    weights = VENDOR / "xfeat/weights/xfeat.pt"
    model = XFeat(weights=None if engine_path else str(weights), top_k=512)
    if engine_path:
        model.net = TensorRTXFeat(engine_path)
    report["feature_backend"] = "tensorrt_fp16" if engine_path else "pytorch_cuda_fp32"
    torch.cuda.synchronize()
    report["feature_models_setup_ms"] = (time.perf_counter() - start) * 1000
    features = []
    timings = []
    for image in (pair.reference, pair.current):
        start = time.perf_counter()
        rgb = image[:, :, ::-1].copy()
        features.append(model.detectAndCompute(model.parse_input(rgb))[0])
        torch.cuda.synchronize()
        timings.append((time.perf_counter() - start) * 1000)
    start = time.perf_counter()
    matches = reciprocal_pairs(*features)
    report["mnn_ms"] = (time.perf_counter() - start) * 1000
    report["xfeat_reference_ms"], report["xfeat_current_ms"] = timings
    report["features_and_matching_ms"] = sum(timings) + report["mnn_ms"]
    return matches
