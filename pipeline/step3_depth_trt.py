"""Step 3: Depth Anything V2 Metric Small inference via TensorRT FP16."""

from __future__ import annotations

import sys

import cv2
import numpy as np

from pipeline.common import resolve_path

INPUT_SHAPE = (1, 3, 518, 686)
OUTPUT_SHAPE = (1, 1, 480, 640)


def load_tensorrt():
    try:
        import tensorrt
    except ModuleNotFoundError as exc:
        if exc.name != "tensorrt":
            raise
        version = f"{sys.version_info.major}.{sys.version_info.minor}"
        sys.path.extend((f"/usr/lib/python{version}/dist-packages", "/usr/lib/python3/dist-packages"))
        import tensorrt
    return tensorrt


def preprocess_depth_image(image: np.ndarray) -> np.ndarray:
    """Resize and normalize BGR uint8 image to match the Depth Anything TRT engine."""
    rgb = cv2.resize(
        image.astype(np.float64) * (1.0 / 255.0), (686, 518), interpolation=cv2.INTER_CUBIC
    )[:, :, ::-1]
    rgb = (rgb - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)


class DepthEstimatorTRT:
    """Reuses a TensorRT engine, CUDA stream, and pinned buffers across frames."""

    def __init__(self, config: dict):
        import torch

        engine_path = resolve_path(config["depth"]["engine"])
        if not engine_path.is_file():
            raise FileNotFoundError(f"Missing TensorRT depth engine: {engine_path}")
        self.torch = torch
        trt = load_tensorrt()
        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch cannot access CUDA GPU.")
        torch.cuda.set_device(0)
        self.logger = trt.Logger(trt.Logger.WARNING)
        if not trt.init_libnvinfer_plugins(self.logger, ""):
            raise RuntimeError("TensorRT plugin initialization failed.")
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if self.engine is None or self.engine.num_bindings != 2 or self.engine.has_implicit_batch_dimension:
            raise RuntimeError("Expected a compatible static TensorRT depth engine.")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("TensorRT execution context could not be created.")

        self.host = torch.empty(INPUT_SHAPE, dtype=torch.float32, pin_memory=True)
        self.source = torch.empty(INPUT_SHAPE, device="cuda", dtype=torch.float32)
        self.target = torch.empty(OUTPUT_SHAPE, device="cuda", dtype=torch.float32)
        self.host_target = torch.empty(OUTPUT_SHAPE, dtype=torch.float32, pin_memory=True)
        self.stream = torch.cuda.Stream()
        self.bindings = [0] * self.engine.num_bindings
        for name, tensor, is_input in (("image", self.source, True), ("depth_m", self.target, False)):
            index = self.engine.get_binding_index(name)
            if (
                index < 0
                or self.engine.binding_is_input(index) != is_input
                or self.engine.get_binding_dtype(index) != trt.float32
                or self.engine.get_binding_format(index) != trt.TensorFormat.LINEAR
                or tuple(self.engine.get_binding_shape(index)) != tuple(tensor.shape)
            ):
                raise RuntimeError(f"Unexpected binding for {name}.")
            self.bindings[index] = tensor.data_ptr()

    def prepare_image(self, image: np.ndarray) -> None:
        self.host.copy_(self.torch.from_numpy(preprocess_depth_image(image)))

    def infer_prepared(self) -> np.ndarray:
        """Run TensorRT inference and copy 480x640 raw metric depth map back to host RAM."""
        with self.torch.cuda.stream(self.stream):
            self.source.copy_(self.host, non_blocking=True)
            if not self.context.execute_async_v2(self.bindings, self.stream.cuda_stream):
                raise RuntimeError("TensorRT execution failed.")
            self.host_target.copy_(self.target, non_blocking=True)
        self.stream.synchronize()
        depth = self.host_target.numpy().reshape(480, 640).copy()
        if not np.all(np.isfinite(depth) & (depth > 0) & (depth <= 20.001)):
            raise RuntimeError("Engine produced invalid metric depth pixels.")
        np.minimum(depth, 20.0, out=depth)
        return depth
