"""Tạo bản depth ONNX cho TensorRT 8.4, giữ nguyên bản gốc."""

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper


def prepare_model(source: Path, destination: Path) -> None:
    """Tính sẵn Resize hằng và phân rã LayerNorm theo công thức ONNX."""
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}")
    model = onnx.load(source)
    constants = {tensor.name: tensor for tensor in model.graph.initializer}
    for node in model.graph.node:
        if node.op_type == "Constant":
            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            if "value" in attrs:
                constants[node.output[0]] = attrs["value"]

    nodes = []
    folded = 0
    normalized = 0
    for node in model.graph.node:
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if node.op_type == "Resize" and attrs.get("mode") == b"cubic":
            # Chỉ tính sẵn khi TẤT CẢ đầu vào có giá trị cố định, không phụ thuộc ảnh.
            names = [name for name in node.input if name]
            if any(name not in constants for name in names):
                raise ValueError("Cannot fold image-dependent cubic Resize.")
            output = helper.make_tensor_value_info(node.output[0], TensorProto.FLOAT, [None] * 4)
            graph = helper.make_graph(
                [node], "constant_cubic_resize", [], [output],
                initializer=[numpy_helper.from_array(numpy_helper.to_array(constants[name]), name=name)
                             for name in names],
            )
            submodel = helper.make_model(graph, opset_imports=list(model.opset_import))
            submodel.ir_version = model.ir_version
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            session = ort.InferenceSession(
                submodel.SerializeToString(), options, providers=["CPUExecutionProvider"]
            )
            value = session.run(None, {})[0]
            nodes.append(helper.make_node(
                "Constant", [], list(node.output), name=node.name + "_precomputed",
                value=numpy_helper.from_array(value),
            ))
            folded += 1
        elif node.op_type == "LayerNormalization":
            if (len(node.input) != 3 or len(node.output) != 1
                    or attrs.get("axis", -1) != -1 or attrs.get("stash_type", 1) != 1):
                raise ValueError("Only float32 last-axis LayerNorm with scale/bias is supported.")
            epsilon = attrs.get("epsilon", 1e-5)
            if not np.isfinite(epsilon) or epsilon <= 0:
                raise ValueError("Invalid LayerNorm epsilon.")
            prefix = node.name + "/trt84_norm/"
            x, scale, bias = node.input
            eps = prefix + "epsilon"
            nodes.append(helper.make_node(
                "Constant", [], [eps], name=eps,
                value=numpy_helper.from_array(np.array(epsilon, dtype=np.float32)),
            ))
            # y = ((x - mean(x)) / sqrt(mean((x - mean(x))^2) + eps)) * scale + bias.
            operations = [
                ("ReduceMean", [x], "mean", {"axes": [-1], "keepdims": 1}),
                ("Sub", [x, prefix + "mean"], "centered", {}),
                ("Mul", [prefix + "centered"] * 2, "squared", {}),
                ("ReduceMean", [prefix + "squared"], "variance", {"axes": [-1], "keepdims": 1}),
                ("Add", [prefix + "variance", eps], "variance_eps", {}),
                ("Sqrt", [prefix + "variance_eps"], "std", {}),
                ("Div", [prefix + "centered", prefix + "std"], "normalized", {}),
                ("Mul", [prefix + "normalized", scale], "scaled", {}),
                ("Add", [prefix + "scaled", bias], "output", {}),
            ]
            for op, inputs, name, attributes in operations:
                outputs = list(node.output) if name == "output" else [prefix + name]
                nodes.append(helper.make_node(op, inputs, outputs, name=prefix + name, **attributes))
            normalized += 1
        else:
            nodes.append(node)
    if folded != 1 or normalized != 28:
        raise ValueError(f"Unexpected graph: cubic Resize={folded}, LayerNorm={normalized}")
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    onnx.checker.check_model(model)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as file:
        file.write(model.SerializeToString())
    print(f"Saved {destination}; precomputed Resize={folded}, decomposed LayerNorm={normalized}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
                        default=Path("weights/depth_anything_v2_metric_hypersim_vits_640x480.onnx"))
    parser.add_argument("--output", type=Path,
                        default=Path("weights/depth_anything_v2_metric_hypersim_vits_trt84.onnx"))
    args = parser.parse_args()
    prepare_model(args.source, args.output)
