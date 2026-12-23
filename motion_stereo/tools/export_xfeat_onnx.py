"""Export the dense XFeat network for the Jetson TensorRT 8 parser."""
import sys
from pathlib import Path

import onnx
import torch

VENDOR = Path(__file__).resolve().parents[1] / "third_party"
sys.path.insert(0, str(VENDOR))
from xfeat.modules.model import XFeatModel


class ExportableXFeat(XFeatModel):
    def _unfold2d(self, x, ws=2):
        batch, channels, height, width = x.shape
        patches = x.reshape(batch, channels, height // ws, ws, width // ws, ws)
        return patches.permute(0, 1, 3, 5, 2, 4).reshape(
            batch, channels * ws ** 2, height // ws, width // ws
        )


if __name__ == "__main__":
    torch.set_num_threads(2)
    folder = VENDOR / "xfeat/weights"
    state = torch.load(folder / "xfeat.pt", map_location="cpu", weights_only=True)
    original = XFeatModel().eval()
    exported = ExportableXFeat().eval()
    original.load_state_dict(state)
    exported.load_state_dict(state)
    image = torch.rand(1, 3, 480, 640)
    with torch.no_grad():
        for reference, actual in zip(original(image), exported(image)):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        output = folder / "xfeat_640x480.onnx"
        torch.onnx.export(
            exported, image, str(output), opset_version=13, dynamo=False,
            input_names=["image"], output_names=["features", "keypoints", "reliability"],
        )
    onnx.checker.check_model(str(output))
    print(output)
