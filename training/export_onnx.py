"""Export a checkpoint to ONNX for onnxruntime / onnxruntime-web, and verify it.

    python -m training.export_onnx runs/main/last.pt web/model/model.onnx

ONNX graph:  input  "planes" float32 (N, 20, 8, 8)
             output "policy" float32 (N, 4672)  raw logits (mask illegal moves, then softmax)
             output "wdl"    float32 (N, 3)     probabilities (win, draw, loss) for side to move
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from engine.model import build_model


class ExportWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, planes):
        policy, wdl = self.model(planes)
        return policy, torch.softmax(wdl, dim=1)


def load_checkpoint(path: str, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ck["config"])
    model.load_state_dict(ck["model"])
    return model.eval(), ck


def export(ckpt: str, out: str, opset: int = 17, verify: bool = True):
    model, ck = load_checkpoint(ckpt)
    wrapper = ExportWrapper(model).eval()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    dummy = torch.randn(1, 20, 8, 8)
    torch.onnx.export(wrapper, (dummy,), out, input_names=["planes"], output_names=["policy", "wdl"],
                      dynamic_axes={"planes": {0: "batch"}, "policy": {0: "batch"}, "wdl": {0: "batch"}},
                      opset_version=opset, dynamo=False)
    meta = dict(config=ck["config"], step=ck.get("step"), source=os.path.basename(ckpt),
                val=ck.get("val"), input="planes", outputs=["policy", "wdl"])
    with open(os.path.splitext(out)[0] + ".json", "w") as f:
        json.dump(meta, f, indent=2)
    size = os.path.getsize(out)
    print(f"exported {ckpt} -> {out} ({size / 1e6:.2f} MB)")
    if verify:
        import onnxruntime as ort
        sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
        x = torch.randn(16, 20, 8, 8)
        with torch.no_grad():
            tp, tv = wrapper(x)
        op, ov = sess.run(None, {"planes": x.numpy()})
        dp, dv = np.abs(op - tp.numpy()).max(), np.abs(ov - tv.numpy()).max()
        print(f"verify vs PyTorch: max |diff| policy {dp:.2e}, wdl {dv:.2e}")
        assert dp < 1e-3 and dv < 1e-4, "ONNX output differs from PyTorch"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("out", nargs="?", default="web/model/model.onnx")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()
    export(args.checkpoint, args.out, args.opset)


if __name__ == "__main__":
    main()
