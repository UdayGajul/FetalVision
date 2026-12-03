"""Efficiency: parameter count, checkpoint size, latency (Mac GPU / CPU, fp32 / fp16), ONNX and Core ML export.

  python src/export_models.py
Outputs: exports/*.onnx, exports/*.mlpackage, results/efficiency.json
Core ML outputs are compared numerically against PyTorch on real test images.
"""
from __future__ import annotations

import time
import traceback

import numpy as np
import torch

from common import IN_H, IN_W, MODELS, RESULTS, ROOT, save_json
from models import build_from_ckpt, count_params
from train_lib import Data

EXP = ROOT / "exports"


class Wrap(torch.nn.Module):
    """Plain-tensor outputs for export: (plane_logits?, seg_logits?, presence_logits?)."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        o = self.m(x)
        return tuple(o[k] for k in ("cls", "seg", "pres") if k in o)


def bench(fn, n=30, sync=None):
    for _ in range(5):
        fn()
    if sync:
        sync()
    t = time.time()
    for _ in range(n):
        fn()
    if sync:
        sync()
    return (time.time() - t) / n * 1000


def main():
    EXP.mkdir(exist_ok=True)
    data = Data()
    te = data.idx("test")[:32]
    xs = torch.from_numpy(data.images[te]).float().div(255).unsqueeze(1)
    out = {}
    for name in ("plane_cls", "seg_unet", "multitask"):
        p = MODELS / f"{name}.pt"
        if not p.exists():
            continue
        m, _ = build_from_ckpt(p)
        w = Wrap(m).eval()
        r = {"params_M": count_params(m) / 1e6, "checkpoint_MB": p.stat().st_size / 1e6}
        x1 = xs[:1]
        with torch.no_grad():
            r["latency_ms_cpu_fp32_bs1"] = bench(lambda: w(x1), 10)
            if torch.backends.mps.is_available():
                wm = Wrap(build_from_ckpt(p)[0]).to("mps").eval()
                xm = x1.to("mps")
                r["latency_ms_mps_fp32_bs1"] = bench(lambda: wm(xm), 30, torch.mps.synchronize)
                wh = Wrap(build_from_ckpt(p)[0]).to("mps").half().eval()
                xh = xm.half()
                r["latency_ms_mps_fp16_bs1"] = bench(lambda: wh(xh), 30, torch.mps.synchronize)
                xb = xs.to("mps")
                r["throughput_img_s_mps_fp32_bs32"] = 32 / (bench(lambda: wm(xb), 5, torch.mps.synchronize) / 1000)
        # ONNX
        try:
            f = EXP / f"{name}.onnx"
            torch.onnx.export(w, x1, str(f), input_names=["image"], dynamo=False, opset_version=17,
                              output_names=[n for t, n in (("cls", "plane_logits"), ("seg", "seg_logits"),
                                                           ("pres", "presence_logits")) if t in m.tasks],
                              dynamic_axes={"image": {0: "batch"}})
            import onnx
            onnx.checker.check_model(onnx.load(str(f)))
            r["onnx"] = {"path": str(f.relative_to(ROOT)), "MB": f.stat().st_size / 1e6, "checker": "passed"}
        except Exception as e:
            r["onnx"] = {"error": repr(e)[:300]}
            traceback.print_exc()
        # Core ML
        try:
            import coremltools as ct
            traced = torch.jit.trace(w, x1)
            ml = ct.convert(traced, inputs=[ct.TensorType(name="image", shape=(1, 1, IN_H, IN_W))],
                            convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                            minimum_deployment_target=ct.target.macOS13)
            f = EXP / f"{name}.mlpackage"
            ml.save(str(f))
            size = sum(q.stat().st_size for q in f.rglob("*") if q.is_file()) / 1e6
            rr = {"path": str(f.relative_to(ROOT)), "MB": size}
            try:
                inp = {"image": x1.numpy()}
                o = ml.predict(inp)
                rr["latency_ms_coreml_bs1(all compute units)"] = bench(lambda: ml.predict(inp), 30)
                with torch.no_grad():
                    ref = w(x1)
                keys = list(o.keys())
                errs, agree = [], []
                for i in range(8):
                    xi = {"image": xs[i:i + 1].numpy()}
                    oi = ml.predict(xi)
                    with torch.no_grad():
                        ri = w(xs[i:i + 1])
                    for k, t in zip(sorted(keys, key=lambda k: np.asarray(o[k]).size), sorted(ri, key=lambda t: t.numel())):
                        a = np.asarray(oi[k]).reshape(t.shape)
                        errs.append(float(np.abs(a - t.numpy()).max()))
                        agree.append(float((a.argmax(1) == t.numpy().argmax(1)).mean()))
                rr["max_abs_diff_vs_torch"] = max(errs)
                rr["argmax_agreement_vs_torch"] = float(np.mean(agree))
            except Exception as e:
                rr["predict_error"] = repr(e)[:300]
            r["coreml"] = rr
        except Exception as e:
            r["coreml"] = {"error": repr(e)[:300]}
            traceback.print_exc()
        out[name] = r
        print(name, r)
    save_json(out, RESULTS / "efficiency.json")


if __name__ == "__main__":
    main()
