"""Efficiency: parameter count, checkpoint size, latency (Mac GPU / CPU, fp32 / fp16), ONNX and Core ML export.

  python src/export_models.py
Outputs: exports/*.onnx, exports/*.mlpackage, results/efficiency.json
Core ML outputs are compared numerically against PyTorch on real test images.
"""
from __future__ import annotations

import subprocess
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
        # Core ML (neuralnetwork backend: the mlprogram writer has no Python 3.15 build). Converted here,
        # then compiled and executed natively by src/coreml_bench.swift (Core ML python bindings can't load on 3.15).
        try:
            import coremltools as ct
            traced = torch.jit.trace(w, x1)
            ml = ct.convert(traced, inputs=[ct.TensorType(name="image", shape=(1, 1, IN_H, IN_W))],
                            convert_to="neuralnetwork")
            f = EXP / f"{name}.mlmodel"
            ml.save(str(f))
            rr = {"path": str(f.relative_to(ROOT)), "MB": f.stat().st_size / 1e6, "backend": "neuralnetwork"}
            xin = EXP / "_in.f32"
            xs[:8].numpy().astype(np.float32).tofile(xin)
            with torch.no_grad():
                ref = [t.numpy() for t in w(xs[:8])]
            for units in ("all", "gpu", "cpu"):
                o = subprocess.run(["swift", str(ROOT / "src" / "coreml_bench.swift"), str(f), str(xin),
                                    str(EXP / "_out.f32"), "30", units], capture_output=True, text=True, timeout=900)
                lat = [l for l in o.stdout.splitlines() if l.startswith("LATENCY_MS")]
                if not lat:
                    rr[f"swift_error_{units}"] = (o.stderr or o.stdout)[-300:]
                    continue
                rr[f"latency_ms_coreml_{units}_bs1"] = float(lat[0].split()[1])
                if units == "all":
                    got = np.fromfile(EXP / "_out.f32", dtype=np.float32)
                    sizes = [r_.size // 8 for r_ in ref]
                    # outputs are sorted by name in Swift; match tensors by element count
                    per_img = got.reshape(8, -1)
                    order = sorted(range(len(ref)), key=lambda k: sizes[k])
                    names_sizes = sorted(sizes)
                    errs, agree, off = [], [], 0
                    chunks = {}
                    # split each image's vector by the Swift name order: try every permutation of sizes
                    import itertools
                    for perm in itertools.permutations(range(len(ref))):
                        offs = np.cumsum([0] + [sizes[k] for k in perm])
                        cand = {k: per_img[:, offs[j]:offs[j + 1]].reshape(ref[k].shape) for j, k in enumerate(perm)}
                        e = max(float(np.abs(cand[k] - ref[k]).max()) for k in cand)
                        if not chunks or e < chunks["e"]:
                            chunks = {"e": e, "cand": cand}
                    rr["max_abs_diff_vs_torch"] = chunks["e"]
                    rr["argmax_agreement_vs_torch"] = float(np.mean([(chunks["cand"][k].argmax(1) == ref[k].argmax(1)).mean()
                                                                     for k in chunks["cand"]]))
            r["coreml"] = rr
        except Exception as e:
            r["coreml"] = {"error": repr(e)[:300]}
            traceback.print_exc()
        out[name] = r
        print(name, r)
    save_json(out, RESULTS / "efficiency.json")


if __name__ == "__main__":
    main()
