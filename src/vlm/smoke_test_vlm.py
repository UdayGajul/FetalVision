"""Local smoke test of the Colab VLM code path (no 4-bit: bitsandbytes needs CUDA).

Loads Qwen3-VL-2B on MPS/CPU, wraps it with the same LoRA config as the notebook, runs a few training
steps with the same Collator, saves an adapter, reloads it, and generates + scores a couple of answers.
It proves the collator/label-masking/generation/metrics/adapter-loading code runs; it is NOT a training run.

  python src/vlm/smoke_test_vlm.py --steps 3
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from vlm_utils import MODEL_ID, Collator, configure_processor, generate, score_predictions  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "data" / "fv" / "colab_build" / "fetalvision_vlm"
LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "work" / "smoke_adapter"))
    a = ap.parse_args()
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.bfloat16  # one 2B copy ~4.5 GB; fp32 would need 2x the RAM
    proc = configure_processor(AutoProcessor.from_pretrained(MODEL_ID))
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=dtype).to(dev)
    print(type(model).__name__)
    names = [n for n, _ in model.named_modules()]
    print("example module names:", [n for n in names if n.endswith("q_proj")][:2], [n for n in names if "visual" in n][:3])
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    train = json.load(open(PKG / "text" / "train.json"))
    random.seed(0)
    batch = random.sample(train, 2)
    col = Collator(proc, PKG)
    b = col(batch)
    print({k: tuple(v.shape) for k, v in b.items()})
    n_lab = (b["labels"] != -100).sum(1).tolist()
    print("supervised tokens per sample:", n_lab)
    print("decoded supervised span:", repr(proc.tokenizer.decode(b["labels"][0][b["labels"][0] != -100])))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    model.train()
    for s in range(a.steps):
        t = time.time()
        out = model(**{k: v.to(dev) for k, v in col(random.sample(train, 2)).items()})
        out.loss.backward()
        opt.step()
        opt.zero_grad()
        print(f"step {s} loss {out.loss.item():.4f} ({time.time() - t:.1f}s)")
    model.save_pretrained(a.out)
    print("adapter saved:", sorted(p.name for p in Path(a.out).iterdir()))
    base = model.unload()            # strip the LoRA layers -> plain base model (no second copy in RAM)
    m2 = PeftModel.from_pretrained(base, a.out).eval()
    test = json.load(open(PKG / "text" / "test.json"))
    preds = []
    for s in [x for x in test if x["type"] in ("plane", "csp_marked")][:2] + [x for x in test if x["type"] == "report"][:1]:
        t = time.time()
        p = generate(m2, proc, PKG / s["image"], s["question"], max_new_tokens=60 if s["type"] == "report" else 16)
        preds.append(s | {"prediction": p})
        print(f"[{s['type']}] {time.time() - t:.1f}s gold={s['answer'][:60]!r} pred={p[:80]!r}")
    print(json.dumps(score_predictions(preds), indent=1))
    print("SMOKE TEST OK")


if __name__ == "__main__":
    main()
