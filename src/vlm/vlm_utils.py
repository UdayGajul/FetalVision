"""Helpers shared by the Colab fine-tuning notebook and the local FetalVision demo.

Model: Qwen/Qwen3-VL-2B-Instruct + LoRA adapter (QLoRA training on a T4).
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image

MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
IMG_SIZE = (448, 320)          # (W, H): multiple of 32 -> 14 x 10 = 140 visual tokens per image
SYSTEM = ("You describe fetal head ultrasound images using only what is visible and annotated. "
          "You never give a clinical interpretation.")
REPORT_PROMPT = "Write a structured report of the annotated anatomy in this fetal head ultrasound image."


def load_image(path_or_img) -> Image.Image:
    img = path_or_img if isinstance(path_or_img, Image.Image) else Image.open(path_or_img)
    return img.convert("RGB").resize(IMG_SIZE, Image.BICUBIC)


def messages(image, question, answer=None):
    m = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
         {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": question}]}]
    if answer is not None:
        m.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return m


def configure_processor(processor):
    """Keep the pre-resized 448x320 images at that resolution (140 visual tokens)."""
    ip = processor.image_processor
    n = IMG_SIZE[0] * IMG_SIZE[1]
    for attr, val in (("min_pixels", n), ("max_pixels", n)):
        if hasattr(ip, attr):
            setattr(ip, attr, val)
    if isinstance(getattr(ip, "size", None), dict):
        ip.size = {"shortest_edge": n, "longest_edge": n}
    processor.tokenizer.padding_side = "right"
    return processor


class Collator:
    """Tokenises (image, question, answer); loss only on the assistant answer tokens."""

    def __init__(self, processor, image_root):
        self.p = processor
        self.root = Path(image_root)

    def _encode(self, msgs, add_generation_prompt):
        return self.p.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt",
                                          add_generation_prompt=add_generation_prompt)

    def __call__(self, batch):
        feats = []
        for s in batch:
            img = load_image(self.root / s["image"])
            full = self._encode(messages(img, s["question"], s["answer"]), False)
            prompt_len = self._encode(messages(img, s["question"]), True)["input_ids"].shape[1]
            labels = full["input_ids"].clone()
            labels[:, :prompt_len] = -100
            full["labels"] = labels
            feats.append(full)
        L = max(f["input_ids"].shape[1] for f in feats)
        pad_val = {"input_ids": self.p.tokenizer.pad_token_id, "labels": -100}
        out = {}
        for key in feats[0].keys():
            v0 = feats[0][key]
            if torch.is_tensor(v0) and v0.dim() == 2 and v0.shape[1] == feats[0]["input_ids"].shape[1]:
                # per-token fields (input_ids, attention_mask, labels, mm_token_type_ids, ...): right-pad
                rows = []
                for f in feats:
                    n = L - f[key].shape[1]
                    rows.append(torch.cat([f[key][0], torch.full((n,), pad_val.get(key, 0), dtype=f[key].dtype)]))
                out[key] = torch.stack(rows)
            elif torch.is_tensor(v0):
                out[key] = torch.cat([f[key] for f in feats])     # pixel_values, image_grid_thw
        return out


@torch.no_grad()
def generate(model, processor, image, question, max_new_tokens=48):
    img = load_image(image)
    inputs = processor.apply_chat_template(messages(img, question), tokenize=True, return_dict=True,
                                           return_tensors="pt", add_generation_prompt=True).to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
    return processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


# ------------------------------------------------------------------ metrics
def norm(s: str) -> str:
    s = s.lower().strip().rstrip(".")
    s = re.sub(r"\s+", " ", s)
    return s


def _structs(s):
    s = norm(s)
    return frozenset(k for k, pat in (("brain", r"brain|head"), ("csp", r"csp|septi"), ("lv", r"\blv\b|ventric")) if re.search(pat, s))


def qa_correct(qtype, pred, gold) -> bool:
    p, g = norm(pred), norm(gold)
    if qtype == "structures":
        return _structs(p) == _structs(g)
    if qtype == "plane":
        key = lambda s: next((k for k in ("thalamic", "cerebell", "ventric") if k in s), s)
        return key(p) == key(g)
    if qtype in ("csp_marked", "lv_marked"):
        return p.split()[0].strip(",.") == g if p else False
    return p == g


def parse_mm(s):
    m = re.search(r"(\d+(?:\.\d+)?)\s*mm", s)
    return float(m.group(1)) if m else None


def score_predictions(preds):
    """preds: list of {type, question, answer, prediction}. Returns QA accuracy by type and report BLEU/ROUGE-L."""
    by = defaultdict(list)
    hc_err = []
    for p in preds:
        if p["type"] == "report":
            continue
        by[p["type"]].append(qa_correct(p["type"], p["prediction"], p["answer"]))
        if p["type"] == "head_circumference":
            a, b = parse_mm(p["prediction"]), parse_mm(p["answer"])
            if a is not None and b is not None:
                hc_err.append(abs(a - b))
    res = {"qa_exact_match_by_type": {k: sum(v) / len(v) for k, v in by.items()},
           "qa_counts": {k: len(v) for k, v in by.items()}}
    allqa = [x for v in by.values() for x in v]
    res["qa_exact_match_overall"] = sum(allqa) / max(len(allqa), 1)
    if hc_err:
        res["head_circumference_abs_error_mm_mean"] = sum(hc_err) / len(hc_err)
    reps = [p for p in preds if p["type"] == "report"]
    if reps:
        import sacrebleu
        from rouge_score import rouge_scorer
        res["report_bleu"] = sacrebleu.corpus_bleu([p["prediction"] for p in reps], [[p["answer"] for p in reps]]).score
        sc = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
        r = [sc.score(p["answer"], p["prediction"]) for p in reps]
        res["report_rouge1_f"] = sum(x["rouge1"].fmeasure for x in r) / len(r)
        res["report_rougeL_f"] = sum(x["rougeL"].fmeasure for x in r) / len(r)
        res["n_reports"] = len(reps)
    return res


def load_json(p):
    with open(p) as f:
        return json.load(f)
