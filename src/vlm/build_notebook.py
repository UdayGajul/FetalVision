"""Writes notebooks/colab_vlm_finetune.ipynb (run: python src/vlm/build_notebook.py)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(keepends=True)})


md("""
# FetalVision - QLoRA fine-tuning of a vision-language model (Colab, T4 16 GB)

**Model:** `Qwen/Qwen3-VL-2B-Instruct` (2B params, Apache-2.0) + 4-bit NF4 QLoRA, **fp16** compute (T4 has no bf16).
**Data:** `colab_package.zip` made by `python src/make_colab_package.py` - images + label-derived QA pairs and template
reports, with the same patient-grouped train/val/test split as the rest of FetalVision.

Run the cells top to bottom (`Runtime > Run all` works). If Colab disconnects, reconnect and run everything again:
the training cell resumes from the last checkpoint saved in Google Drive, and the evaluation cell resumes from
its saved predictions.

Everything persistent goes to `MyDrive/FetalVision/vlm_run/`.
""")

md("## 1. GPU check, Google Drive, unzip the package")
code("""
import subprocess, os, sys, time, json, glob, shutil, zipfile
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
print("GPU:", gpu or "NONE")
assert gpu, "No GPU. Runtime > Change runtime type > T4 GPU, then run again."
if "T4" not in gpu:
    print("WARNING: this notebook is sized for a T4 (16 GB). Other GPUs work but settings were tuned for T4.")

from google.colab import drive
drive.mount("/content/drive")

DRIVE_DIR = "/content/drive/MyDrive/FetalVision"          # upload colab_package.zip here
PKG_ZIP   = f"{DRIVE_DIR}/colab_package.zip"
RUN_DIR   = f"{DRIVE_DIR}/vlm_run"                       # checkpoints, metrics, adapter (persist across sessions)
WORK      = "/content/fetalvision_vlm"
os.makedirs(RUN_DIR, exist_ok=True)
assert os.path.exists(PKG_ZIP), f"Upload colab_package.zip to {DRIVE_DIR} first (see the README, VLM on Colab section)."
if not os.path.exists(f"{WORK}/MANIFEST.json"):
    t = time.time()
    with zipfile.ZipFile(PKG_ZIP) as z:
        z.extractall("/content")
    print(f"unzipped in {time.time()-t:.0f}s")
print(open(f"{WORK}/MANIFEST.json").read())
""")

md("""
## 2. Install pinned packages
Versions are the current stable releases (Dec 2026) whose API this notebook uses: `transformers` 5.25.1 has
Qwen3-VL and the `mm_token_type_ids` input; `bitsandbytes` 0.50.2 provides 4-bit NF4 on T4 (sm_75).
Colab's preinstalled CUDA build of PyTorch is kept as it is.
""")
code("""
!pip -q install "transformers==5.25.1" "peft==0.22.0" "accelerate==1.16.0" "bitsandbytes==0.50.2" \\
                "sacrebleu==2.6.0" "rouge-score==0.1.2"
import torch, transformers, peft, bitsandbytes, accelerate
print("torch", torch.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__,
      "| bitsandbytes", bitsandbytes.__version__, "| accelerate", accelerate.__version__)
print("bf16 supported:", torch.cuda.is_bf16_supported(including_emulation=False), "-> using fp16")
""")

md("## 3. Configuration")
code("""
sys.path.insert(0, WORK)
import importlib, vlm_utils; importlib.reload(vlm_utils)
from vlm_utils import MODEL_ID, Collator, configure_processor, generate, score_predictions, load_json

SEED               = 2026
MAX_TRAIN_SAMPLES  = 6000    # ~1.5 h on a T4 (1 epoch over this subset); lower it if your session is short
TIME_BUDGET_MIN    = 110     # training stops cleanly (and saves) after this many minutes in one session
BATCH, GRAD_ACC    = 4, 2    # effective batch 8
LR                 = 2e-4
SAVE_STEPS         = 50      # checkpoint to Drive every 50 optimizer steps (~6-8 min)
LORA_R, LORA_ALPHA = 16, 32
LORA_TARGETS = r".*language_model.*\\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
N_EVAL_QA_PER_TYPE = 80      # test-set QA samples per question type (7 types -> ~560)
N_EVAL_REPORTS     = 100     # test-set reports for BLEU / ROUGE
CKPT_DIR    = f"{RUN_DIR}/checkpoints"
ADAPTER_DIR = f"{RUN_DIR}/fetalvision_lora_adapter"
""")

md("## 4. Training subset (balanced over task types, fixed seed)")
code("""
import random
from collections import defaultdict, Counter
train_all = load_json(f"{WORK}/text/train.json")
by_type = defaultdict(list)
for s in train_all: by_type[s["type"]].append(s)
rng = random.Random(SEED)
quota = {"report": int(MAX_TRAIN_SAMPLES * 0.30)}
rest = [t for t in by_type if t != "report"]
for t in rest: quota[t] = (MAX_TRAIN_SAMPLES - quota["report"]) // len(rest)
train = []
for t, items in by_type.items():
    items = items[:]; rng.shuffle(items); train += items[:quota[t]]
rng.shuffle(train)
print(len(train), Counter(s["type"] for s in train))
""")

md("## 5. Load Qwen3-VL-2B in 4-bit (NF4, fp16 compute) and add LoRA")
code("""
from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
torch.manual_seed(SEED)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.float16)
processor = configure_processor(AutoProcessor.from_pretrained(MODEL_ID))
model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, quantization_config=bnb, dtype=torch.float16,
                                                    device_map={"": 0}, attn_implementation="sdpa")
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                        gradient_checkpointing_kwargs={"use_reentrant": False})
model = get_peft_model(model, LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.05,
                                         target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
for n, p in model.named_parameters():          # LoRA weights in fp32 so the fp16 GradScaler can unscale them
    if p.requires_grad: p.data = p.data.float()
model.print_trainable_parameters()
print(f"GPU memory after load: {torch.cuda.memory_allocated()/1e9:.2f} GB")
""")

md("""
## 6. (Optional, ~3 min) zero-shot baseline before fine-tuning
Scores the *base* model on a small test subset so you can show what fine-tuning adds.
""")
code("""
RUN_BASELINE = True
test_all = load_json(f"{WORK}/text/test.json")
def eval_subset(per_type, n_reports, seed=SEED):
    r = random.Random(seed); bt = defaultdict(list)
    for s in test_all: bt[s["type"]].append(s)
    out = []
    for t, items in sorted(bt.items()):
        items = items[:]; r.shuffle(items); out += items[:(n_reports if t == "report" else per_type)]
    return out
base_file = f"{RUN_DIR}/baseline_zero_shot_predictions.json"
if RUN_BASELINE and not os.path.exists(base_file):
    model.eval(); preds = []
    with model.disable_adapter():
        for s in eval_subset(10, 5, seed=1):
            p = generate(model, processor, f"{WORK}/{s['image']}", s["question"], 200 if s["type"] == "report" else 24)
            preds.append(s | {"prediction": p})
    json.dump(preds, open(base_file, "w"), indent=1)
if os.path.exists(base_file):
    base_metrics = score_predictions(json.load(open(base_file)))
    json.dump(base_metrics, open(f"{RUN_DIR}/baseline_zero_shot_metrics.json", "w"), indent=1)
    print(json.dumps(base_metrics, indent=1))
""")

md("""
## 7. Train (fp16 QLoRA) - checkpoints to Drive every `SAVE_STEPS`, resumes automatically
If the session dies, reconnect and **run all cells again**: the newest `checkpoint-*` in Drive is picked up.
""")
code("""
from transformers import Trainer, TrainingArguments, TrainerCallback
from transformers.trainer_utils import get_last_checkpoint

class TimeBudget(TrainerCallback):
    def __init__(self, minutes): self.t0, self.limit = time.time(), minutes * 60
    def on_step_end(self, args, state, control, **kw):
        if time.time() - self.t0 > self.limit:
            print(f"time budget reached at step {state.global_step}: saving and stopping")
            control.should_save = True; control.should_training_stop = True
        return control

class NaNGuard(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kw):
        if logs and "loss" in logs and (logs["loss"] != logs["loss"] or logs["loss"] > 1e4):
            print("Loss became NaN/inf (fp16 overflow). Lower LR to 1e-4 and re-run; training resumes from the last checkpoint.")
            control.should_training_stop = True
        return control

steps_total = (len(train) + BATCH * GRAD_ACC - 1) // (BATCH * GRAD_ACC)
args = TrainingArguments(
    output_dir=CKPT_DIR, per_device_train_batch_size=BATCH, gradient_accumulation_steps=GRAD_ACC,
    num_train_epochs=1, max_steps=steps_total, learning_rate=LR, lr_scheduler_type="cosine", warmup_steps=30,
    weight_decay=0.0, fp16=True, bf16=False, optim="paged_adamw_8bit", max_grad_norm=1.0,
    logging_steps=10, save_strategy="steps", save_steps=SAVE_STEPS, save_total_limit=3,
    gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
    remove_unused_columns=False, dataloader_num_workers=2, report_to="none", seed=SEED)
trainer = Trainer(model=model, args=args, train_dataset=train, data_collator=Collator(processor, WORK),
                  callbacks=[TimeBudget(TIME_BUDGET_MIN), NaNGuard()])
last = get_last_checkpoint(CKPT_DIR) if os.path.isdir(CKPT_DIR) else None
print("optimizer steps:", steps_total, "| resuming from:", last)
t0 = time.time()
trainer.train(resume_from_checkpoint=last)
print(f"session training time {(time.time()-t0)/60:.1f} min, global step {trainer.state.global_step}/{steps_total}")
json.dump(trainer.state.log_history, open(f"{RUN_DIR}/train_log_history.json", "w"), indent=1)
model.save_pretrained(ADAPTER_DIR); processor.save_pretrained(ADAPTER_DIR)
print("adapter saved to", ADAPTER_DIR)
if trainer.state.global_step < steps_total:
    print("NOT FINISHED: reconnect / start a new session and run all cells again to continue.")
""")

md("## 8. Training loss curve")
code("""
import matplotlib.pyplot as plt
h = [x for x in json.load(open(f"{RUN_DIR}/train_log_history.json")) if "loss" in x]
plt.figure(figsize=(6,3.5)); plt.plot([x["step"] for x in h], [x["loss"] for x in h])
plt.xlabel("optimizer step"); plt.ylabel("training loss"); plt.title("Qwen3-VL-2B QLoRA"); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{RUN_DIR}/vlm_training_loss.png", dpi=150); plt.show()
""")

md("""
## 9. Evaluate on the held-out TEST split
QA exact-match accuracy per question type, BLEU + ROUGE for reports. Predictions are written to Drive every
25 samples, so an interrupted evaluation resumes where it stopped.
""")
code("""
model.eval()
pred_file = f"{RUN_DIR}/test_predictions.json"
subset = eval_subset(N_EVAL_QA_PER_TYPE, N_EVAL_REPORTS)
done = json.load(open(pred_file)) if os.path.exists(pred_file) else []
seen = {(d["id"], d["type"], d["question"]) for d in done}
t0 = time.time()
for i, s in enumerate(subset):
    if (s["id"], s["type"], s["question"]) in seen: continue
    p = generate(model, processor, f"{WORK}/{s['image']}", s["question"], 200 if s["type"] == "report" else 24)
    done.append(s | {"prediction": p})
    if len(done) % 25 == 0:
        json.dump(done, open(pred_file, "w"), indent=1)
        print(f"{len(done)}/{len(subset)} ({(time.time()-t0)/60:.1f} min)")
json.dump(done, open(pred_file, "w"), indent=1)
metrics = score_predictions(done)
metrics.update({"model": MODEL_ID, "method": "QLoRA 4-bit NF4, fp16, r=16", "train_samples": len(train),
                "global_step": trainer.state.global_step, "eval_samples": len(done)})
json.dump(metrics, open(f"{RUN_DIR}/test_metrics.json", "w"), indent=1)
print(json.dumps(metrics, indent=1))
""")

md("## 10. Sample outputs")
code("""
samples = [d for d in done if d["type"] == "report"][:3] + [d for d in done if d["type"] != "report"][:12]
with open(f"{RUN_DIR}/sample_outputs.md", "w") as f:
    for d in samples:
        f.write(f"### {d['id']} [{d['type']}]\\n**Q:** {d['question']}\\n\\n**Gold:** {d['answer']}\\n\\n**Model:** {d['prediction']}\\n\\n")
print(open(f"{RUN_DIR}/sample_outputs.md").read()[:4000])
""")

md("""
## 11. Export the LoRA adapter (download it and put it in the project)
Creates `fetalvision_lora_adapter.zip` in Drive (and offers a browser download). Unzip it into
`FetalVision/models/vlm_adapter/` on the Mac - see the README, VLM on Colab section.
""")
code("""
out_zip = f"{RUN_DIR}/fetalvision_lora_adapter.zip"
for extra in ("test_metrics.json", "test_predictions.json", "sample_outputs.md", "train_log_history.json",
              "baseline_zero_shot_metrics.json", "vlm_training_loss.png"):
    if os.path.exists(f"{RUN_DIR}/{extra}"): shutil.copy(f"{RUN_DIR}/{extra}", ADAPTER_DIR)
shutil.make_archive(out_zip[:-4], "zip", ADAPTER_DIR)
print("adapter zip:", out_zip, f"{os.path.getsize(out_zip)/1e6:.1f} MB")
print(sorted(os.listdir(ADAPTER_DIR)))
try:
    from google.colab import files; files.download(out_zip)
except Exception as e:
    print("Browser download not available; get it from Google Drive:", out_zip)
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = ROOT / "notebooks" / "colab_vlm_finetune.ipynb"
out.parent.mkdir(exist_ok=True)
json.dump(nb, open(out, "w"), indent=1)
print("wrote", out, len(cells), "cells")
