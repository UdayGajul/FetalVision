# Colab guide: fine-tuning the FetalVision vision-language model

This guide covers the only part of FetalVision that needs an NVIDIA GPU: QLoRA fine-tuning of
**Qwen3-VL-2B-Instruct** on the label-derived reports and question–answer pairs. Everything else
(text dataset, packaging, evaluation scripts, demo integration) has already run on the Mac.

Expected time: about **2–2.5 hours** of Colab T4 time (≈10 min setup, ≈85–100 min training,
≈30 min evaluation).

---

## 0. What you need

| Item | Where it is |
|---|---|
| `colab_package.zip` (≈125 MB) | project root: `FetalVision/colab_package.zip` |
| `colab_vlm_finetune.ipynb` | `FetalVision/notebooks/colab_vlm_finetune.ipynb` |
| A Google account with ≈2 GB free in Google Drive | – |

If you changed labels or splits, rebuild the package first (on the Mac):

```sh
python3 src/make_text_dataset.py
python3 src/make_colab_package.py
```

## 1. Upload to Google Drive

1. Open <https://drive.google.com>.
2. In **My Drive**, create a folder named exactly **`FetalVision`**.
3. Upload `colab_package.zip` into that folder, so the path is
   `My Drive/FetalVision/colab_package.zip`. You don't need to unzip it; the notebook does that.

## 2. Open the notebook in Colab

1. Go to <https://colab.research.google.com> → **File → Upload notebook** → choose
   `notebooks/colab_vlm_finetune.ipynb`.
2. **Runtime → Change runtime type → Hardware accelerator: T4 GPU** → Save.
   (The free tier T4 has 15 GB of usable memory; the notebook is sized for it.)

## 3. Run the cells (top to bottom)

You can use **Runtime → Run all**. The cells do the following:

| # | Cell | What happens | Time |
|---|---|---|---|
| 1 | GPU check, Drive, unzip | Checks for a T4, mounts Drive (**click "Connect to Google Drive" and allow access**), unzips the package to `/content` | 1–2 min |
| 2 | Install | Installs pinned `transformers 5.25.1`, `peft 0.22.0`, `accelerate 1.16.0`, `bitsandbytes 0.50.2`, `sacrebleu`, `rouge-score` | 1–2 min |
| 3 | Config | Settings: 6000 training samples, 110-minute time budget, checkpoint every 50 steps | – |
| 4 | Training subset | Builds a balanced subset of reports and QA types (fixed seed) | – |
| 5 | Load model | Downloads Qwen3-VL-2B (≈4 GB), loads it in 4-bit NF4 with fp16 compute, adds LoRA (r=16) | 2–4 min |
| 6 | Zero-shot baseline | Scores the untuned model on a small test subset for comparison | ≈3 min |
| 7 | **Train** | fp16 QLoRA; saves checkpoints to `My Drive/FetalVision/vlm_run/checkpoints/` every 50 steps | ≈85–100 min |
| 8 | Loss curve | Saves `vlm_training_loss.png` to Drive | – |
| 9 | **Evaluate on test** | QA exact-match per type, BLEU/ROUGE for reports; saves predictions every 25 samples | ≈25–35 min |
| 10 | Samples | Writes `sample_outputs.md` | – |
| 11 | **Export** | Zips the LoRA adapter to `My Drive/FetalVision/vlm_run/fetalvision_lora_adapter.zip` and starts a browser download | <1 min |

### If Colab disconnects or the session ends

Reconnect (choose the T4 again), then **Run all** again. Nothing is lost:

- cell 1 skips unzipping if the package is already there,
- cell 7 finds the newest `checkpoint-*` in Drive and **resumes from it**,
- cell 9 reloads `test_predictions.json` from Drive and only generates what's missing.

If cell 7 prints `NOT FINISHED`, the 110-minute budget ran out before the last step. Run all again
in a new session to finish. If your sessions are short, lower `MAX_TRAIN_SAMPLES` (e.g. 4000) in cell 3
before the first run.

### If you see `Loss became NaN/inf`

fp16 overflowed (rare). In cell 3 set `LR = 1e-4` and run again; training resumes from the last good
checkpoint.

### If you see CUDA out of memory

In cell 3 set `BATCH, GRAD_ACC = 2, 4` (same effective batch) and run again.

## 4. What to download

From `My Drive/FetalVision/vlm_run/`:

| File | Needed for |
|---|---|
| **`fetalvision_lora_adapter.zip`** | the demo (required) |
| `test_metrics.json` | RESULTS.md (VLM QA accuracy, BLEU, ROUGE); also inside the adapter zip |
| `baseline_zero_shot_metrics.json` | before/after comparison; also inside the adapter zip |
| `sample_outputs.md`, `vlm_training_loss.png` | slides / report (also inside the adapter zip) |

## 5. Where to put it on the Mac

```sh
cd "FetalVision"
mkdir -p models/vlm_adapter
unzip ~/Downloads/fetalvision_lora_adapter.zip -d models/vlm_adapter
ls models/vlm_adapter        # must show adapter_config.json and adapter_model.safetensors
python3 src/vlm/import_colab_results.py   # copies the Colab metrics into results/vlm_metrics.json + figure
python3 app/demo.py
```

The demo finds the adapter automatically. Under **Model status** it should say
`VLM adapter: models/vlm_adapter (loads on first use)`, and the checkbox
*"Text report from fine-tuned VLM"* is ticked. The first VLM report takes about 30–60 s, because the
2B base model loads from the Hugging Face cache (≈4.3 GB, downloaded on first use). Later reports take
about 10–20 s on an Apple-silicon Mac.

If there is no adapter, the demo works fully and uses the template-based report.

## 6. Technical summary (for the report)

- Base model: `Qwen/Qwen3-VL-2B-Instruct` (Apache-2.0). We picked it over Qwen3.5-2B because Unsloth's
  guide advises against 4-bit QLoRA on Qwen3.5, and over SmolVLM2-2.2B because Qwen3-VL has stronger
  small-model vision results and documented QLoRA use on 2B.
- QLoRA: 4-bit NF4 + double quantisation, compute dtype **fp16** (T4 has no bf16). LoRA r=16, α=32,
  dropout 0.05, applied to the language model's attention and MLP projections (17.4 M trainable
  parameters, 0.81%). Optimiser: paged AdamW 8-bit, LR 2e-4 cosine, effective batch 8, gradient checkpointing.
- Images are 448×320, giving 140 visual tokens per image. The loss is applied only to the answer tokens.
- Before release, the collator, label masking, generation, metrics, adapter save/reload and Trainer
  checkpoint resume were run on the Mac (`src/vlm/smoke_test_vlm.py`, `src/vlm/test_trainer_resume.py`).
  4-bit loading and fp16 mixed precision need CUDA, so they can only run on Colab.
