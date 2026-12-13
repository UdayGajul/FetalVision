"""Local check of the notebook's Trainer setup: TrainingArguments, checkpoint saving, and resume-from-checkpoint.
Same arguments as notebook cell 7 except: no 4-bit / fp16 / paged 8-bit optimiser (they need CUDA).

  python src/vlm/test_trainer_resume.py
"""
import json
import random
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from vlm_utils import MODEL_ID, Collator, configure_processor  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "data" / "fv" / "colab_build" / "fetalvision_vlm"
OUT = ROOT / "work" / "trainer_test"


def main():
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor, Trainer, TrainingArguments
    from transformers.trainer_utils import get_last_checkpoint
    if OUT.exists():
        shutil.rmtree(OUT)
    proc = configure_processor(AutoProcessor.from_pretrained(MODEL_ID))
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to("mps")
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"))
    for n, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
    train = random.Random(0).sample(json.load(open(PKG / "text" / "train.json")), 16)

    def make(max_steps):
        args = TrainingArguments(output_dir=str(OUT), per_device_train_batch_size=1, gradient_accumulation_steps=2,
                                 num_train_epochs=1, max_steps=max_steps, learning_rate=2e-4, lr_scheduler_type="cosine",
                                 warmup_steps=1, logging_steps=1, save_strategy="steps", save_steps=1, save_total_limit=3,
                                 gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
                                 remove_unused_columns=False, dataloader_num_workers=0, report_to="none", seed=2026,
                                 max_grad_norm=1.0, weight_decay=0.0)
        return Trainer(model=model, args=args, train_dataset=train, data_collator=Collator(proc, PKG))
    t = make(2)
    t.train()
    last = get_last_checkpoint(str(OUT))
    print("checkpoint after 2 steps:", last, sorted(p.name for p in Path(last).iterdir()))
    t2 = make(3)
    t2.train(resume_from_checkpoint=last)
    print("resumed; final global_step =", t2.state.global_step, [x.get("loss") for x in t2.state.log_history if "loss" in x])
    assert t2.state.global_step == 3
    print("TRAINER RESUME OK")


if __name__ == "__main__":
    main()
