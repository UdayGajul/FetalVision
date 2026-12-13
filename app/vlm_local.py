"""Optional local VLM: Qwen3-VL-2B + the LoRA adapter trained on Colab (models/vlm_adapter/).

If no adapter is present (or loading fails) the demo falls back to the template report.
"""
from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "vlm"))
ADAPTER_ROOT = ROOT / "models" / "vlm_adapter"


def find_adapter(root: Path = ADAPTER_ROOT):
    if not root.exists():
        return None
    for cfg in sorted(root.rglob("adapter_config.json")):
        if (cfg.parent / "adapter_model.safetensors").exists() or (cfg.parent / "adapter_model.bin").exists():
            return cfg.parent
    return None


class LocalVLM:
    def __init__(self):
        self.adapter = find_adapter()
        self.model = None
        self.processor = None
        self.error = None
        self._lock = threading.Lock()

    @property
    def available(self):
        return self.adapter is not None

    def status(self):
        if not self.available:
            return "VLM adapter: not found in models/vlm_adapter/ -> template reports (see the README, VLM on Colab section)"
        if self.error:
            return f"VLM adapter found but failed to load ({self.error}) -> template reports"
        return f"VLM adapter: {self.adapter.relative_to(ROOT)} ({'loaded' if self.model else 'loads on first use'})"

    def load(self):
        with self._lock:
            if self.model is not None or self.error or not self.available:
                return self.model is not None
            try:
                import torch
                from peft import PeftModel
                from transformers import AutoModelForImageTextToText, AutoProcessor
                from vlm_utils import MODEL_ID, configure_processor
                base_id = json.load(open(self.adapter / "adapter_config.json")).get("base_model_name_or_path") or MODEL_ID
                dev = "mps" if torch.backends.mps.is_available() else "cpu"
                dtype = torch.bfloat16 if dev == "mps" else torch.float32
                self.processor = configure_processor(AutoProcessor.from_pretrained(base_id))
                base = AutoModelForImageTextToText.from_pretrained(base_id, dtype=dtype).to(dev)
                self.model = PeftModel.from_pretrained(base, str(self.adapter)).eval()
                return True
            except Exception as e:  # keep the demo usable
                self.error = repr(e)[:200]
                return False

    def report(self, image, question=None):
        from vlm_utils import REPORT_PROMPT, generate
        if not self.load():
            return None
        return generate(self.model, self.processor, image, question or REPORT_PROMPT, max_new_tokens=220)

    def answer(self, image, question):
        if not self.load():
            return None
        from vlm_utils import generate
        return generate(self.model, self.processor, image, question, max_new_tokens=48)
