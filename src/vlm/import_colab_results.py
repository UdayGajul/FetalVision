"""After the Colab run: copy VLM metrics from models/vlm_adapter/ into results/ and plot base vs fine-tuned vs pipeline.

  python src/vlm/import_colab_results.py
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import plot_style  # noqa: E402,F401
import matplotlib.pyplot as plt  # noqa: E402
from plot_style import SERIES, TEXT2  # noqa: E402

AD = ROOT / "models" / "vlm_adapter"
RES = ROOT / "results"


def find(name):
    hits = sorted(AD.rglob(name)) if AD.exists() else []
    return hits[0] if hits else None


def main():
    ft, base = find("test_metrics.json"), find("baseline_zero_shot_metrics.json")
    if not ft:
        print("No test_metrics.json under models/vlm_adapter/ - run the Colab notebook first (the README, VLM on Colab section).")
        return
    out = {"fine_tuned": json.load(open(ft))}
    if base:
        out["zero_shot_base"] = json.load(open(base))
    pipe = RES / "vlm_pipeline_baseline.json"
    if pipe.exists():
        out["cv_pipeline_template"] = json.load(open(pipe))
    json.dump(out, open(RES / "vlm_metrics.json", "w"), indent=2)
    for extra in ("sample_outputs.md", "vlm_training_loss.png"):
        p = find(extra)
        if p:
            shutil.copy(p, RES / ("figures/" if extra.endswith(".png") else "") / extra)
    types = sorted(out["fine_tuned"]["qa_exact_match_by_type"])
    fig, ax = plt.subplots(figsize=(9, 3.8))
    series = [(k, lab) for k, lab in (("zero_shot_base", "Qwen3-VL-2B zero-shot"), ("fine_tuned", "Qwen3-VL-2B + QLoRA (ours)"),
                                      ("cv_pipeline_template", "CV pipeline -> template")) if k in out]
    w = 0.8 / len(series)
    for j, ((k, lab), c) in enumerate(zip(series, SERIES)):
        v = [out[k]["qa_exact_match_by_type"].get(t, 0) for t in types]
        ax.bar([i + (j - (len(series) - 1) / 2) * w for i in range(len(types))], v, w * 0.92, color=c, label=lab)
    ax.set_xticks(range(len(types)), [t.replace("_", "\n") for t in types], fontsize=8)
    ax.set_ylabel("Exact-match accuracy (test)")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.set_title("Visual question answering by question type")
    fig.savefig(RES / "figures" / "vlm_qa_by_type.png")
    print(json.dumps({k: {kk: v.get(kk) for kk in ("qa_exact_match_overall", "report_bleu", "report_rougeL_f")} for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
