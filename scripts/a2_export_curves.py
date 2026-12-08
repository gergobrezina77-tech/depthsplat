"""Export the TensorBoard scalars of an A2 run as scalars.csv (tag, step, value) + one PNG per panel group.

Usage: poetry run python scripts/a2_export_curves.py <run_dir> <out_dir>
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# Figure name -> panels; each panel is (tag prefixes, log y). A prefix matches every tag starting with it.
FIGURES = {
    "train_psnr_loss": [(["train/psnr_masked"], False), (["loss/masked", "loss/train", "loss/val"], False)],
    "val_psnr": [(["val/psnr@"], False)],
    "val_vs_baselines": [(["val/psnr_full_minus_frozen", "val/psnr_minus_random@"], False)],
    "optim": [(["lr-AdamW"], False), (["train/grad_norm", "train/amp_scale"], True)],
    "refine_delta_abs": [(["refine/delta_abs/"], False)],
    "refine_opacity": [(["refine/opacity_mean"], False)],
    "refine_scale_ratio": [(["refine/scale_ratio/"], True)],
}

run, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
scalars = {}
for f in sorted((run / "tensorboard").glob("events.out.tfevents.*")):
    ea = EventAccumulator(str(f), size_guidance={"scalars": 0})
    ea.Reload()
    for tag in ea.Tags()["scalars"]:
        scalars.setdefault(tag, []).extend((e.step, e.value) for e in ea.Scalars(tag))
with (out / "scalars.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["tag", "step", "value"])
    for tag in sorted(scalars):
        w.writerows([tag, s, v] for s, v in scalars[tag])

for name, panels in FIGURES.items():
    fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 4), squeeze=False)
    for ax, (prefixes, log) in zip(axes[0], panels):
        tags = [t for p in prefixes for t in sorted(scalars) if t.startswith(p) and not t.endswith("-momentum")]
        for tag in dict.fromkeys(tags):
            steps, values = zip(*sorted(scalars[tag]))
            ax.plot(steps, values, label=tag)
        if log:
            ax.set_yscale("log")
        ax.set_xlabel("step")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=100)
    plt.close(fig)
print(f"{len(scalars)} tags -> {out}")
