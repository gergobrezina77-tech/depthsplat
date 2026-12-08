"""One 3x3 grid per scene from src/approach2/dump_renders.py dumps: rows = k, columns = refine head vs. frozen cuts.

Usage: poetry run python -m scripts.a2_grid_3x3 <dump_dir> <out_dir> <prefix> <view> <scene> [<scene>...]
Writes <out_dir>/<i>/<prefix>_s<NN>_<scene[:8]>_t<view>.png (i = 1, 2, ...) plus the GT view as <same>_gt.png;
PSNR per cell is for that view.
"""
import sys
from pathlib import Path

import torch

from src.evaluation.metrics import compute_psnr
from src.misc.image_io import save_image
from src.visualization.annotation import add_label, draw_label
from src.visualization.layout import add_border, hcat, vcat

BUDGETS = [0.1, 0.5, 1.0]
COLUMNS = [
    ("refine head", "refine"),
    ("frozen opacity", "opacity"),
    ("frozen random", "random"),
]


def header(text: str, width: int) -> torch.Tensor:
    label = draw_label(text, Path("assets/Inter-Regular.otf"), 24, torch.device("cpu"))[:, :, :width]
    cell = torch.ones((3, label.shape[1], width))
    cell[:, :, : label.shape[2]] = label
    return cell


dump_dir, out_dir, prefix, view, scenes = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5:]
out_dir.mkdir(parents=True, exist_ok=True)
for i, scene in enumerate(scenes):
    dump = torch.load(dump_dir / "renders" / f"{scene}.pt")
    gt = dump["gt"][view]
    width = gt.shape[-1]
    rows = [hcat(*[header(c[0], width) for c in COLUMNS])]
    for k in BUDGETS:
        cells = []
        for _, method in COLUMNS:
            rgb = dump["renders"][(method, k)][view]
            psnr = compute_psnr(gt[None], rgb[None]).item()
            cells.append(add_label(rgb.clamp(0, 1), f"k={k}   {psnr:.2f} dB"))
        rows.append(hcat(*cells))
    out_png = out_dir / str(i + 1) / f"{prefix}_s{i:02d}_{scene[:8]}_t{view}.png"
    out_png.parent.mkdir(exist_ok=True)
    save_image(add_border(vcat(*rows)), out_png)
    save_image(gt, out_png.with_name(f"{out_png.stem}_gt.png"))
    print(f"wrote {out_png} (+ _gt)")
