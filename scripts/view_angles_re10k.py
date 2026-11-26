import glob
import json
import sys

import numpy as np

RAW = "/mnt/hdd/depthsplat/datasets/RealEstate10K"
EVAL = sys.argv[1:]


def load(path: str) -> np.ndarray:
    rows = np.loadtxt(path, skiprows=1, ndmin=2)
    w2c = rows[:, 7:19].reshape(-1, 3, 4)
    return w2c


def fwd(w2c: np.ndarray) -> np.ndarray:

    #  camera viewing direction (+z, OpenCV) in world frame = third row of R
    return w2c[:, 2, :3]


def centers(w2c: np.ndarray) -> np.ndarray:
    R, t = w2c[:, :, :3], w2c[:, :, 3]
    return -np.einsum("nji,nj->ni", R, t)


def ang(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))


def pct(name: str, x: np.ndarray) -> None:
    p = np.percentile(x, [10, 25, 50, 75, 90])
    print(f"{name:42s} mean {x.mean():7.1f} | p10 {p[0]:6.1f} p25 {p[1]:6.1f} med {p[2]:6.1f} p75 {p[3]:6.1f} p90 {p[4]:6.1f}")


for split in [ "train", "test" ]:
    files = sorted(glob.glob(f"{RAW}/{split}/*.txt"))
    step, spread, path, nfr, fr_gap45, base_ratio = [], [], [], [], [], []
    for f in files:
        w = load(f)
        if len(w) < 2:
            continue
        d = fwd(w)
        c = centers(w)
        s = ang(d[1:], d[:-1])
        step.append(np.median(s))
        path.append(s.sum())
        pair = np.degrees(np.arccos(np.clip(d @ d.T, -1, 1)))
        spread.append(pair.max())
        nfr.append(len(w))
        gap = min(45, len(w) - 1)
        fr_gap45.append(np.median(ang(d[gap:], d[:-gap])))
        ext = np.linalg.norm(c.max(0) - c.min(0))
        base_ratio.append(ext)
    print(f"\n== {split}: {len(step)} scenes ==")
    pct("frames per scene", np.array(nfr))
    pct("per-frame rotation step [deg] (median)", np.array(step))
    pct("rotation 45 frames apart [deg] (median)", np.array(fr_gap45))
    pct("accumulated rotation along path [deg]", np.array(path))
    pct("max view-direction spread [deg]", np.array(spread))
    sp = np.array(spread)
    print(f"{'share of scenes with spread >= 90/180 deg':42s} {np.mean(sp >= 90) * 100:.1f}% / {np.mean(sp >= 170) * 100:.1f}%")

for e in EVAL:
    idx = json.load(open(e))
    ctx_ang, tgt_ang, tgt_out = [], [], []
    for key, v in idx.items():
        if v is None:
            continue
        f = f"{RAW}/test/{key}.txt"
        try:
            w = load(f)
        except OSError:
            continue
        d = fwd(w)
        ci, ti = v["context"], v["target"]
        if max(ci + ti) >= len(d):
            continue
        cd, td = d[ci], d[ti]
        ctx_ang.append(np.degrees(np.arccos(np.clip(cd @ cd.T, -1, 1))).max())
        t2c = np.degrees(np.arccos(np.clip(td @ cd.T, -1, 1))).min(1)
        tgt_ang.extend(t2c)
        tgt_out.extend([ (t < min(ci)) or (t > max(ci)) for t in ti ])
    print(f"\n== eval index {e.split('/')[-1]}: {len(ctx_ang)} scenes ==")
    pct("max angle between context views [deg]", np.array(ctx_ang))
    pct("target -> nearest context angle [deg]", np.array(tgt_ang))
    print(f"{'targets outside context frame range':42s} {np.mean(tgt_out) * 100:.1f}%")
