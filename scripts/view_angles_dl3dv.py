import glob
import json
import sys
import zipfile

import numpy as np

D = "/mnt/hdd/depthsplat/datasets/DL3DV"
ASSETS = "/home/gbrezina/projects/depthsplat/assets"
FLIP = np.diag([ 1.0, -1.0, -1.0, 1.0 ])


def cams(meta: dict) -> tuple[np.ndarray, np.ndarray, bool]:

    #  same conversion as convert_dl3dv_*.py: blender c2w -> opencv c2w; frame order as in the json
    c2w = np.stack([ np.array(f["transform_matrix"]) @ FLIP for f in meta["frames"] ])
    num = [ int(f["file_path"].split("_")[-1].split(".")[0]) for f in meta["frames"] ]
    return c2w[:, :3, 2], c2w[:, :3, 3], num == sorted(num)


def ang(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))


def pct(name: str, x: np.ndarray) -> None:
    p = np.percentile(x, [10, 25, 50, 75, 90])
    print(f"{name:42s} mean {x.mean():7.1f} | p10 {p[0]:6.1f} p25 {p[1]:6.1f} med {p[2]:6.1f} p75 {p[3]:6.1f} p90 {p[4]:6.1f}")


def scene_stats(name: str, metas: list[dict]) -> dict:
    step, spread, path, nfr, g45, unsorted = [], [], [], [], [], 0
    for m in metas:
        d, c, ok = cams(m)
        unsorted += not ok
        s = ang(d[1:], d[:-1])
        step.append(np.median(s))
        path.append(s.sum())
        spread.append(np.degrees(np.arccos(np.clip(d @ d.T, -1, 1))).max())
        nfr.append(len(d))
        gap = min(45, len(d) - 1)
        g45.append(np.median(ang(d[gap:], d[:-gap])))
    print(f"\n== {name}: {len(step)} scenes (frame order not sorted in {unsorted}) ==")
    pct("frames per scene", np.array(nfr))
    pct("per-frame rotation step [deg] (median)", np.array(step))
    pct("rotation 45 frames apart [deg] (median)", np.array(g45))
    pct("accumulated rotation along path [deg]", np.array(path))
    pct("max view-direction spread [deg]", np.array(spread))
    sp = np.array(spread)
    print(f"{'share of scenes with spread >= 90/170 deg':42s} {np.mean(sp >= 90) * 100:.1f}% / {np.mean(sp >= 170) * 100:.1f}%")


bench = {}
for f in sorted(glob.glob(f"{D}/benchmark/*/nerfstudio/transforms.json")):
    bench[f.split("/")[-3]] = json.load(open(f))
scene_stats("DL3DV benchmark (test)", list(bench.values()))

train = []
for z in sorted(glob.glob(f"{D}/480P/*K/*.zip")):
    with zipfile.ZipFile(z) as zf:
        n = [ x for x in zf.namelist() if x.endswith("transforms.json") ]
        if n:
            train.append(json.loads(zf.read(n[0])))
scene_stats("DL3DV 480P train 1K-3K", train)

for e in sys.argv[1:]:
    idx = json.load(open(f"{ASSETS}/{e}"))
    ctx_ang, tgt_ang, tgt_out, n = [], [], [], 0
    for key, v in idx.items():
        if v is None or key not in bench:
            continue
        d, _, _ = cams(bench[key])
        ci, ti = v["context"], v["target"]
        if max(ci + ti) >= len(d):
            continue
        n += 1
        cd, td = d[ci], d[ti]
        ctx_ang.append(np.degrees(np.arccos(np.clip(cd @ cd.T, -1, 1))).max())
        tgt_ang.extend(np.degrees(np.arccos(np.clip(td @ cd.T, -1, 1))).min(1))
        tgt_out.extend([ (t < min(ci)) or (t > max(ci)) for t in ti ])
    print(f"\n== eval index {e}: {n} scenes ==")
    pct("max angle between context views [deg]", np.array(ctx_ang))
    pct("target -> nearest context angle [deg]", np.array(tgt_ang))
    print(f"{'targets outside context frame range':42s} {np.mean(tgt_out) * 100:.1f}%")
