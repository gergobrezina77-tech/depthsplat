"""DL3DV 6-view test index without the val10 scenes, plus 3 random scenes of it for grids / PLY export.

Same view rule as the val10 6-view index (scripts/a2_convert_dl3dv.py:write_val_6v): upstream 6-view
contexts (50-frame span), 4 evenly spaced non-context targets. Scenes missing from the index are skipped.
--views N != 6 keeps the 6-view targets and span, with N context frames evenly spaced (nearest non-target frame),
and also writes the val10 index with N views by the same rule.
Usage: poetry run python scripts/a2_make_dl3dv_test_index.py [--seed 0] [--views 6]
"""
import argparse
import json
import random
from pathlib import Path

SRC = Path("assets/dl3dv_start_0_distance_50_ctx_6v_video_0_50.json")
VAL = Path("assets/evaluation_index_a2_dl3dv_val10_6v.json")
TEST = Path("/mnt/hdd/depthsplat/datasets/dl3dv/test/index.json")

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--views", type=int, default=6)
args = parser.parse_args()
DST = Path(f"assets/evaluation_index_a2_dl3dv_test_minus_val10_{args.views}v.json")
DST3 = Path(f"assets/evaluation_index_a2_dl3dv_test_grid3_{args.views}v.json")
DST_VAL = Path(f"assets/evaluation_index_a2_dl3dv_val10_{args.views}v.json")


def spread(ctx: list[int], target: list[int]) -> list[int]:
    # N context frames evenly over the 6-view context span, skipping targets and frames already taken.
    first, last, taken = ctx[0], ctx[-1], set(target)
    out = []
    for i in range(args.views):
        ideal = first + i * (last - first) / (args.views - 1)
        f = min((f for f in range(first, last + 1) if f not in taken), key=lambda f: abs(f - ideal))
        out.append(f)
        taken.add(f)
    return sorted(out)


src = json.loads(SRC.read_text())
val = json.loads(VAL.read_text())
local = json.loads(TEST.read_text())
out = {}
for k in sorted(k for k in src if k in local and k not in val):
    ctx = src[k]["context"]
    free = [ t for t in src[k]["target"] if t not in ctx ]
    target = [ free[round(i * (len(free) - 1) / 3)] for i in range(4) ]
    out[k] = { "context": spread(ctx, target) if args.views != 6 else ctx, "target": target }
DST.write_text(json.dumps(out))
grid = sorted(random.Random(args.seed).sample(sorted(out), 3))
DST3.write_text(json.dumps({ k: out[k] for k in grid }))
print(f"{DST}: {len(out)} scenes (local test {len(local)}, val {len(val)})")
print(f"{DST3}: {grid}")
if args.views != 6:
    DST_VAL.write_text(json.dumps({ k: { "context": spread(v["context"], v["target"]), "target": v["target"] } for k, v in val.items() }))
    print(f"{DST_VAL}: {len(val)} scenes")
