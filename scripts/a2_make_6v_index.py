"""Make a 6-context-view copy of a 2-view eval index: keep both context endpoints and all targets,
insert 4 frames evenly spaced between the endpoints (nearest frame that is not a target).

Usage: poetry run python scripts/a2_make_6v_index.py assets/evaluation_index_a2_val200.json assets/evaluation_index_a2_val200_6v.json
"""
import json
import sys

src, dst = sys.argv[1], sys.argv[2]
out = {}
for scene, e in json.load(open(src)).items():
    left, right = e["context"]
    taken = set(e["target"]) | {left, right}
    extra = []
    for i in range(1, 5):
        ideal = round(left + i * (right - left) / 5)
        cands = sorted((f for f in range(left + 1, right) if f not in taken), key=lambda f: abs(f - ideal))
        extra.append(cands[0])
        taken.add(cands[0])
    out[scene] = {"context": sorted([left, right] + extra), "target": e["target"]}
json.dump(out, open(dst, "w"))
print(f"wrote {dst}: {len(out)} scenes")
