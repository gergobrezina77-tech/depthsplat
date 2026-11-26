"""Convert raw DL3DV to DepthSplat `.torch` chunks + `index.json`, same format as src/scripts/convert_dl3dv_*.py.

Differs from the upstream scripts only in where it reads from: train scenes straight from the 480P per-scene
zips (`<part>/<hash>.zip` with `<hash>/images_8/*.png` + `<hash>/transforms.json`), test scenes from the
benchmark folders (`<hash>/nerfstudio/{transforms.json,images_8}`). Train skips the benchmark scenes.
Also writes a fixed 10-scene test subset with 2-view and 6-view eval indices for Approach 2 validation.

Usage: poetry run python scripts/a2_convert_dl3dv.py
"""
import io
import json
import random
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

RAW = Path("/mnt/hdd/depthsplat/datasets/DL3DV")
OUT = Path("/mnt/hdd/depthsplat/datasets/dl3dv")
VAL = Path("/mnt/hdd/depthsplat/datasets/dl3dv_val10")
VAL_INDEX_SRC = Path("assets/dl3dv_start_0_distance_10_ctx_2v_tgt_4v.json")
VAL_INDEX_DST = Path("assets/evaluation_index_a2_dl3dv_val10.json")
VAL6_INDEX_SRC = Path("assets/dl3dv_start_0_distance_50_ctx_6v_video_0_50.json")
VAL6_INDEX_DST = Path("assets/evaluation_index_a2_dl3dv_val10_6v.json")
TARGET_BYTES_PER_CHUNK = int(2e8)
SHAPE = (480, 270)
BLENDER2OPENCV = np.diag([ 1.0, -1.0, -1.0, 1.0 ])


def frame_id(name: str) -> int:
    return int(Path(name).stem.split("_")[-1])


def make_example(key: str, meta: dict, images: dict[int, bytes]) -> dict | None:

    #  cameras: normalized intrinsics, 2 zeros, OpenCV w2c (3x4), exactly as upstream load_metadata
    w, h = meta["w"], meta["h"]
    intr = [ meta["fl_x"] / w, meta["fl_y"] / h, meta["cx"] / w, meta["cy"] / h, 0.0, 0.0 ]
    stamps, cams = [], []
    for f in meta["frames"]:
        stamps.append(frame_id(f["file_path"]))
        c2w = np.array(f["transform_matrix"]) @ BLENDER2OPENCV
        cams.append(intr + np.linalg.inv(c2w)[:3].flatten().tolist())
    if any(t not in images for t in stamps):
        return None
    first = Image.open(io.BytesIO(images[stamps[0]]))
    if first.size != SHAPE:
        return None
    return {
        "url": key,
        "timestamps": torch.tensor(stamps, dtype=torch.int64),
        "cameras": torch.tensor(np.array(cams), dtype=torch.float32),
        "images": [ torch.tensor(np.frombuffer(images[t], dtype=np.uint8)) for t in stamps ],
        "key": key,
    }


def write_chunks(examples, out_dir: Path) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    index, chunk, size, n = {}, [], 0, 0

    def flush() -> None:
        nonlocal chunk, size, n
        name = f"{n:0>6}.torch"
        torch.save(chunk, out_dir / name)
        index.update({ e["key"]: name for e in chunk })
        chunk, size, n = [], 0, n + 1

    for e in examples:
        chunk.append(e)
        size += sum(len(i) for i in e["images"])
        if size >= TARGET_BYTES_PER_CHUNK:
            flush()
    if chunk:
        flush()
    with (out_dir / "index.json").open("w") as f:
        json.dump(index, f)
    return index


def test_examples(keys: list[str], skipped: list[str]):
    for key in tqdm(keys, desc="test"):
        d = RAW / "benchmark" / key / "nerfstudio"
        meta = json.loads((d / "transforms.json").read_text())
        images = { frame_id(p.name): p.read_bytes() for p in (d / "images_8").iterdir() }
        e = make_example(key, meta, images)
        if e is None:
            skipped.append(key)
            continue
        yield e


def train_examples(zips: list[Path], bench: set[str], skipped: list[str]):
    for z in tqdm(zips, desc="train"):
        key = z.stem
        if key in bench:
            skipped.append(f"{key} (benchmark)")
            continue
        try:
            with zipfile.ZipFile(z) as zf:
                names = zf.namelist()
                meta = json.loads(zf.read(f"{key}/transforms.json"))
                images = { frame_id(n): zf.read(n) for n in names if "/images_8/" in n and n.endswith(".png") }
        except (KeyError, zipfile.BadZipFile) as err:
            skipped.append(f"{key} ({err})")
            continue
        e = make_example("dl3dv_" + key, meta, images)
        if e is None:
            skipped.append(key)
            continue
        yield e


def write_val_6v(val_keys: list[str]) -> None:

    #  6-view val index: upstream 6-view contexts (50-frame span), 4 evenly spaced non-context targets
    src = json.loads(VAL6_INDEX_SRC.read_text())
    out = {}
    for k in val_keys:
        ctx = src[k]["context"]
        free = [ t for t in src[k]["target"] if t not in ctx ]
        out[k] = { "context": ctx, "target": [ free[round(i * (len(free) - 1) / 3)] for i in range(4) ] }
    (VAL / "evaluation_index_6v.json").write_text(json.dumps(out))
    VAL6_INDEX_DST.write_text(json.dumps(out))


if __name__ == "__main__":
    bench_keys = sorted(p.parent.parent.name for p in (RAW / "benchmark").glob("*/nerfstudio/transforms.json"))
    skipped_test: list[str] = []
    test_index = write_chunks(test_examples(bench_keys, skipped_test), OUT / "test")
    print(f"test: {len(test_index)} scenes, skipped {skipped_test}")

    #  10-scene validation subset (seed 0) with the upstream 2-view DL3DV benchmark views
    src_index = json.loads(VAL_INDEX_SRC.read_text())
    val_keys = sorted(random.Random(0).sample(sorted(k for k in src_index if k in test_index), 10))
    val_set = set(val_keys)
    write_chunks((e for e in test_examples(val_keys, []) if e["key"] in val_set), VAL / "test")
    val_index = { k: src_index[k] for k in val_keys }
    (VAL / "evaluation_index.json").write_text(json.dumps(val_index))
    VAL_INDEX_DST.write_text(json.dumps(val_index))
    print(f"val10: {val_keys}")
    write_val_6v(val_keys)

    zips = sorted((RAW / "480P").glob("*K/*.zip"))
    skipped_train: list[str] = []
    train_index = write_chunks(train_examples(zips, set(bench_keys), skipped_train), OUT / "train")
    print(f"train: {len(train_index)} scenes, skipped {len(skipped_train)}: {skipped_train}")
