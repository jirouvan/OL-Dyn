"""Train the three heads from frozen predictions (paper, Algorithm 1).

Usage: python -m oldyn.fit TRAIN_SPLIT TRAIN_CACHE VAL_SPLIT VAL_CACHE NEW_RUN
Each split has labels/frames.jsonl, labels/sequences.json and labels/<frame_id>.npz.
Use oldyn.prepare to cache the frozen predictions before training. Pass distinct
training and validation splits. The held-out test split is never used for selection.
"""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .metrics import TiltMetrics
from .networks import NetworkBundle
from .pipeline import SurfacePipeline
from .training import collate, make_optimizer, make_sample, train_step

HEADS = {"M2": "LSG", "M3": "TPR", "M5": "SBA"}


def _name(value):
    if not value or value in (".", "..") or Path(value).name != value or ":" in value:
        raise ValueError("Expected a single frame or sequence name")
    return value


def records(split, cache, *, train):
    """Return (sequence, index, family, frozen inputs, labels) in file order."""
    labels = split / "labels"
    sequences = json.loads((labels / "sequences.json").read_text(encoding="utf8"))["sequences"]
    allowed = {"train"} if train else {"val", "validation", "val_select"}
    if not sequences or any(row["split"] not in allowed for row in sequences):
        raise ValueError(f"Expected a split from {sorted(allowed)}")
    families = {row["sequence_id"]: row["evaluation_family_id"] for row in sequences}
    seen, rows = set(), []
    with (labels / "frames.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            sid, fid = _name(row["sequence_id"]), _name(row["frame_id"])
            i = row["source_index"]
            if i == 0:
                if sid in seen:
                    raise ValueError("Each sequence must be contiguous")
                seen.add(sid)
            elif not rows or sid != rows[-1][0] or i != rows[-1][1] + 1:
                raise ValueError("Missing or unordered frame")
            rows.append((sid, i, families[sid], cache / sid / f"{fid}.npz", labels / f"{fid}.npz"))
    if seen != families.keys():
        raise ValueError("Incomplete sequence index")
    return rows


def training_samples(rows, folder):
    """Cache supervision separately. Frozen image features stay in the input cache."""
    folder.mkdir()
    pipe = SurfacePipeline()
    for index, (_, i, _, path, label) in enumerate(rows):
        if i == 0:
            pipe.reset()
        with np.load(path, allow_pickle=False) as frame, np.load(label, allow_pickle=False) as gt:
            baseline = pipe.step(frame, return_training=True)
            row = make_sample(HEADS, frame, baseline, gt, index)
        fields = {f"{head}_{key}": value for head, data in row.items()
                  for key, value in data.items() if not key.startswith("feature_")}
        np.savez(folder / f"{index}.npz", **fields)

    def read(index, modules):
        with np.load(folder / f"{index}.npz", allow_pickle=False) as sample:
            row = {h: {k[3:]: sample[k] for k in sample.files if k.startswith(h + "_")}
                   for h in modules}
        if "M3" in modules:
            with np.load(rows[index][3], allow_pickle=False) as frame:
                for j in range(4):
                    key = f"feature_{j}"
                    row["M3"][key] = frame[key]
        return row

    return read


def evaluate(rows, heads, device):
    pipe = SurfacePipeline(heads, device=device, chunk_size=512)
    scores = TiltMetrics()
    for _, i, family, path, label in rows:
        if i == 0:
            pipe.reset()
        with np.load(path, allow_pickle=False) as frame:
            prediction = pipe.step(frame)
        with np.load(label, allow_pickle=False) as reference:
            scores.update(reference, prediction, family_id=family, frame_index=i)
    result = scores.compute()
    groups = result["by_family"].values()
    if not groups or any(not v["reference_pixels"] for v in groups):
        raise ValueError("Each validation family needs eligible pixels")
    ratios = [Fraction(g["success_pixels"], g["reference_pixels"]) for g in groups]
    return sum(ratios) / len(ratios), result


def train_epoch(heads, optimizer, read, size, epoch, micro, effective):
    order = torch.randperm(size, generator=torch.Generator().manual_seed(17 + epoch)).tolist()
    modules = heads.modules_used
    for offset in range(0, size, effective):
        group = order[offset:offset + effective]
        batches = [collate(modules, [read(i, modules) for i in group[k:k + micro]])
                   for k in range(0, len(group), micro)]
        train_step(heads, optimizer, batches)


def fit(train, val, run, device, micro=None):
    """Train independent heads to epoch 20 and continue the full estimator to at most 80."""
    if {row[0] for row in train} & {row[0] for row in val}:
        raise ValueError("Training and validation sequences overlap")
    if micro is not None and micro <= 0:
        raise ValueError("Microbatch size must be positive")
    run.mkdir(parents=True, exist_ok=False)
    read = training_samples(train, run / "samples")

    def measure(heads, name, epoch):
        score, result = evaluate(val, heads, device)
        print(f"{name}  epoch {epoch}  Success@5° {100 * float(score):.4f}%", flush=True)
        with (run / "metrics.jsonl").open("a", encoding="utf8") as log:
            print(json.dumps(dict(model=name, epoch=epoch, **result), allow_nan=False), file=log)
        return score

    for key, name in HEADS.items():
        head = NetworkBundle([key]).to(device)
        optimizer = make_optimizer(head)
        for epoch in range(1, 21):
            train_epoch(head, optimizer, read, len(train), epoch, micro or (16 if key == "M3" else 64), 64)
            if epoch == 1 or epoch % 5 == 0:
                measure(head, name, epoch)
        save_file(head.state_dict(), str(run / f"{name}.safetensors"))

    full = NetworkBundle(HEADS)
    for key, name in HEADS.items():
        full.load_part(key, load_file(str(run / f"{name}.safetensors")))
    full.to(device)
    optimizer = make_optimizer(full)
    best = anchor = measure(full, "Full", 20)
    best_epoch, stale = 20, 0
    checkpoint = str(run / "best.safetensors")
    save_file(full.state_dict(), checkpoint)
    for epoch in range(21, 81):
        train_epoch(full, optimizer, read, len(train), epoch, micro or 56, 256)
        if epoch % 5:
            continue
        score = measure(full, "Full", epoch)
        if score > best:
            best, best_epoch = score, epoch
            save_file(full.state_dict(), checkpoint)
        if score >= anchor + Fraction(1, 1000):
            anchor, stale = score, 0
        else:
            stale += 1
            if stale == 4:
                break
    print(f"Selected epoch {best_epoch}  {checkpoint}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train_split", "train_cache", "val_split", "val_cache", "run"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--micro", type=int, help="Override physical microbatch size for limited memory")
    args = parser.parse_args()
    train = records(args.train_split, args.train_cache, train=True)
    val = records(args.val_split, args.val_cache, train=False)
    fit(train, val, args.run, args.device, args.micro)


if __name__ == "__main__":
    main()
