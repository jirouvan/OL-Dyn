"""Cache frozen frontend inputs from an OL-Dyn split in frame order."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from .frontend import FrozenFrontend


def _gravity(row, timestamp):
    if row["g_valid"] is False:
        return np.zeros(3)
    cutoff = row["g_history_cutoff_input_s"]
    measurement = row["g_measurement_uncertainty_s"]
    reference = row["reference_time_uncertainty_s"]
    ready, available = row["g_ready_time_input_s"], row["g_available_time_input_s"]
    g = np.asarray(row["g_input_C"], dtype=np.float64)
    if (row["g_valid"] is not True or not -np.inf < cutoff <= ready <= available < np.inf
            or not (measurement >= 0 and reference >= 0 and cutoff + measurement <= timestamp - reference)
            or g.shape != (3,) or not np.isclose(np.linalg.norm(g), 1, rtol=0, atol=1e-5)):
        raise ValueError(f"Invalid or noncausal gravity for {row['frame_id']}")
    return g


def prepare(split, cache, frontend):
    """Export one NPZ per input frame into an empty cache. Return the frame count."""
    from PIL import Image

    split, cache = Path(split).resolve(strict=True), Path(cache).resolve()
    manifest = split / "labels" / "frames.jsonl"
    if manifest.resolve(strict=True) != manifest:
        raise ValueError("Expected a local frames.jsonl")
    cache.mkdir(parents=True, exist_ok=True)
    if any(cache.iterdir()):
        raise FileExistsError(f"Cache must be empty: {cache}")
    progress = {}
    with manifest.open(encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            sid, fid = row["sequence_id"], row["frame_id"]
            if not all(re.fullmatch(r"[A-Za-z0-9_-]+", key) and not Path(key).is_reserved()
                       for key in (sid, fid)):
                raise ValueError("Invalid sequence or frame identifier")
            path = split / "img" / f"{fid}.png"
            if row["rgb_path"] != f"img/{fid}.png" or path.resolve(strict=True) != path:
                raise ValueError(f"Unexpected RGB path for {fid}")
            index, previous = progress.get(sid, (0, -np.inf))
            t = float(row["reference_time_input_s"])
            if type(row["source_index"]) is not int or row["source_index"] != index or not previous < t < np.inf:
                raise ValueError(f"Expected frame {index} and increasing time in {sid}")
            g = _gravity(row, t)
            with Image.open(path, formats=["PNG"]) as image:
                if image.mode != "RGB" or image.getexif().get(274, 1) != 1:
                    raise ValueError(f"Expected an unrotated RGB image for {fid}")
                frame = frontend(np.array(image), np.asarray(row["K_final"], dtype=np.float64), g, t)
            if index == 0:
                (cache / sid).mkdir()
            with (cache / sid / f"{fid}.npz").open("xb") as output:
                np.savez(output, **frame)
            progress[sid] = (index + 1, t)
    return sum(count for count, _ in progress.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--segformer", required=True, type=Path)
    parser.add_argument("--mapanything", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    frontend = FrozenFrontend(args.segformer, args.mapanything, device=args.device)
    count = prepare(args.split, args.cache, frontend)
    print(f"Cached {count} frames in {args.cache}")


if __name__ == "__main__":
    main()
