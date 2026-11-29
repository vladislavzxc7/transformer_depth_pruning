"""Measure absolute and relative Frobenius norms for the exact saved pruning masks."""
import csv
import json
import math
import os
import struct
from pathlib import Path

import numpy as np


def squared_norms(histogram, counts):
    # For finite BF16, unsigned magnitude codes have the same order as |weight|.
    codes = np.arange(len(histogram), dtype=np.uint32)
    codes[0x7f80:] = 0  # unused encodings for infinity and NaN
    values = (codes << 16).view(np.float32).astype(np.float64)
    if histogram[0x7f80:].any():
        raise ValueError("Non-finite BF16 checkpoint weights")
    values[0x7f80:] = 0
    squares = values ** 2
    prefix_n = histogram.cumsum()
    prefix_ss = (histogram * squares).cumsum()
    result = {}
    for k in counts:
        if k < 0 or k > prefix_n[-1]:
            raise ValueError("Mask budget outside matrix")
        i = int(prefix_n.searchsorted(k))
        # Ties at the threshold have equal squared weight, irrespective of index.
        result[k] = float(prefix_ss[i] - (prefix_n[i] - k) * squares[i])
    return float(prefix_ss[-1]), result


def check_norms():
    w = np.array([-2, -1, 0, 1, 4], dtype=np.float32)
    codes = (abs(w).view(np.uint32) >> 16)
    hist = np.bincount(codes.astype(int), minlength=32768)
    total, removed = squared_norms(hist, range(len(w) + 1))
    np.testing.assert_allclose(total, w @ w)
    order = np.argsort(abs(w), kind="stable")
    for k in removed:
        delta = np.zeros_like(w)
        delta[order[:k]] = w[order[:k]]
        np.testing.assert_allclose(removed[k], delta @ delta)


def measure_weight_norms(cache, out):
    cache, out = Path(cache), Path(out)
    with (out / "masks.csv").open() as f:
        masks = list(csv.DictReader(f))
    groups = {}
    for row in masks:
        key = f"model.layers.{row['block']}.{row['matrix']}.weight"
        groups.setdefault(key, []).append(row)
    if len(groups) != 196:
        raise ValueError("Expected seven matrices in each of the 28 Qwen blocks")
    totals, details, found = {}, [], set()
    for shard in sorted(cache.glob("model-*-of-*.safetensors")):
        with shard.open("rb") as f:
            length = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(length))
        for key in sorted(groups.keys() & header.keys()):
            entry = header[key]
            if key in found or entry["dtype"] != "BF16":
                raise ValueError(key)
            found.add(key)
            start, end = entry["data_offsets"]
            raw = np.memmap(shard, dtype="<u2", mode="r", offset=8+length+start,
                            shape=((end-start)//2,))
            hist = np.zeros(32768, dtype=np.int64)
            for j in range(0, raw.size, 1 << 20):
                hist += np.bincount(raw[j:j+(1 << 20)] & 32767, minlength=32768)
            rows = groups[key]
            total, removed = squared_norms(hist, [int(r["selected"]) for r in rows])
            for r in rows:
                n = int(r["selected"])
                if n != int(raw.size * float(r["rate"])) or int(r["already_zero"]) != min(n,hist[0]):
                    raise ValueError(f"Mask log mismatch for {key}")
                details.append(dict(variant=r["variant"], rate=r["rate"], matrix=key,
                                    selected=n, original_sq=total, removed_sq=removed[n]))
                a = totals.setdefault((float(r["rate"]), r["variant"]), [0,0.,0.])
                a[0] += n
                a[1] += total
                a[2] += removed[n]
            del raw
    if found != groups.keys():
        raise ValueError("Missing checkpoint matrices; run checkpoint preparation first")
    summary = []
    for (rate, variant), (count, original, removed) in sorted(totals.items()):
        summary.append(dict(rate=rate, variant=variant, selected=count,
                            original_norm=math.sqrt(original), removed_norm=math.sqrt(removed),
                            relative_norm=math.sqrt(removed/original)))
    for name, rows in [("weight_norms.csv",summary), ("weight_norms_by_matrix.csv",details)]:
        with (out/name).open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    return summary



def plot_weight_norms(summary, out):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.1))
    for variant, color in [("Early", "#21658a"), ("Late", "#b8522d")]:
        rows = [r for r in summary if r["variant"] == variant]
        x = [0] + [float(r["rate"])*100 for r in rows]
        for ax, key, scale in zip(axes, ["removed_norm","relative_norm"], [1,100]):
            ax.plot(x, [0] + [float(r[key])*scale for r in rows], "o-",label=variant,color=color)
            ax.set_xlabel("Доля выбранных весов, %")
            ax.set_xticks(range(0,71,10))
    for ax, label in zip(axes, ["Удалённая норма Фробениуса","Доля исходной нормы, %"]):
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
        ax.legend()
    fig.tight_layout()
    directory = Path(out)/"figures"
    directory.mkdir(exist_ok=True)
    for ext in ["png","svg"]:
        fig.savefig(directory/("weight_norms."+ext),dpi=200,bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    check_norms()
    out = Path(os.getenv("PRUNING_OUT","results"))
    summary = measure_weight_norms(os.getenv("PRUNING_CACHE",".qwen_cache"),out)
    plot_weight_norms(summary,out)
    for row in summary:
        print(row)
