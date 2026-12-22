"""Reconcile trusted v3 files with v4 and export portable membership tables."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as pcsv
import pyarrow.parquet as pq
import torch

from . import CLASSES, COUNTS, FIELDS, SPLITS, require


def indices(path, n):
    reconstruct = np._core.multiarray._reconstruct
    with torch.serialization.safe_globals(
        [
            (reconstruct, "numpy.core.multiarray._reconstruct"),
            reconstruct,
            np.ndarray,
            np.dtype,
            type(np.dtype("int64")),
            type(np.dtype("int32")),
        ]
    ):
        a = np.asarray(torch.load(path, weights_only=True, map_location="cpu"))
    require(a.ndim == 1 and a.dtype.kind in "iu" and len(a) > 0, f"Bad array in {path}")
    require(
        a.min() >= 0 and a.max() < n and len(a) == len(np.unique(a)),
        f"Invalid IDs in {path}",
    )
    return a


def partition(groups, size):
    result = np.full(size, -1, dtype=np.int8)
    for j, group in enumerate(groups):
        require((result[group] == -1).all(), "Overlapping splits")
        result[group] = j
    require((result >= 0).all(), "Missing split membership")
    return result


def reconcile(old, new):
    paths = {}
    for i, row in enumerate(old):
        require(row["id"] == i, "Unexpected v3 ordering")
        paths[row["file_path"].lstrip("/")] = i
    require(len(paths) == len(old) == len(new), "Non-unique or missing source paths")
    for uid, row in new.items():
        require(row["id"] == uid and len(uid) == 7 and uid.isdigit(), "Malformed v4 ID")
        _, sep, key = row["original_path"].rpartition("/images/")
        require(sep and key in paths, f"Missing or repeated source for {uid}")
        i = paths.pop(key)
        attrs = [
            old[i]["Labels"],
            *[old[i]["attributes"][k] for k in ("Color", "Material", "Pattern")],
        ]
        require(attrs == [row[k] for k in FIELDS[1:]], f"Label mismatch for {uid}")
        yield uid, i, *attrs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("v3", type=Path, help="splits_labels directory")
    p.add_argument("metadata", type=Path, help="v4 metadata.json")
    p.add_argument("curated", type=Path, help="v3 filtered IDs")
    p.add_argument("out", type=Path)
    p.add_argument("--detection", type=Path, help="Optional v3 IDs of the human study")
    args = p.parse_args()
    n = sum(COUNTS)
    groups = [indices(args.v3 / f"{k}_ids.pt", n) for k in ("train", "val", "test")]
    require(tuple(map(len, groups)) == COUNTS, "Unexpected v3 split sizes")
    split = partition(groups, n)
    curated = indices(args.curated, n)
    require(
        len(curated) == 562263 and (split[curated] == 0).all(),
        "Unexpected curated subset",
    )
    detection = np.zeros(n, dtype=np.uint8)
    if args.detection:
        ids = indices(args.detection, n)
        require(
            len(ids) == 20000 and (split[ids] == 0).all(), "Unexpected detection subset"
        )
        detection[ids] = 1
    with (args.v3 / "labels_meta.json").open() as f:
        meta = json.load(f)
    require(
        len(meta["labels"]) == n and tuple(meta["meta_data"]) == CLASSES,
        "Wrong v3 version",
    )
    with args.metadata.open() as f:
        new = json.load(f)
    args.out.mkdir(parents=True, exist_ok=True)
    mapping = args.out / "mapping.csv.gz"
    with gzip.open(mapping, "wt", newline="", compresslevel=2) as f:
        writer = csv.writer(f)
        writer.writerow(["id", "v3", "split", "detection", *FIELDS[1:]])
        for uid, i, *attrs in reconcile(meta["labels"], new):
            writer.writerow([uid, i, SPLITS[split[i]], detection[i], *attrs])
    table = pcsv.read_csv(
        mapping, convert_options=pcsv.ConvertOptions(column_types={"id": pa.string()})
    )
    sp = table.select(["id", "split"]).rename_columns(["id", "archive_split"])
    pq.write_table(sp, args.out / "archive-splits.parquet", compression="zstd")
    keep = np.zeros(n, dtype=bool)
    keep[curated] = True
    filtered = table.select(["id"]).filter(pa.array(keep[table["v3"].to_numpy()]))
    pq.write_table(filtered, args.out / "curated-train.parquet", compression="zstd")
    print(
        f"{len(sp):,} joined, {len(filtered):,} curated, {detection[curated].sum():,} curated detection IDs"
    )


if __name__ == "__main__":
    main()
