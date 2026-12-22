"""Validate the v3 directory tree and optionally package it as HF image shards."""

import argparse
import io
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from . import COUNTS, FIELDS, require
from .prepare import unique_ids


def sources(root):
    """Recover the v4 counter from sorted class, attribute folder and JPEG names."""
    i = 0
    for label in sorted(root.iterdir()):
        if not label.is_dir():
            continue
        for folder in sorted(label.iterdir()):
            if not folder.is_dir():
                continue
            color, material, pattern = folder.name.split("_", 2)
            for file in sorted(folder.glob("*.jpg")):
                i += 1
                yield file, (f"{i:07d}", label.name, color, material, pattern)


def encode(file, uid):
    buf = io.BytesIO()
    with Image.open(file) as im:
        im.load()
        if im.mode == "CMYK":
            return {"path": uid + ".jpg", "bytes": file.read_bytes()}
        im.save(buf, format="PNG")
    return {"path": uid + ".png", "bytes": buf.getvalue()}


def write_shard(table, paths, dest):
    require(not dest.exists(), f"Output exists: {dest}")
    fields = [(k, pa.string()) for k in FIELDS]
    features = {k: {"_type": "Value", "dtype": "string"} for k in FIELDS}
    features["image"] = {"_type": "Image"}
    features = {k: features[k] for k in ("id", "image", *FIELDS[1:])}
    metadata = {"huggingface": json.dumps({"info": {"features": features}})}
    schema = pa.schema(
        [
            fields[0],
            ("image", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
            *fields[1:],
        ],
        metadata=metadata,
    )
    tmp = dest.with_suffix(".part")
    with pq.ParquetWriter(tmp, schema, compression="zstd") as out:
        for start in range(0, len(table), 64):
            batch = table.slice(start, 64).to_pylist()
            for row, path in zip(batch, paths[start : start + 64], strict=True):
                row["image"] = encode(path, row["id"])
            out.write_table(pa.Table.from_pylist(batch, schema=schema))
    tmp.replace(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("images", type=Path, help="v3 images directory")
    p.add_argument("--manifest", type=Path, default=Path("work/manifest.parquet"))
    p.add_argument(
        "--out", type=Path, help="Write Parquet shards after checking all filenames"
    )
    p.add_argument(
        "--shard",
        type=int,
        choices=range(108),
        metavar="0..107",
        help="Only write this shard",
    )
    a = p.parse_args()
    rows = pq.read_table(a.manifest, columns=FIELDS).sort_by("id")
    unique_ids(rows)
    require(len(rows) == sum(COUNTS), "Expected full manifest")
    paths = []
    ref = (
        tuple(row[k] for k in FIELDS)
        for batch in rows.to_batches(2048)
        for row in batch.to_pylist()
    )
    for (path, actual), expected in zip(sources(a.images), ref, strict=True):
        require(actual == expected, f"Source mismatch for {expected[0]}")
        paths.append(path)
    print(f"{len(paths):,} source records verified", flush=True)
    if a.out:
        a.out.mkdir(exist_ok=True, parents=True)
        for i in range(108) if a.shard is None else [a.shard]:
            j = i * 10000
            write_shard(
                rows.slice(j, 10000),
                paths[j : j + 10000],
                a.out / f"train-{i:05d}-of-00108.parquet",
            )


if __name__ == "__main__":
    main()
