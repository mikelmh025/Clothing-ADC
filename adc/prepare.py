"""Build a training manifest from Hub Parquet files or an archive mapping."""

import argparse
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pcsv
import pyarrow.parquet as pq

from . import CLASSES, COUNTS, FIELDS, SPLITS, require


def mapping(path):
    return pcsv.read_csv(
        path, convert_options=pcsv.ConvertOptions(column_types={"id": pa.string()})
    )


def unique_ids(t):
    ids = t["id"]
    require(
        pa.types.is_string(ids.type)
        and not ids.null_count
        and pc.all(pc.match_substring_regex(ids, "^[0-9]{7}$")).as_py(),
        "Expected seven-digit string IDs",
    )
    require(pc.count_distinct(ids).as_py() == len(t), "Duplicate IDs")


def align(rows, ids):
    order = pc.index_in(ids, value_set=rows["id"])
    require(not order.null_count, "Missing IDs")
    return rows.take(order)


def join(rows, splits, curated):
    for t in (rows, splits, curated):
        unique_ids(t)
    require(len(rows) == len(splits), "Coverage mismatch")
    require(all(not rows[k].null_count for k in FIELDS), "Missing label")
    require(set(rows["class"].unique().to_pylist()) <= set(CLASSES), "Unknown class")
    split = align(splits, rows["id"])["archive_split"]
    require(set(split.unique().to_pylist()) <= set(SPLITS), "Unknown split")
    require(
        align(splits, curated["id"])["archive_split"].unique().to_pylist() == ["train"],
        "Curated leakage",
    )
    return (
        rows.select(FIELDS)
        .append_column("archive_split", split)
        .append_column("curated", pc.is_in(rows["id"], value_set=curated["id"]))
    )


def extract(shard, root):
    for batch in pq.ParquetFile(shard).iter_batches(64, columns=["id", "image"]):
        for row in batch.to_pylist():
            uid = row["id"]
            require(
                len(uid) == 7 and uid.isascii() and uid.isdigit(), "Invalid image ID"
            )
            dest = root / "images" / uid[:3] / f"{uid}.png"
            dest.parent.mkdir(parents=True, exist_ok=True)
            data = row["image"]["bytes"]
            require(data, "Missing image bytes")
            if data.startswith(b"\xff\xd8"):
                dest = dest.with_suffix(".jpg")
            if dest.exists():
                require(dest.read_bytes() == data, f"Different image at {uid}")
            else:
                tmp = dest.with_suffix(".part")
                tmp.write_bytes(data)
                tmp.replace(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shards", type=Path, help="Directory of Hub Parquet files")
    p.add_argument(
        "--archive", type=Path, help="Private mapping.csv.gz from adc.archive"
    )
    p.add_argument("--indices", type=Path, default=Path("indices"))
    p.add_argument(
        "--images", type=Path, help="Extract encoded image bytes into this v4 root"
    )
    p.add_argument("--out", type=Path, default=Path("work/manifest.parquet"))
    a = p.parse_args()
    if not (a.shards or a.archive) or (a.images and not a.shards):
        p.error("Supply --shards or --archive. Extraction requires --shards.")
    splits, curated = [
        pq.read_table(a.indices / f"{name}.parquet")
        for name in ("archive-splits", "curated-train")
    ]
    counts = {
        r["values"]: r["counts"]
        for r in splits["archive_split"].value_counts().to_pylist()
    }
    require(
        counts == dict(zip(SPLITS, COUNTS)) and len(curated) == 562263,
        "Unexpected index sizes",
    )
    if a.archive:
        ref = mapping(a.archive)
        unique_ids(ref)
        require(
            len(ref) == len(splits)
            and align(ref, splits["id"])["split"].equals(splits["archive_split"]),
            "Archive split mismatch",
        )
        rows = ref.select(FIELDS)
    if a.shards:
        files = sorted(a.shards.glob("*.parquet"))
        require(len(files) == 108, "Expected all 108 Hub shards")
        rows = pq.read_table(files, columns=FIELDS)
        if a.archive:
            expected = align(ref, rows["id"])
            for col in FIELDS:
                require(rows[col].equals(expected[col]), f"Archive mismatch in {col}")
    result = join(rows, splits, curated)
    if a.images:
        for f in files:
            extract(f, a.images)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    pq.write_table(result.sort_by("id"), a.out, compression="zstd")
    print(f"{len(result):,} unique IDs. {counts}. Curated: {len(curated):,}")


if __name__ == "__main__":
    main()
