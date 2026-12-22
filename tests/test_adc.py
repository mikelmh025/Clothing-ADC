import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image

from adc import CLASSES, COUNTS, SPLITS
from adc.archive import partition, reconcile
from adc.pack import sources, write_shard
from adc.prepare import extract, join, unique_ids
from adc.train import Clothing, select, taylor_ce
from adc.votes import summarize


class DataTest(unittest.TestCase):
    def setUp(self):
        self.ids = ["0000001", "0000002", "0000003", "0000004"]
        self.rows = pa.table(
            {
                "id": self.ids,
                "class": ["Dress"] * 4,
                "color": ["Black"] * 4,
                "material": ["Linen"] * 4,
                "pattern": ["Solid"] * 4,
            }
        )
        self.sp = pa.table(
            {
                "id": self.ids[::-1],
                "archive_split": ["test", "validation", "train", "train"],
            }
        )
        self.c = pa.table({"id": self.ids[:1]})

    def test_keys(self):
        table = join(self.rows, self.sp, self.c)
        self.assertEqual(
            table["archive_split"].to_pylist(), ["train", "train", "validation", "test"]
        )
        self.assertEqual(len(select(table, "validation", True)), 1)
        self.assertEqual(select(table, "train", True)["id"].to_pylist(), self.ids[:1])
        self.assertEqual(
            select(table, "train", exclude=self.c["id"])["id"].to_pylist(),
            self.ids[1:2],
        )

    def test_invalid_membership(self):
        for bad in ([self.ids[-1]], ["1234567"], ["2"], [self.ids[0]] * 2):
            with self.assertRaises(ValueError):
                join(self.rows, self.sp, pa.table({"id": bad}))

    def test_archive_coverage(self):
        for groups in (([0], [0]), ([0], [1])):
            with self.assertRaises(ValueError):
                partition(groups, 3)
        np.testing.assert_array_equal(partition(([1], [2], [0]), 3), [2, 0, 1])

    def test_source_match(self):
        old = [
            {
                "id": 0,
                "file_path": "/Dress/example.jpg",
                "Labels": "Dress",
                "attributes": {
                    "Color": "Black",
                    "Material": "Linen",
                    "Pattern": "Solid",
                },
            }
        ]
        row = self.rows.to_pylist()[0]
        row["original_path"] = "v3/images/Dress/example.jpg"
        self.assertEqual(next(reconcile(old, {row["id"]: row}))[1], 0)
        row["color"] = "Blue"
        with self.assertRaises(ValueError):
            list(reconcile(old, {row["id"]: row}))

    def test_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "v3" / "Dress" / "Black_Linen_Solid"
            src.mkdir(parents=True)
            Image.new("RGB", (12, 16), "red").save(src / "a.jpg")
            file, attrs = next(sources(root / "v3"))
            one = self.rows.slice(0, 1)
            self.assertEqual(tuple(one.to_pylist()[0].values()), attrs)
            shard = root / "images.parquet"
            write_shard(one, [file], shard)
            extract(shard, root)
            x, y, k = Clothing(root, one, False)[0]
            self.assertEqual(
                (tuple(x.shape), CLASSES[y], k), ((3, 256, 256), "Dress", self.ids[0])
            )

    def test_taylor(self):
        z = torch.tensor([[0.0, 0.0]], requires_grad=True)
        loss = taylor_ce(z, torch.tensor([1]))
        self.assertAlmostEqual(
            loss.item(), sum(0.5**i / i for i in range(1, 21)), places=6
        )
        loss.backward()
        self.assertLess(z.grad[0, 1].item(), 0)

    def test_consensus(self):
        self.assertEqual(summarize(["Yes", "Yes", None])["consensus"], "correct")
        self.assertEqual(summarize(["No!!!", "No!!!", "Yes"])["consensus"], "incorrect")
        r = summarize(["No!!!", "Yes", None])
        self.assertEqual(
            (r["no_selection"], r["unsure"], r["consensus"]), (1, 0, "unsure")
        )
        with self.assertRaises(ValueError):
            summarize(["Yes", "Unknown", "Yes"])

    def test_shipped_indices(self):
        root = Path("indices")
        for line in (root / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split()
            self.assertEqual(
                hashlib.sha256((root / name).read_bytes()).hexdigest(), digest
            )
        sp = pq.read_table(root / "archive-splits.parquet")
        clean = pq.read_table(root / "curated-train.parquet")
        unique_ids(sp)
        unique_ids(clean)
        self.assertEqual(len(clean), 562263)
        self.assertEqual(
            {
                x["values"]: x["counts"]
                for x in sp["archive_split"].value_counts().to_pylist()
            },
            dict(zip(SPLITS, COUNTS)),
        )
        self.assertEqual(
            sp.join(clean, keys="id", join_type="inner")
            .to_pydict()["archive_split"]
            .count("train"),
            len(clean),
        )
