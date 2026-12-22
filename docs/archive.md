# Working with the original archive

The public-data workflow in the [README](../README.md) uses the two included indices. The commands below document how we recovered them and how to check a trusted local archive. They require original files held separately.

## Reconstruct the indices

Set `V3` and `V4` to the extracted version directories, and `REVIEW_IDS` to the archived detection index. Omit the detection argument if unavailable.

```bash
python -m adc.archive "$V3/splits_labels" "$V4/metadata.json" \
  "$V3/splits_labels/train_ids_docta_ce.pt" work/rebuilt --detection "$REVIEW_IDS"
python -m adc.prepare --archive work/rebuilt/mapping.csv.gz --indices work/rebuilt
python -m adc.train --root "$V4" --out runs/local --scratch --limit 16 --batch 8 --epochs 1
```

The v3 split arrays index `labels_meta.json`. Our loader checks that they are unique, disjoint and exhaustive. It reconciles v3 relative paths with v4 source paths, checks each class, color, material and pattern, then exports seven-digit IDs. The submission file `train_ids_clean_final.pt` matches the archived Docta/CE file by SHA-256. Training uses the original class order and channel normalization, 256 × 256 resize, padded random crop and horizontal flip. Both optimizers use weight decay 0.0005.

To check the Hub copy against the archive, pass both `--archive work/rebuilt/mapping.csv.gz` and `--shards data/hub/data` to `adc.prepare`. Join by ID. Parquet byte hashes may differ across library versions. Compare table values after reading.

## Rebuild shards from images

```bash
python -m adc.pack "$V3/images"
python -m adc.pack "$V3/images" --out work/shards --shard 0
```

The first command verifies the entire directory tree against the manifest. The second packs the first 10,000 examples. Omit `--shard 0` to write all 108 files. The converter enumerates sorted class, attribute and JPEG names starting at 1. It verifies the labels before writing any shard. The repack uses ID order and smaller row groups, so its byte layout can differ from the published files. The training loader also accepts the original v4 JPEG fallback.

## Verify human judgments locally

```bash
python -m adc.votes work/rebuilt/mapping.csv.gz "$RESPONSES_CSV" "$REVIEW_JSON" work/votes.parquet
python -m adc.train --root "$V4" --exclude work/votes.parquet --out runs/withheld
```

Use the original trusted exports. The parser checks three distinct respondents per image, all four prompt attributes and the archived main-class consensus. It discards identifiers and timing information from the output. Keep the responses, private mapping and derived votes outside Git.

| Verified main class | Images |
| --- | ---: |
| Correct | 15,571 |
| Incorrect | 3,595 |
| Unsure | 834 |

The 60,000 opportunities include 711 blank responses across 699 images. The output keeps blanks separate. The historical consensus treats blanks as unsure and assigns three-way ties to unsure. These votes supply neither replacement classes nor corrected attributes.

**Detection leakage** affects both training options. All 20,000 reviewed images occur in v3 train, including 10,954 in the curated subset. Withhold the entire review set for a held-out detection study. This leaves 1,005,044 full or 551,309 curated training IDs. The exclusion option only removes rows from training. It does not reproduce the paper’s noise detectors.

## Verification

- Matched all 1,076,738 IDs and four label fields across the v3 source tree, v4 metadata and metadata columns from 108 Hub shards. Both recovered membership tables matched the checked-in tables row by row.
- Packed and extracted 128 source images and compared decoded RGB pixels with local v4. Checked the exceptional JPEG path separately. Whole-corpus pixel equality and near-duplicate leakage remain untested.
- Recomputed all 20,000 aggregate outcomes from the source assignments. The repository ships no vote table.
- Ran one short GPU epoch per recipe with random initialization, 16 training and 16 validation examples each. Reloaded both checkpoints and matched validation metrics. These runs check execution only. Full 20-epoch experiments and the other published baselines have not been rerun here.
- The original web queries, collection decisions and all historical filtering stages cannot be recovered from the released image files alone.
