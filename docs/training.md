# Training on Clothing-ADC

[Overview](../README.md) · [Archive reconstruction](archive.md)

## Recover the training split

The Hub stores every example under `train`. Use the seven-character **string** `id` to join [our indices](../indices/) before training. Row positions change across versions.

| Partition | Archived v3 IDs | Reported in the paper |
| --- | ---: | ---: |
| Train | 1,025,044 | 1,036,738 |
| Validation | 27,078 | 20,000 |
| Test | 24,616 | 20,000 |

The curated subset contains **562,263** v3 training IDs. The exact paper validation and test selections remain unresolved. Report results from these indices as **archive v3**. The separate 20,000-image human verification study falls entirely within training.

## Run locally

Use Python 3.10+ from the repository root. The tests verify both indices and exercise the image pipeline on generated examples without downloading the dataset.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Download the [verified dataset revision](https://huggingface.co/datasets/mikelmh025/ClothingADC/tree/a631bae0b268288630acc0b248492ff56810d72b) with the Hugging Face CLI. Allow disk space for both the shards and extracted images. Omit `--images data` to build only the manifest from existing shards.

```bash
python -m pip install huggingface_hub
hf download mikelmh025/ClothingADC --repo-type dataset \
  --revision a631bae0b268288630acc0b248492ff56810d72b \
  --include 'data/*.parquet' --local-dir data/hub
python -m adc.prepare --shards data/hub/data --images data
```

Run a short training check, then reload the selected checkpoint for validation.

```bash
python -m adc.train --root data --out runs/check --scratch --limit 16 --batch 8 --epochs 1
python -m adc.train --root data --out runs/check-val --evaluate runs/check/best.pt --limit 16 --batch 8
```

## Compare training sets

Keep the loss fixed to isolate the effect of filtering. Choose a fresh output directory for each run.

```bash
python -m adc.train --root data --recipe ce --out runs/full
python -m adc.train --root data --recipe ce --curated --out runs/filtered
python -m adc.train --root data --recipe taylor --curated --out runs/taylor
python -m adc.train --root data --evaluate runs/filtered/best.pt --split test --out runs/test
```

Both recipes start from ImageNet-1K V1 weights and run 20 epochs by default. Training saves the best validation top-1 checkpoint and a JSONL history. Evaluation writes cross-entropy, top-1 accuracy and a CSV with each ID, target, prediction and 12 class probabilities.

| Recipe | Optimizer | Initial LR | Batch | StepLR |
| --- | --- | ---: | ---: | --- |
| CE | SGD, momentum 0.9 | 0.01 | 64 | ×0.8 every 2 epochs |
| TaylorCE, order 20 | Adam | 0.001 | 256 | ×0.1 every 10 epochs |

These are modernized implementations of two submission recipes. See the [verification record](archive.md#verification) for the checks performed and limitations.

## Class counts

Each row counts unique archive v3 training IDs. Membership in the filtered set comes from `curated-train.parquet`.

| Class | Full | Curated | Retained |
| --- | ---: | ---: | ---: |
| Vest | 85,922 | 54,366 | 63.3% |
| Underwear | 86,149 | 52,637 | 61.1% |
| Suit | 85,516 | 50,583 | 59.2% |
| Windbreaker | 85,680 | 50,506 | 58.9% |
| Shawl | 85,250 | 49,657 | 58.2% |
| Jacket | 84,639 | 48,187 | 56.9% |
| Sweater | 85,353 | 46,653 | 54.7% |
| Hoodie | 85,711 | 45,340 | 52.9% |
| Dress | 84,985 | 43,529 | 51.2% |
| Shirt | 85,181 | 41,272 | 48.5% |
| Knitwear | 85,172 | 40,236 | 47.2% |
| T-shirt | 85,486 | 39,297 | 46.0% |

## Attribution

Please cite [Minghao Liu et al., *Automatic Dataset Construction (ADC)*, 2024](https://arxiv.org/abs/2408.11338) using the [BibTeX entry](citation.bib). The filtered index preserves the archived Docta/CE selection. See [Docta](https://github.com/Docta-ai/docta) for the upstream curation implementation.

The [dataset card](https://huggingface.co/datasets/mikelmh025/ClothingADC) describes the dataset terms. Source images retain their original terms. This repository contains code and two ID tables. It excludes images, checkpoints and individual annotation records. Code licensing is pending review.
