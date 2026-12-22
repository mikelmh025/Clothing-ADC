<p align="center">
  <img src="docs/figures/clothing.svg" width="100%" alt="Clothing-ADC · Automatic Dataset Construction · 1,076,738 images in 12 clothing classes">
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2408.11338"><b>Paper</b></a> ·
  <a href="https://mikelmh025.github.io/Minghao-web-page/labs/adc/"><b>Project</b></a> ·
  <a href="https://huggingface.co/datasets/mikelmh025/ClothingADC"><b>Dataset</b></a> ·
  <a href="docs/training.md"><b>Training</b></a> ·
  <a href="docs/citation.bib"><b>BibTeX</b></a>
</p>

A search for *dress* can miss a *brown velvet dress with polka dots*. Clothing-ADC uses color, material and pattern to collect more specific examples, then checks their labels.

## What changes after curation?

Curation keeps **562,263 of 1,025,044** training images. Vests and T-shirts start with nearly equal counts, but the curated set contains 15,069 more vests than T-shirts.

<picture>
  <source media="(max-width: 600px)" srcset="docs/figures/retention-mobile.svg">
  <img src="docs/figures/retention.svg" width="100%" alt="Training images retained by class, from 63.3% of vests to 46.0% of T-shirts. The vertical marks show the overall rate of 54.9%.">
</picture>

*Share retained per class. Vertical marks show the overall rate of 54.9%.* · [Counts](docs/training.md#class-counts)

## Train a baseline

[Prepare the images](docs/training.md#run-locally) and compare ResNet-50 with and without filtering. The Hub stores every image under `train`, so we supply [v3 split indices](indices/) that [differ from the paper](docs/training.md#recover-the-training-split).

```bash
python -m adc.train --root data \
  --out runs/full
python -m adc.train --root data \
  --out runs/filtered --curated
```

[Training and evaluation](docs/training.md#compare-training-sets) · [Rebuild image shards](docs/archive.md#rebuild-shards-from-images) · [Verify human votes](docs/archive.md#verify-human-judgments-locally)

---

Minghao Liu et al. · [Automatic Dataset Construction (ADC): Sample Collection, Data Curation, and Beyond](https://arxiv.org/abs/2408.11338) · 2024
