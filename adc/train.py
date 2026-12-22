"""Train a ResNet-50 on Clothing-ADC or evaluate a saved checkpoint."""

import argparse
import csv
import json
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from . import CLASSES, SPLITS, require
from .prepare import align, unique_ids

# batch size, learning rate, StepLR period and decay from Clothing1MPP.
RECIPES = {"ce": (64, 0.01, 2, 0.8), "taylor": (256, 0.001, 10, 0.1)}


def select(table, split, curated=False, exclude=None):
    mask = pc.equal(table["archive_split"], split)
    if split == "train":
        if curated:
            mask = pc.and_(mask, table["curated"])
        if exclude is not None:
            mask = pc.and_(mask, pc.invert(pc.is_in(table["id"], value_set=exclude)))
    subset = table.filter(mask)
    require(len(subset) > 0, f"Empty {split} split")
    return subset


class Clothing(Dataset):
    def __init__(self, root, rows, augment):
        self.root = root
        self.ids = rows["id"].combine_chunks()
        self.targets = pc.index_in(rows["class"], value_set=pa.array(CLASSES))
        require(not self.targets.null_count, "Unknown category")
        ops = [transforms.Resize((256, 256))]
        if augment:
            ops.extend(
                [
                    transforms.RandomCrop(256, padding=4),
                    transforms.RandomHorizontalFlip(),
                ]
            )
        self.transform = transforms.Compose(
            [
                *ops,
                transforms.ToTensor(),
                transforms.Normalize(
                    (0.6959, 0.6537, 0.6371), (0.3113, 0.3192, 0.3214)
                ),
            ]
        )

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        uid = self.ids[i].as_py()
        path = self.root / "images" / uid[:3] / f"{uid}.png"
        if not path.is_file():
            path = path.with_suffix(".jpg")
        with Image.open(path) as im:
            x = self.transform(im.convert("RGB"))
        return x, self.targets[i].as_py(), uid


def taylor_ce(logits, target):
    q = 1 - logits.softmax(1).gather(1, target[:, None])
    return sum(q.pow(k) / k for k in range(1, 21)).mean()


def epoch(net, loader, device, criterion, optimizer=None, writer=None):
    training = optimizer is not None
    net.train(training)
    total = hits = loss_sum = 0
    with torch.set_grad_enabled(training):
        for x, y, ids in loader:
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = net(x)
            loss = criterion(logits, y)
            require(torch.isfinite(loss).item(), "Nonfinite loss")
            if training:
                loss.backward()
                optimizer.step()
            pred = logits.argmax(1)
            hits += (pred == y).sum().item()
            total += len(y)
            loss_sum += loss.item() * len(y)
            if writer:
                probs = logits.softmax(1).cpu().tolist()
                for uid, label, guess, scores in zip(
                    ids, y.tolist(), pred.tolist(), probs
                ):
                    writer.writerow([uid, CLASSES[label], CLASSES[guess], *scores])
    return {"n": total, "loss": loss_sum / total, "top1": hits / total}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=Path("work/manifest.parquet"))
    p.add_argument("--out", type=Path, required=True, help="New output directory")
    p.add_argument("--recipe", choices=RECIPES, default="ce")
    p.add_argument("--curated", action="store_true")
    p.add_argument("--exclude", type=Path, help="Parquet IDs to withhold from training")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--scratch", action="store_true", help="Skip ImageNet weights")
    p.add_argument(
        "--limit", type=int, help="Smoke test only. Random examples per split"
    )
    p.add_argument(
        "--evaluate", type=Path, help="Checkpoint to evaluate without training"
    )
    p.add_argument("--split", choices=SPLITS[1:], default="validation")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    if not a.evaluate and a.split == "test":
        p.error("Test evaluation requires --evaluate")
    if (
        a.epochs < 1
        or (a.limit is not None and a.limit < 1)
        or (a.batch is not None and a.batch < 1)
    ):
        p.error("epochs, batch and limit must be positive")
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    batch, lr, step, gamma = RECIPES[a.recipe]
    table = pq.read_table(a.manifest)
    unique_ids(table)
    exclude = None
    if a.exclude:
        withheld = pq.read_table(a.exclude, columns=["id"])
        unique_ids(withheld)
        exclude = withheld["id"]
        require(
            align(table, exclude)["archive_split"].unique().to_pylist() == ["train"],
            "Expected training IDs to withhold",
        )

    def loader(split):
        train = split == "train"
        rows = select(table, split, a.curated, exclude)
        if a.limit:
            rows = rows.take(random.sample(range(len(rows)), min(len(rows), a.limit)))
        return DataLoader(
            Clothing(a.root, rows, train),
            batch_size=a.batch or batch,
            shuffle=train,
            num_workers=a.workers,
        )

    val = loader(a.split)
    weights = None if a.scratch or a.evaluate else models.ResNet50_Weights.IMAGENET1K_V1
    net = models.resnet50(weights=weights)
    net.fc = nn.Linear(net.fc.in_features, len(CLASSES))
    net.to(a.device)
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "options.json").write_text(json.dumps(vars(a), default=str, indent=2))
    if a.evaluate:
        saved = torch.load(a.evaluate, map_location="cpu", weights_only=True)
        require(saved["classes"] == CLASSES, "Class order mismatch")
        net.load_state_dict(saved["model"])
        with (a.out / "predictions.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "target", "prediction", *CLASSES])
            stats = epoch(net, val, a.device, nn.CrossEntropyLoss(), writer=w)
        print(stats)
        (a.out / "metrics.json").write_text(json.dumps(stats))
        return
    train = loader("train")
    if a.recipe == "ce":
        opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
        criterion = nn.CrossEntropyLoss()
    else:
        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=5e-4)
        criterion = taylor_ce
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=step, gamma=gamma)
    best = -1
    for i in range(1, a.epochs + 1):
        stats = {
            "epoch": i,
            "lr": sched.get_last_lr()[0],
            "train": epoch(net, train, a.device, criterion, opt),
            "validation": epoch(net, val, a.device, nn.CrossEntropyLoss()),
        }
        print(stats, flush=True)
        with (a.out / "metrics.jsonl").open("a") as f:
            print(json.dumps(stats), file=f)
        if stats["validation"]["top1"] > best:
            best = stats["validation"]["top1"]
            torch.save(
                {"classes": CLASSES, "model": net.state_dict(), "epoch": i},
                a.out / "best.pt",
            )
        sched.step()


if __name__ == "__main__":
    main()
