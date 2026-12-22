"""Check the private class-verification export against the archived consensus."""

import argparse
import ast
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import FIELDS, require
from .prepare import mapping

CHOICES = {"Yes": "correct", "No!!!": "incorrect", "No_Sure": "unsure"}


def summarize(values):
    require(
        len(values) == 3 and all(x in CHOICES or x is None for x in values),
        "Expected three class judgments",
    )
    counts = Counter(values)
    result = (
        "correct"
        if counts["Yes"] >= 2
        else "incorrect"
        if counts["No!!!"] >= 2
        else "unsure"
    )
    return {
        "no_selection": counts[None],
        "correct": counts["Yes"],
        "unsure": counts["No_Sure"],
        "incorrect": counts["No!!!"],
        "consensus": result,
    }


def parse(source, items):
    answers = defaultdict(dict)
    for row in csv.DictReader(source):
        prompts = ast.literal_eval(row["Input.input_dict"])
        try:
            reply = json.loads(row["Answer.result"])
        except ValueError:
            reply = ast.literal_eval(row["Answer.result"])
        require(len(prompts) == len(reply["answer"]) == 20, "Incomplete assignment")
        for pos, item in prompts.items():
            idx = int(item["sample_id"])
            require(
                all(item[k] == items[idx][k] for k in FIELDS[1:]), "Prompt mismatch"
            )
            choices = [
                x for x in reply["answer"][f"group{1 + int(pos)}"] if x is not None
            ]
            worker = row["WorkerId"]
            require(
                worker and worker not in answers[idx] and len(choices) <= 1,
                "Repeated or invalid response",
            )
            answers[idx][worker] = choices[0] if choices else None
    require(answers.keys() == items.keys(), "Incomplete coverage")
    return {k: list(v.values()) for k, v in answers.items()}


def reconcile(items, answers, labels):
    require(
        len(labels) == len(items) and {r["id"] for r in labels} == items.keys(),
        "Wrong archive IDs",
    )
    for row in labels:
        idx = row["id"]
        item = items[idx]
        require(
            item["class"] == row["Labels"]
            and all(
                item[k.lower()] == row["attributes"][k]
                for k in ("Color", "Material", "Pattern")
            ),
            "Archived attributes differ",
        )
        values = answers[idx]
        result = summarize(values)
        original = row["truk_results"]
        require(
            Counter(x or "No_Sure" for x in values) == Counter(original["votes"]),
            "Vote mismatch",
        )
        require(
            result["consensus"] == CHOICES[original["aggre_vote"]], "Consensus mismatch"
        )
        yield {"id": item["id"], **result}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("mapping", "responses", "review", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    table = mapping(a.mapping)
    detection = table.filter(pc.equal(table["detection"], 1))
    items = {r["v3"]: r for r in detection.to_pylist()}
    require(
        len(items) == len(detection) == 20000
        and all(r["split"] == "train" for r in items.values()),
        "Wrong detection subset",
    )
    with a.responses.open(newline="") as f:
        answers = parse(f, items)
    with a.review.open() as f:
        labels = json.load(f)["labels"]
    rows = list(reconcile(items, answers, labels))
    a.out.parent.mkdir(exist_ok=True, parents=True)
    pq.write_table(pa.Table.from_pylist(rows).sort_by("id"), a.out, compression="zstd")
    print(
        Counter(r["consensus"] for r in rows),
        sum(r["no_selection"] for r in rows),
        "blank responses",
    )


if __name__ == "__main__":
    main()
