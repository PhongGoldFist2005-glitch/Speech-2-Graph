"""Count relation labels in the CoNLL04 or Re-TACRED manifests."""

import argparse
import csv
import re
from collections import Counter
from pathlib import Path


SPLITS = ("train", "dev", "test")
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "Data"
RELATION_MARKERS = re.compile(r"(<triplet>|<subj>|<obj>)")
NO_RELATION = "no relation"
MANIFESTS = {
    "conll04": {split: f"{split}_conll04_map_new.tsv" for split in SPLITS},
    "re-tacred": {
        "train": "train_re-tacred_new.tsv",
        "dev": "dev_re-tacred_top10.tsv",
        "test": "test_re-tacred_new.tsv",
    },
}


def count_relations(path):
    sentence_count = 0
    counts = Counter()
    with path.open(encoding="utf-8", newline="") as manifest:
        rows = csv.DictReader(manifest, delimiter="\t", quoting=csv.QUOTE_NONE)
        if not rows.fieldnames or "tgt_text" not in rows.fieldnames:
            raise ValueError(f"{path}: missing tgt_text column")

        for row in rows:
            sentence_count += 1
            target = row["tgt_text"]
            if target is None:
                raise ValueError(f"{path}:{rows.line_num}: missing tgt_text field")

            fields = RELATION_MARKERS.split(target)
            for marker, value in zip(fields[1::2], fields[2::2]):
                if marker == "<obj>":
                    label = value.strip()
                    if not label:
                        raise ValueError(f"{path}:{rows.line_num}: empty relation label")
                    counts[label] += 1

    return sentence_count, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=MANIFESTS, default="conll04")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing the manifests for the selected dataset",
    )
    args = parser.parse_args()

    sentence_counts = {}
    counts_by_split = {}
    combined = Counter()
    for split, filename in MANIFESTS[args.dataset].items():
        path = args.data_dir / filename
        try:
            sentence_counts[split], counts_by_split[split] = count_relations(path)
        except (OSError, ValueError, csv.Error) as error:
            parser.exit(1, f"{error}\n")
        combined.update(counts_by_split[split])

    label_width = max(20, max(map(len, combined), default=0) + 2)

    def print_row(label, values):
        print(f"{label:<{label_width}}" + "".join(f"{value:>8}" for value in values))

    def print_label(label):
        split_counts = [counts_by_split[split][label] for split in SPLITS]
        print_row(label, (*split_counts, combined[label]))

    print_row("Relation", (*SPLITS, "total"))
    for label in sorted(combined.keys() - {NO_RELATION}):
        print_label(label)
    relation_totals = [sum(counts_by_split[split].values()) for split in SPLITS]
    if NO_RELATION in combined:
        positive_totals = [
            total - counts_by_split[split][NO_RELATION]
            for split, total in zip(SPLITS, relation_totals)
        ]
        print_row("Positive relations", (*positive_totals, sum(positive_totals)))
        print_label(NO_RELATION)
    total_label = "All entries" if NO_RELATION in combined else "All relations"
    print_row(total_label, (*relation_totals, sum(combined.values())))
    print_row("Sentences", (*sentence_counts.values(), sum(sentence_counts.values())))


if __name__ == "__main__":
    main()
