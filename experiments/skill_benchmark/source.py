"""Evidence Inference 2.0. Keep articles and clinical annotations outside the checkout."""
import csv
import io
import re
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

REVISION = "a661e8c14f973398380c8865cf2f27a535aaaf6d"
URL = f"https://codeload.github.com/jayded/evidence-inference/zip/{REVISION}"
PREFIX = f"evidence-inference-{REVISION}/annotations/"
# Hash individual members, not packaging metadata which can change on GitHub.
FINGERPRINT = "7e7a6040f0ed43ecbde2e4390744dacaca9951e39ef8833d92723cb31965151e"
SPLITS = ("train", "validation", "test")
# Only human health trial text retrieval. Exclude microbial, infectious disease and lab topics.
_EXCLUDED = re.compile(
    r"vir(us|al|ion)|bacter|microb|pathogen|infect|vaccin|antibiotic|\bhiv\b|hepatitis|malaria|fungal|"
    r"tuberculo|influenza|parasite|immuniz|sepsis|pneumoni|toxin|bioweapon|biosafety|cell culture|"
    r"gene edit|genom|plasmid|recombinant|cultivat|in vitro|dna sequenc|bioreactor", re.I,
)


@dataclass(frozen=True)
class Prompt:
    id: str
    article: str
    intervention: str
    comparator: str
    outcome: str


@dataclass(frozen=True)
class Example:
    prompt: Prompt
    # Half-open character intervals. No gold answers are supplied to retrieval.
    gold: tuple[tuple[int, int], ...]


def validate_splits(splits: dict[str, set[str]]) -> None:
    seen = set()
    for key in SPLITS:
        if not splits[key] or seen.intersection(splits[key]):
            raise ValueError("Missing split or overlapping article IDs")
        seen.update(splits[key])


def verified_span(text: str, row: dict) -> tuple[int, int] | None:
    if row["Valid Label"] != "True" or row["Valid Reasoning"] != "True":
        return None
    start, end = int(row["Evidence Start"]), int(row["Evidence End"])
    quote = row["Annotations"].strip()
    if not quote or not 0 <= start <= end <= len(text):
        return None
    # The upstream annotation file contains BOTH inclusive and exclusive ends.
    # Accept only literal content at the supplied position, never fuzzy matching.
    for stop in (end + 1, end):
        if stop <= len(text) and text[start:stop].strip() == quote:
            left = start + text[start:stop].index(quote)
            return left, left + len(quote)
    return None


def fingerprint(z: zipfile.ZipFile) -> str:
    members = [name[len(PREFIX):] for name in z.namelist()
               if name.startswith(PREFIX + "txt_files/") and name.endswith(".txt")]
    members += ["prompts_merged.csv", "annotations_merged.csv", "README.md"]
    members += [f"splits/{s}_article_ids.txt" for s in SPLITS]
    digest = sha256()
    for name in sorted(members):
        digest.update((name + "\n").encode() + sha256(z.read(PREFIX + name)).digest())
    return digest.hexdigest()


class Dataset:
    def __init__(self, archive: Path):
        self.archive = archive
        with zipfile.ZipFile(archive) as z:
            if fingerprint(z) != FINGERPRINT:
                raise ValueError("Unexpected source contents")

            def read(name):
                return z.read(PREFIX + name).decode("utf-8-sig")

            self.splits = {s: set(read(f"splits/{s}_article_ids.txt").splitlines()) for s in SPLITS}
            validate_splits(self.splits)
            flags = read("README.md").split("### Incorrect:", 1)[1]
            self.flagged = set(re.findall(r"\d+", flags))
            self.prompts = defaultdict(list)
            self.annotations = defaultdict(list)
            for row in csv.DictReader(io.StringIO(read("prompts_merged.csv"))):
                p = Prompt(row["PromptID"], row["PMCID"], row["Intervention"], row["Comparator"], row["Outcome"])
                self.prompts[p.article].append(p)
            for row in csv.DictReader(io.StringIO(read("annotations_merged.csv"))):
                self.annotations[(row["PMCID"], row["PromptID"])].append(row)

    def articles(self, split: str, counts: Counter):
        seen = set()
        with zipfile.ZipFile(self.archive) as z:
            for aid in sorted(self.splits[split]):
                prompts = self.prompts[aid]
                counts["raw_prompts"] += len(prompts)
                if not prompts:
                    continue
                text = z.read(f"{PREFIX}txt_files/PMC{aid}.txt").decode("utf-8")
                if _EXCLUDED.search(text.partition("\n")[0]):
                    counts["excluded_topic"] += len(prompts)
                    continue
                valid = []
                for p in prompts:
                    fields = (p.intervention, p.comparator, p.outcome)
                    key = (aid, *(s.casefold().strip() for s in fields))
                    if p.id in self.flagged or not all(s.strip() for s in fields):
                        counts["flagged_or_missing"] += 1
                    elif _EXCLUDED.search(" ".join(fields)):
                        counts["excluded_topic"] += 1
                    elif key in seen:
                        counts["duplicate"] += 1
                    else:
                        spans = {span for row in self.annotations[aid, p.id]
                                 if (span := verified_span(text, row))}
                        if not spans:
                            counts["no_verified_exact_span"] += 1
                            continue
                        seen.add(key)
                        valid.append(Example(p, tuple(sorted(spans))))
                if valid:
                    counts["included_articles"] += 1
                    counts["included_prompts"] += len(valid)
                    yield text, valid
