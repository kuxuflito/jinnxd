#!/usr/bin/env python3
"""Prepare the independent NGC corpus from the pinned public source files."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


def load_conversion(root, direction):
    mapping = {}
    for kind in ("Characters", "Phrases"):
        path = root / "opencc/data/dictionary" / f"{direction}{kind}.txt"
        for line in path.read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#"):
                source, targets = line.split("\t")
                mapping[source] = targets.split()[0]
    lengths = sorted({len(source) for source in mapping}, reverse=True)

    def convert(text):
        output = []
        position = 0
        while position < len(text):
            for length in lengths:
                source = text[position:position + length]
                if len(source) == length and source in mapping:
                    output.append(mapping[source])
                    position += length
                    break
            else:
                output.append(text[position])
                position += 1
        return "".join(output)

    return convert


def prepare(sources, output):
    records = json.loads((output / "sources.json").read_text(encoding="utf-8"))
    for name, record in records.items():
        data = (sources / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != record["sha256"]:
            raise ValueError(f"source differs from pinned input: {name}")

    unicode = {}
    lowercase = {}
    unsegmented_ranges = []
    range_start = None
    for line in (sources / "unicode/UnicodeData.txt").read_text(encoding="utf-8").splitlines():
        fields = line.split(";")
        scalar = chr(int(fields[0], 16))
        unicode[scalar] = fields
        if fields[1].endswith(", First>"):
            range_start = ord(scalar)
        elif fields[1].endswith(", Last>") and range_start is not None:
            if "CJK" in fields[1] or "Hangul" in fields[1]:
                unsegmented_ranges.append((range_start, ord(scalar)))
            range_start = None
        if fields[13]:
            lowercase[scalar] = chr(int(fields[13], 16))
    for line in (sources / "unicode/SpecialCasing.txt").read_text(encoding="utf-8").splitlines():
        fields = [part.strip() for part in line.split("#")[0].split(";")]
        if len(fields) >= 5 and not fields[4]:
            scalar = chr(int(fields[0], 16))
            mapped = "".join(chr(int(code, 16)) for code in fields[1].split())
            lowercase[scalar] = mapped if len(mapped) == 1 else scalar

    def lower(text):
        return "".join(lowercase.get(scalar, scalar) for scalar in text)

    def unsegmented(text):
        return any(any(start <= ord(scalar) <= end for start, end in unsegmented_ranges)
                   or any(part in unicode.get(scalar, ["", ""])[1]
                       for part in ("CJK UNIFIED", "CJK COMPATIBILITY",
                                    "HIRAGANA", "KATAKANA", "HANGUL"))
                   for scalar in text)

    # The index is the guest region bit, independent of application languages.
    regions = [
        ("ja",), ("en",), ("fr", "fr-CA-u-sd-caqc"), ("es",),
        ("en",), ("fr",), ("de",), ("it",), ("es",), ("nl",),
        ("ko",), ("zh-simplified",), ("pt",), ("ru",), ("pt",),
        ("zh-traditional",),
    ]
    corpora = {}
    for language in {name for group in regions for name in group
                     if not name.startswith("zh-")} | {"zh"}:
        corpora[language] = {lower(line.strip()) for line in
                            (sources / "ldnoobw" / language).read_text(encoding="utf-8").splitlines()
                            if line.strip()}
    conversions = []
    for name, direction in (("zh-simplified", "TS"), ("zh-traditional", "ST")):
        convert = load_conversion(sources, direction)
        converted = {lower(convert(term)) for term in corpora["zh"]}
        corpora[name] = corpora["zh"] | converted
        conversions.extend({"region": name, "source": term, "converted": lower(convert(term))}
                           for term in sorted(corpora["zh"]) if lower(convert(term)) != term)

    terms = defaultdict(int)
    counts = []
    for bit, languages in enumerate(regions):
        selected = set().union(*(corpora[name] for name in languages))
        counts.append(len(selected))
        for term in selected:
            boundary = "substring" if bit in (0, 10, 11, 15) and unsegmented(term) else "both"
            if not term or any(character in term for character in "\t\r\n\0"):
                raise ValueError("term cannot be represented in the corpus")
            terms[boundary, term] |= 1 << bit
    common = ("clusterfuck", "motherfucker")
    if not all(term in corpora["en"] for term in common):
        raise ValueError("common entry missing from its attributed source")
    lines = [f"common\tboth\t{term}\n" for term in common]
    lines.extend(f"{mask:04x}\t{boundary}\t{term}\n"
                 for (boundary, term), mask in sorted(terms.items()))
    (output / "terms.tsv").write_text("".join(lines), encoding="utf-8", newline="\n")

    similar = {}
    for line in (sources / "unicode/confusables.txt").read_text(encoding="utf-8").splitlines():
        fields = [part.strip() for part in line.split("#")[0].split(";")]
        if len(fields) < 3:
            continue
        source = "".join(chr(int(code, 16)) for code in fields[0].split())
        target = lower("".join(chr(int(code, 16)) for code in fields[1].split()))
        if len(source) != 1 or ord(source) > 0xffff or lower(source) != source:
            continue
        data = unicode.get(source, ["", "", ""])
        if (data[2].startswith("L") and any(name in data[1] for name in ("GREEK", "CYRILLIC"))
                and len(target) == 1 and "a" <= target <= "z" and source != target):
            similar[source] = target
    if not similar or not all(counts):
        raise ValueError("profile has no effective entries")
    (output / "similar.tsv").write_text("".join(f"{source}\t{target}\n"
                                              for source, target in sorted(similar.items())),
                                       encoding="utf-8", newline="\n")
    return {"region_terms": counts, "common_terms": len(common),
            "term_rows": len(lines), "similar_pairs": len(similar),
            "chinese_conversions": conversions}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    arguments = parser.parse_args()
    report = prepare(arguments.sources, arguments.output)
    arguments.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                encoding="utf-8", newline="\n")
