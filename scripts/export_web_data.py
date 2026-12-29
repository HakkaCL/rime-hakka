#!/usr/bin/env python3
"""Export rime-hakka dictionaries to the compact HKD1 web data format.

The web engine does not use librime, YAML, or WASM at runtime.  This script
performs the data-side compilation:

  *.dict.yaml + *_common.dict.yaml + *_frag.dict.yaml + *.schema.yaml + *.gram
      -> manifest.json + hakka_<dialect>.bin
         + hakka_<dialect>.spellings.json (+ hakka_<dialect>.gram)

The binary format is documented in `rime-hakka-web/docs/data-format.md`.

Examples:
    python3 scripts/export_web_data.py --dialect huiyang --out /tmp/web-data
    python3 scripts/export_web_data.py --all --out ../rime-hakka-web/apps/web/public/data
    python3 scripts/export_web_data.py --all --no-grammar --verify
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import subprocess
import sys
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

try:
    import yaml
except ImportError as exc:  # pragma: no cover - environment guard
    raise SystemExit(
        "PyYAML is required: python3 -m pip install pyyaml"
    ) from exc

MAGIC = b"HKD1"
FORMAT = "hakka-web-data/1"
FORMAT_VERSION = 1
HEADER = struct.Struct("<4sHHIIHIHI")

FLAG_TONES = 1 << 0
FLAG_TEXT_ID_32 = 1 << 1
FLAG_COMMON = 1 << 2
FLAG_ABBREV = 1 << 3

TONE_RE = re.compile(r"[0-8]+$")
RULE_RE = re.compile(r"^(derive|xform|erase|abbrev)$")


@dataclass
class SourceEntry:
    text: str
    code: str
    weight: int
    is_common: bool = False
    is_frag: bool = False


@dataclass
class WebEntry:
    text: str
    toned_code: str
    toneless_code: str
    weight: int
    is_common: bool = False
    is_frag: bool = False


@dataclass
class DialectBuild:
    dialect_id: str
    slug: str
    config: dict[str, Any]
    entries: list[WebEntry]
    buckets: list[tuple[tuple[int, ...], list[WebEntry]]]
    syllables: list[str]
    texts: list[str]
    tone_patterns: list[str]
    variants: list[tuple[str, int]]
    spelling_meta: dict[tuple[str, int], int]
    binary: bytes
    stats: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Dictionary and schema parsing


def strip_tone(syllable: str) -> str:
    return TONE_RE.sub("", syllable.strip())


def tone_of(syllable: str) -> str:
    match = TONE_RE.search(syllable.strip())
    return match.group(0) if match else "0"


def parse_dict(path: Path, is_common: bool, is_frag: bool = False) -> list[SourceEntry]:
    entries: list[SourceEntry] = []
    in_body = False
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not in_body:
            if line == "...":
                in_body = True
            continue
        if not line or line.startswith("#") or line == "...":
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        text, code = parts[0].strip(), parts[1].strip()
        try:
            weight = int(parts[2])
        except ValueError:
            continue
        if not text or not code:
            continue
        entries.append(SourceEntry(text, code, weight, is_common, is_frag))
    return entries


def tone_pattern(code: str) -> str:
    return "".join(tone_of(syllable) for syllable in code.split())


def merge_entries(entries: Iterable[SourceEntry]) -> list[WebEntry]:
    source = list(entries)
    native_keys: set[tuple[str, str]] = set()
    core_keys: set[tuple[str, str]] = set()
    for entry in source:
        if entry.is_common:
            continue
        toneless = " ".join(strip_tone(s) for s in entry.code.split())
        key = (toneless, entry.text)
        native_keys.add(key)
        if not entry.is_frag:
            core_keys.add(key)

    best: dict[tuple[str, str], WebEntry] = {}
    for entry in source:
        syllables = entry.code.split()
        if not syllables:
            continue
        # Rime's script_translator ignores multi-character entries whose code
        # length does not match the number of characters.  Single characters
        # are kept as-is.
        if len(entry.text) != 1 and len(entry.text) != len(syllables):
            continue
        toneless = " ".join(strip_tone(s) for s in syllables)
        if not all(toneless.split()):
            continue
        key = (toneless, entry.text)
        is_common = key not in native_keys
        is_frag = (not is_common) and (key not in core_keys)
        previous = best.get(key)
        if previous is None:
            best[key] = WebEntry(
                entry.text, entry.code, toneless, entry.weight, is_common, is_frag
            )
        else:
            if entry.weight > previous.weight:
                previous.weight = entry.weight
                previous.toned_code = entry.code
            previous.is_common = previous.is_common and is_common
            previous.is_frag = previous.is_frag and is_frag

    return sorted(
        best.values(), key=lambda item: (-item.weight, item.text, item.toneless_code)
    )


def load_algebra(schema_path: Path) -> list[str]:
    schema = yaml.safe_load(schema_path.read_text(encoding="utf-8")) or {}
    algebra = (schema.get("speller") or {}).get("algebra") or []
    return [str(line) for line in algebra]


def parse_rule(rule: str) -> tuple[str, re.Pattern[str], str]:
    parts = rule.split("/")
    if len(parts) != 4 or parts[3] != "":
        raise ValueError(f"unsupported algebra rule: {rule!r}")
    op, pattern, replacement = parts[0], parts[1], parts[2]
    if not RULE_RE.match(op):
        raise ValueError(f"unsupported algebra operation: {rule!r}")
    python_replacement = re.sub(
        r"\$(\d+)", lambda match: "\\" + match.group(1), replacement
    )
    return op, re.compile(pattern), python_replacement


def apply_algebra(
    toned_syllable: str, rules: Sequence[tuple[str, re.Pattern[str], str]], include_abbrev: bool
) -> dict[str, int]:
    """Return spelling -> number of abbreviation rules applied.

    This mirrors librime's spelling properties: derive/xform stay normal
    (credibility 0), while each abbrev application adds log(0.5) credibility.
    """
    spellings: dict[str, int] = {toned_syllable: 0}
    for op, pattern, replacement in rules:
        if op == "derive":
            additions: dict[str, int] = {}
            for spelling, count in spellings.items():
                if pattern.search(spelling):
                    derived = pattern.sub(replacement, spelling)
                    additions[derived] = min(additions.get(derived, count), count)
            for spelling, count in additions.items():
                spellings[spelling] = min(spellings.get(spelling, count), count)
        elif op == "xform":
            transformed: dict[str, int] = {}
            for spelling, count in spellings.items():
                value = (
                    pattern.sub(replacement, spelling)
                    if pattern.search(spelling)
                    else spelling
                )
                transformed[value] = min(transformed.get(value, count), count)
            spellings = transformed
        elif op == "erase":
            spellings = {
                spelling: count
                for spelling, count in spellings.items()
                if not pattern.search(spelling)
            }
        elif op == "abbrev" and include_abbrev:
            additions = {}
            for spelling, count in spellings.items():
                if pattern.search(spelling):
                    abbreviated = pattern.sub(replacement, spelling)
                    additions[abbreviated] = min(
                        additions.get(abbreviated, count + 1), count + 1
                    )
            for spelling, count in additions.items():
                spellings[spelling] = min(spellings.get(spelling, count), count)
    result: dict[str, int] = {}
    for spelling, count in spellings.items():
        spelling = strip_tone(spelling)
        if spelling:
            result[spelling] = min(result.get(spelling, count), count)
    return result


def build_variant_rows(
    entries: Sequence[WebEntry],
    rules: Sequence[tuple[str, re.Pattern[str], str]],
    syllable_ids: dict[str, int],
    include_abbrev: bool,
) -> tuple[list[tuple[str, int]], dict[tuple[str, int], int]]:
    toned_syllables = sorted(
        {syllable for entry in entries for syllable in entry.toned_code.split()}
    )
    counts: dict[tuple[str, int], int] = {}
    for toned in toned_syllables:
        canonical = strip_tone(toned)
        if not canonical:
            continue
        syllable_id = syllable_ids.get(canonical)
        if syllable_id is None:
            raise ValueError(f"canonical syllable not in table: {canonical!r}")
        for spelling, count in apply_algebra(toned, rules, include_abbrev).items():
            key = (spelling, syllable_id)
            counts[key] = min(counts.get(key, count), count)
        key = (canonical, syllable_id)
        counts[key] = 0
    rows = sorted(counts, key=lambda item: (item[0], item[1]))
    return rows, counts


# ---------------------------------------------------------------------------
# Binary serialization


def encode_varint(value: int) -> bytes:
    if value < 0:
        raise ValueError("varint cannot encode negative values")
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def build_dialect(
    dialect_id: str,
    repo_root: Path,
    include_common: bool,
    include_abbrev: bool,
    config: dict[str, Any],
    include_frag: bool = True,
) -> DialectBuild:
    dict_path = repo_root / f"{dialect_id}.dict.yaml"
    common_path = repo_root / f"{dialect_id}_common.dict.yaml"
    frag_path = repo_root / f"{dialect_id}_frag.dict.yaml"
    schema_path = repo_root / f"{dialect_id}.schema.yaml"
    if not dict_path.exists():
        raise FileNotFoundError(dict_path)
    if not schema_path.exists():
        raise FileNotFoundError(schema_path)

    raw: list[SourceEntry] = parse_dict(dict_path, is_common=False, is_frag=False)
    if include_common and common_path.exists():
        raw.extend(parse_dict(common_path, is_common=True, is_frag=False))
    if include_frag and frag_path.exists():
        raw.extend(parse_dict(frag_path, is_common=False, is_frag=True))
    entries = merge_entries(raw)
    if not entries:
        raise ValueError(f"{dialect_id}: no entries after merge")

    rules = [parse_rule(rule) for rule in load_algebra(schema_path)]

    syllables = sorted({s for entry in entries for s in entry.toneless_code.split()})
    texts = sorted({entry.text for entry in entries})
    tone_patterns = sorted({tone_pattern(entry.toned_code) for entry in entries})
    syllable_ids = {value: index for index, value in enumerate(syllables)}
    text_ids = {value: index for index, value in enumerate(texts)}
    tone_ids = {value: index for index, value in enumerate(tone_patterns)}
    variants, spelling_meta = build_variant_rows(
        entries, rules, syllable_ids, include_abbrev
    )

    grouped: dict[tuple[int, ...], list[WebEntry]] = {}
    for entry in entries:
        key = tuple(syllable_ids[s] for s in entry.toneless_code.split())
        grouped.setdefault(key, []).append(entry)
    buckets = sorted(grouped.items(), key=lambda item: item[0])
    for _, bucket_entries in buckets:
        bucket_entries.sort(key=lambda item: (-item.weight, item.text))

    flags = 0
    if tone_patterns:
        flags |= FLAG_TONES
    if len(texts) > 0xFFFF:
        flags |= FLAG_TEXT_ID_32
    if any(entry.is_common for entry in entries):
        flags |= FLAG_COMMON
    if include_abbrev:
        flags |= FLAG_ABBREV

    text_id_32 = bool(flags & FLAG_TEXT_ID_32)
    text_id_fmt = "<I" if text_id_32 else "<H"

    payload = bytearray()
    payload += HEADER.pack(
        MAGIC,
        FORMAT_VERSION,
        flags,
        len(entries),
        len(buckets),
        len(syllables),
        len(texts),
        len(tone_patterns),
        len(variants),
    )

    for syllable in syllables:
        encoded = syllable.encode("utf-8")
        if not encoded or len(encoded) > 0xFF:
            raise ValueError(f"{dialect_id}: bad syllable {syllable!r}")
        payload.append(len(encoded))
        payload += encoded

    for text in texts:
        encoded = text.encode("utf-8")
        if not encoded or len(encoded) > 0xFF:
            raise ValueError(f"{dialect_id}: bad text length for {text!r}")
        payload.append(len(encoded))
        payload += encoded

    for pattern in tone_patterns:
        encoded = pattern.encode("ascii")
        if len(encoded) > 0xFF:
            raise ValueError(f"{dialect_id}: bad tone pattern {pattern!r}")
        payload.append(len(encoded))
        payload += encoded

    for spelling, syllable_id in variants:
        encoded = spelling.encode("utf-8")
        if not encoded or len(encoded) > 0xFF:
            raise ValueError(f"{dialect_id}: bad variant {spelling!r}")
        payload.append(len(encoded))
        payload += encoded
        payload += struct.pack("<H", syllable_id)

    flat_entries: list[WebEntry] = []
    for key, bucket_entries in buckets:
        if len(key) > 0xFF:
            raise ValueError(f"{dialect_id}: bucket too long: {key}")
        payload.append(len(key))
        for syllable_id in key:
            payload += struct.pack("<H", syllable_id)
        if len(bucket_entries) > 0xFFFF:
            raise ValueError(f"{dialect_id}: too many entries in bucket {key}")
        payload += struct.pack("<H", len(bucket_entries))
        flat_entries.extend(bucket_entries)

    for entry in flat_entries:
        payload += struct.pack(text_id_fmt, text_ids[entry.text])
        if tone_patterns:
            payload += struct.pack("<H", tone_ids[tone_pattern(entry.toned_code)])
        payload += encode_varint(entry.weight)

    if flags & FLAG_COMMON:
        bitset = bytearray((len(flat_entries) + 7) // 8)
        for index, entry in enumerate(flat_entries):
            if entry.is_common:
                bitset[index >> 3] |= 1 << (index & 7)
        payload += bitset

    checksum = zlib.crc32(payload) & 0xFFFFFFFF
    payload += struct.pack("<I", checksum)

    stats = {
        "entries": len(entries),
        "buckets": len(buckets),
        "syllables": len(syllables),
        "texts": len(texts),
        "tonePatterns": len(tone_patterns),
        "variants": len(variants),
        "commonEntries": sum(1 for entry in entries if entry.is_common),
        "fragEntries": sum(1 for entry in entries if entry.is_frag),
        "bytes": len(payload),
        "checksum": f"{checksum:08x}",
    }
    return DialectBuild(
        dialect_id=dialect_id,
        slug=str(config.get("slug") or dialect_id.removeprefix("hakka_")),
        config=config,
        entries=entries,
        buckets=buckets,
        syllables=syllables,
        texts=texts,
        tone_patterns=tone_patterns,
        variants=variants,
        spelling_meta=spelling_meta,
        binary=bytes(payload),
        stats=stats,
    )


# ---------------------------------------------------------------------------
# Reference parser and decoder (used for verification and parity fixtures)


class BinaryReader:
    def __init__(self, data: bytes):
        self.data = data
        self.offset = 0

    def read(self, size: int) -> bytes:
        if self.offset + size > len(self.data):
            raise ValueError("unexpected end of HKD1 data")
        value = self.data[self.offset : self.offset + size]
        self.offset += size
        return value

    def u8(self) -> int:
        return self.read(1)[0]

    def u16(self) -> int:
        return struct.unpack("<H", self.read(2))[0]

    def u32(self) -> int:
        return struct.unpack("<I", self.read(4))[0]

    def varint(self) -> int:
        shift = 0
        value = 0
        while True:
            byte = self.u8()
            value |= (byte & 0x7F) << shift
            if not byte & 0x80:
                return value
            shift += 7
            if shift > 63:
                raise ValueError("varint too long")


def parse_binary(data: bytes) -> dict[str, Any]:
    if len(data) < HEADER.size + 4:
        raise ValueError("HKD1 data too short")
    payload = data[:-4]
    expected_crc = struct.unpack("<I", data[-4:])[0]
    actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
    if expected_crc != actual_crc:
        raise ValueError(
            f"checksum mismatch: expected {expected_crc:08x}, got {actual_crc:08x}"
        )

    (
        magic,
        version,
        flags,
        entry_count,
        bucket_count,
        syllable_count,
        text_count,
        tone_count,
        variant_count,
    ) = HEADER.unpack_from(data, 0)
    if magic != MAGIC:
        raise ValueError(f"bad magic: {magic!r}")
    if version != FORMAT_VERSION:
        raise ValueError(f"unsupported format version: {version}")

    reader = BinaryReader(data)
    reader.offset = HEADER.size

    syllables: list[str] = []
    for _ in range(syllable_count):
        syllables.append(reader.read(reader.u8()).decode("utf-8"))

    texts: list[str] = []
    for _ in range(text_count):
        texts.append(reader.read(reader.u8()).decode("utf-8"))

    tone_patterns: list[str] = []
    for _ in range(tone_count):
        tone_patterns.append(reader.read(reader.u8()).decode("ascii"))

    variants: dict[str, list[int]] = {}
    for _ in range(variant_count):
        spelling = reader.read(reader.u8()).decode("utf-8")
        syllable_id = reader.u16()
        variants.setdefault(spelling, []).append(syllable_id)

    raw_buckets: list[dict[str, Any]] = []
    total_entries = 0
    for _ in range(bucket_count):
        length = reader.u8()
        key = tuple(reader.u16() for _ in range(length))
        count = reader.u16()
        raw_buckets.append({"key": key, "count": count, "entries": []})
        total_entries += count
    if total_entries != entry_count:
        raise ValueError(
            f"entry count mismatch: header={entry_count}, buckets={total_entries}"
        )

    text_id_32 = bool(flags & FLAG_TEXT_ID_32)
    has_tones = bool(flags & FLAG_TONES)
    has_common = bool(flags & FLAG_COMMON)
    flat_entries: list[dict[str, Any]] = []
    for bucket in raw_buckets:
        for _ in range(bucket["count"]):
            text_id = reader.u32() if text_id_32 else reader.u16()
            tone_id = reader.u16() if has_tones else -1
            weight = reader.varint()
            entry = {
                "textId": text_id,
                "toneId": tone_id,
                "weight": weight,
                "isCommon": False,
            }
            bucket["entries"].append(entry)
            flat_entries.append(entry)

    if has_common:
        bitset = reader.read((entry_count + 7) // 8)
        for index, entry in enumerate(flat_entries):
            entry["isCommon"] = bool(bitset[index >> 3] & (1 << (index & 7)))

    if reader.offset != len(payload):
        raise ValueError(
            f"trailing data after entry table: {len(payload) - reader.offset} bytes"
        )

    bucket_by_key = {bucket["key"]: index for index, bucket in enumerate(raw_buckets)}
    weight_total = sum(entry["weight"] for entry in flat_entries)
    common_weight_total = sum(
        entry["weight"] for entry in flat_entries if entry["isCommon"]
    )
    return {
        "version": version,
        "flags": flags,
        "syllables": syllables,
        "texts": texts,
        "tonePatterns": tone_patterns,
        "variants": variants,
        "buckets": raw_buckets,
        "bucketByKey": bucket_by_key,
        "entries": flat_entries,
        "weightTotal": weight_total,
        "commonWeightTotal": common_weight_total,
        "entryCount": entry_count,
        "bucketCount": bucket_count,
        "variantCount": variant_count,
    }


K_LOG_TOTAL = 18.420680743952367  # log(1e8)
K_GRAMMAR_PENALTY = -13.815510557964274  # log(1e-6)


def normal_variants(build: DialectBuild) -> dict[str, list[int]]:
    variants: dict[str, list[int]] = {}
    for (spelling, syllable_id), count in build.spelling_meta.items():
        if count == 0:
            variants.setdefault(spelling, []).append(syllable_id)
    return variants


def build_syllable_edges(
    text: str, variants: dict[str, list[int]]
) -> tuple[list[list[tuple[int, int]]], int]:
    normalized = "".join(ch for ch in text.lower() if ch not in " '\t\r\n")
    max_length = max((len(key) for key in variants), default=0)
    edges: list[list[tuple[int, int]]] = [[] for _ in range(len(normalized) + 1)]
    for start in range(len(normalized)):
        for length in range(1, max_length + 1):
            end = start + length
            if end > len(normalized):
                break
            ids = variants.get(normalized[start:end])
            if ids:
                edges[start].extend((end, syllable_id) for syllable_id in ids)
    return edges, len(normalized)


def decode_binary(
    parsed: dict[str, Any],
    text: str,
    include_common: bool = True,
    variants: dict[str, list[int]] | None = None,
) -> dict[str, Any] | None:
    edges, length = build_syllable_edges(text, variants or parsed["variants"])
    if length == 0 or not edges[0]:
        return None

    # Build a trie over bucket syllable sequences once per parsed dictionary.
    trie: dict[str, Any] | None = parsed.get("_trie")
    if trie is None:
        trie = {"children": {}, "bucket": -1}
        for index, bucket in enumerate(parsed["buckets"]):
            node = trie
            for syllable_id in bucket["key"]:
                node = node["children"].setdefault(
                    syllable_id, {"children": {}, "bucket": -1}
                )
            node["bucket"] = index
        parsed["_trie"] = trie

    word_edges: list[list[tuple[int, int]]] = [[] for _ in range(length + 1)]
    for start in range(length):
        if not edges[start]:
            continue
        stack: list[tuple[dict[str, Any], int]] = [(trie, start)]
        while stack:
            node, position = stack.pop()
            if node["bucket"] >= 0:
                word_edges[start].append((position, node["bucket"]))
            for end, syllable_id in edges[position]:
                child = node["children"].get(syllable_id)
                if child is not None:
                    stack.append((child, end))

    dp: list[tuple[float, str] | None] = [None] * (length + 1)
    dp[0] = (0.0, "")
    for start in range(length):
        if dp[start] is None:
            continue
        base_score, base_text = dp[start]  # type: ignore[misc]
        for end, bucket_id in word_edges[start]:
            bucket = parsed["buckets"][bucket_id]
            entry = next(
                (
                    item
                    for item in bucket["entries"]
                    if include_common or not item["isCommon"]
                ),
                None,
            )
            if entry is None:
                continue
            candidate_text = base_text + parsed["texts"][entry["textId"]]
            candidate_score = (
                base_score
                + math.log(max(1, entry["weight"]))
                - K_LOG_TOTAL
                + K_GRAMMAR_PENALTY
            )
            previous = dp[end]
            if (
                previous is None
                or candidate_score > previous[0] + 1e-12
                or (
                    abs(candidate_score - previous[0]) <= 1e-12
                    and candidate_text < previous[1]
                )
            ):
                dp[end] = (candidate_score, candidate_text)

    if dp[length] is None:
        return None
    return {"text": dp[length][1], "score": dp[length][0]}


# ---------------------------------------------------------------------------
# Manifest, fixtures, and verification


def git_commit(repo_root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dialect_manifest(
    build: DialectBuild,
    binary_path: Path,
    spelling_path: Path | None,
    grammar_path: Path | None,
    grammar_config: dict[str, Any] | None,
    repo_root: Path,
) -> dict[str, Any]:
    config = build.config
    spellings = None
    if spelling_path is not None and spelling_path.exists():
        spellings = {
            "file": spelling_path.name,
            "bytes": spelling_path.stat().st_size,
            "sha256": sha256_file(spelling_path),
        }
    grammar = None
    if grammar_path is not None and grammar_path.exists():
        grammar = {
            "file": grammar_path.name,
            "bytes": grammar_path.stat().st_size,
            "sha256": sha256_file(grammar_path),
            "config": grammar_config or {},
        }
    return {
        "id": build.dialect_id,
        "slug": build.slug,
        "name": config.get("name") or build.dialect_id,
        "shortName": config.get("short_name") or build.slug,
        "subgroup": config.get("subgroup") or "",
        "description": config.get("description") or "",
        "tones": config.get("tones") or [],
        "toneValues": config.get("tone_values") or {},
        "features": config.get("features") or {},
        "file": binary_path.name,
        "bytes": binary_path.stat().st_size,
        "sha256": sha256_file(binary_path),
        "spellings": spellings,
        "counts": {
            "entries": build.stats["entries"],
            "buckets": build.stats["buckets"],
            "syllables": build.stats["syllables"],
            "texts": build.stats["texts"],
            "tonePatterns": build.stats["tonePatterns"],
            "variants": build.stats["variants"],
            "commonEntries": build.stats["commonEntries"],
            "fragEntries": build.stats["fragEntries"],
        },
        "grammar": grammar,
    }


def load_gold_probes(repo_root: Path) -> list[dict[str, Any]]:
    path = repo_root / "eval" / "huiyang_gold_probes.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data.get("cases") or [])


def make_parity_fixture(
    builds: Sequence[DialectBuild], repo_root: Path
) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    for build in builds:
        parsed = parse_binary(build.binary)
        variants = normal_variants(build)
        if build.dialect_id == "hakka_huiyang":
            for probe in load_gold_probes(repo_root):
                for clause in probe.get("clauses") or []:
                    input_text = " ".join(clause.get("toneless_syllables") or [])
                    native = decode_binary(
                        parsed, input_text, include_common=False, variants=variants
                    )
                    common = decode_binary(
                        parsed, input_text, include_common=True, variants=variants
                    )
                    cases.append(
                        {
                            "dialect": build.dialect_id,
                            "id": f"gold-{probe.get('id')}",
                            "input": input_text,
                            "gold": clause.get("gold"),
                            "expectedNative": native["text"] if native else None,
                            "expectedCommon": common["text"] if common else None,
                        }
                    )
        # Add a few deterministic examples from the dictionary itself.  These
        # are not linguistic gold, but they exercise segmentation and lookup.
        samples = []
        seen: set[str] = set()
        for entry in build.entries:
            syllables = entry.toneless_code.replace(" ", "")
            if syllables in seen or len(syllables) < 2:
                continue
            seen.add(syllables)
            result = decode_binary(
                parsed, entry.toneless_code, include_common=True, variants=variants
            )
            if result:
                samples.append(
                    {
                        "dialect": build.dialect_id,
                        "id": f"sample-{len(samples) + 1}",
                        "input": entry.toneless_code,
                        "expected": result["text"],
                    }
                )
            if len(samples) >= 8:
                break
        cases.extend(samples)
    return {
        "format": "hakka-web-parity/1",
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "cases": cases,
    }


def verify_build(
    build: DialectBuild, repo_root: Path, quiet: bool = False
) -> list[str]:
    problems: list[str] = []
    parsed = parse_binary(build.binary)
    variants = normal_variants(build)
    if parsed["entryCount"] != len(build.entries):
        problems.append(
            f"{build.dialect_id}: entry count {parsed['entryCount']} != {len(build.entries)}"
        )
    if parsed["bucketCount"] != len(build.buckets):
        problems.append(
            f"{build.dialect_id}: bucket count {parsed['bucketCount']} != {len(build.buckets)}"
        )

    syllable_index = {
        syllable: index for index, syllable in enumerate(build.syllables)
    }
    text_index = {text: index for index, text in enumerate(build.texts)}

    # Every source entry must be reachable through its bucket.
    for entry in build.entries:
        key = tuple(
            syllable_index[syllable]
            for syllable in entry.toneless_code.split()
        )
        bucket_id = parsed["bucketByKey"].get(key)
        if bucket_id is None:
            problems.append(f"{build.dialect_id}: missing bucket for {entry.text}")
            continue
        text_id = text_index[entry.text]
        if not any(
            item["textId"] == text_id and item["weight"] == entry.weight
            for item in parsed["buckets"][bucket_id]["entries"]
        ):
            problems.append(f"{build.dialect_id}: missing entry {entry.text}")

    if build.dialect_id == "hakka_huiyang":
        for probe in load_gold_probes(repo_root):
            for clause in probe.get("clauses") or []:
                input_text = " ".join(clause.get("toneless_syllables") or [])
                result = decode_binary(
                    parsed, input_text, include_common=True, variants=variants
                )
                if not result:
                    problems.append(
                        f"{build.dialect_id}: cannot decode gold probe {probe.get('id')}"
                    )
                    continue
                if not quiet:
                    mark = "OK" if result["text"] == clause.get("gold") else "MISS"
                    print(
                        f"  gold #{probe.get('id')}: expected={clause.get('gold')} "
                        f"got={result['text']} [{mark}]"
                    )
    return problems


# ---------------------------------------------------------------------------
# CLI


def resolve_dialects(
    configs: Sequence[dict[str, Any]],
    selectors: Sequence[str],
    use_all: bool,
) -> list[dict[str, Any]]:
    if use_all:
        return list(configs)
    selected: list[dict[str, Any]] = []
    for selector in selectors:
        normalized = selector.removeprefix("hakka_")
        match = next(
            (
                config
                for config in configs
                if config.get("id") == selector
                or str(config.get("id", "")).removeprefix("hakka_") == normalized
                or config.get("slug") == normalized
            ),
            None,
        )
        if match is None:
            raise SystemExit(f"unknown dialect: {selector}")
        selected.append(match)
    if not selected:
        raise SystemExit("no dialect selected; use --dialect or --all")
    return selected


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="output directory")
    parser.add_argument(
        "--dialect",
        action="append",
        default=[],
        help="dialect id or slug (repeatable)",
    )
    parser.add_argument("--all", action="store_true", help="export all dialects")
    parser.add_argument(
        "--no-common", action="store_true", help="exclude *_common.dict.yaml entries"
    )
    parser.add_argument(
        "--no-frag",
        action="store_true",
        help="exclude *_frag.dict.yaml corpus-mined fragment entries",
    )
    parser.add_argument(
        "--no-grammar", action="store_true", help="do not copy .gram models"
    )
    parser.add_argument(
        "--abbreviations",
        action="store_true",
        help="include Rime abbreviation spellings (larger lattice)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="re-parse the generated binaries and run self-checks",
    )
    parser.add_argument(
        "--fixtures",
        action="store_true",
        help="write parity fixtures for the JavaScript engine",
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parent.parent
    presets_path = repo_root / "presets" / "dialects.yaml"
    presets = yaml.safe_load(presets_path.read_text(encoding="utf-8")) or {}
    configs = list(presets.get("dialects") or [])
    selected = resolve_dialects(configs, args.dialect, args.all)
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    builds: list[DialectBuild] = []
    manifest_dialects: list[dict[str, Any]] = []
    for config in selected:
        dialect_id = str(config["id"])
        schema = yaml.safe_load(
            (repo_root / f"{dialect_id}.schema.yaml").read_text(encoding="utf-8")
        ) or {}
        grammar_config = schema.get("grammar") or {}
        build = build_dialect(
            dialect_id=dialect_id,
            repo_root=repo_root,
            include_common=not args.no_common,
            include_abbrev=args.abbreviations,
            config=config,
            include_frag=not args.no_frag,
        )
        binary_path = out_dir / f"{dialect_id}.bin"
        binary_path.write_bytes(build.binary)
        spelling_path = out_dir / f"{dialect_id}.spellings.json"
        spelling_rows = [
            [spelling, syllable_id, count]
            for (spelling, syllable_id), count in sorted(build.spelling_meta.items())
        ]
        spelling_path.write_text(
            json.dumps(
                {
                    "format": "hakka-web-spellings/1",
                    "dialect": dialect_id,
                    "rows": spelling_rows,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
            + "\n",
            encoding="utf-8",
        )
        grammar_path: Path | None = None
        if not args.no_grammar:
            source_grammar = repo_root / f"{dialect_id}.gram"
            if source_grammar.exists():
                grammar_path = out_dir / f"{dialect_id}.gram"
                grammar_path.write_bytes(source_grammar.read_bytes())
        manifest_dialects.append(
            dialect_manifest(
                build,
                binary_path,
                spelling_path,
                grammar_path,
                grammar_config,
                repo_root,
            )
        )
        builds.append(build)
        if not args.quiet:
            print(
                f"[{dialect_id}] entries={build.stats['entries']:,} "
                f"buckets={build.stats['buckets']:,} "
                f"variants={build.stats['variants']:,} "
                f"bytes={build.stats['bytes']:,} "
                f"crc={build.stats['checksum']}"
            )

    if args.verify:
        problems: list[str] = []
        for build in builds:
            problems.extend(verify_build(build, repo_root, quiet=args.quiet))
        if problems:
            for problem in problems:
                print(f"ERROR: {problem}", file=sys.stderr)
            return 1

    default_dialect = next(
        (
            str(config["id"])
            for config in selected
            if config.get("default_recommended")
        ),
        str(selected[0]["id"]),
    )
    manifest = {
        "format": FORMAT,
        "formatVersion": FORMAT_VERSION,
        "schemaVersion": presets.get("repo_version"),
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "generator": "rime-hakka/scripts/export_web_data.py",
        "source": {
            "repo": "https://github.com/HakkaCL/rime-hakka",
            "commit": git_commit(repo_root),
        },
        "defaultDialect": default_dialect,
        "options": {
            "includeCommon": not args.no_common,
            "includeFrag": not args.no_frag,
            "includeGrammar": not args.no_grammar,
            "abbreviations": args.abbreviations,
        },
        "dialects": manifest_dialects,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    if args.fixtures:
        fixture = make_parity_fixture(builds, repo_root)
        (out_dir / "parity.json").write_text(
            json.dumps(fixture, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    if not args.quiet:
        total_bytes = sum(item["bytes"] for item in manifest_dialects)
        total_grammar = sum(
            item["grammar"]["bytes"]
            for item in manifest_dialects
            if item.get("grammar")
        )
        print(
            f"wrote {len(manifest_dialects)} dialect(s) to {out_dir} "
            f"({total_bytes:,} bytes data"
            + (f", {total_grammar:,} bytes grammar" if total_grammar else "")
            + ")"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
