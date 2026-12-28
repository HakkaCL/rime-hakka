"""Official `Rime::Grammar/1.0` (.gram) compiler & pure-Python static auditor.

Compiles `tools/hakka_gram_tool.cpp` (vendored with BSD-3-Clause `darts.h`) to
produce bit-exact `librime-octagram` `.gram` binaries, and provides a standalone
zero-dependency Darts-clone trie auditor checking header validity, key roundtrip
integrity, and reachability of higher-order n-grams and sentence-final `$` keys.
"""

from __future__ import annotations

import math
import shutil
import struct
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from .upstream import HANZI_RE


def gram_encode(text: str) -> bytes:
    """Exact Python mirror of `rime::grammar::encode` (`gram_encoding.cc`)."""
    out = bytearray()
    for ch in text:
        u = ord(ch)
        if u < 0x80:
            out.append(0xE0 if u == 0 else u)
        elif 0x4000 <= u < 0xA000:
            if (u & 0xFF) == 0:
                out.append(0xE1)
                out.append((u >> 8) + 0x40)
            else:
                out.append((u >> 8) + 0x40)
                out.append(u & 0xFF)
        else:
            bits = 32
            v = u
            while bits > 0 and (v & 0xFE000000) == 0:
                bits -= 7
                v = (v << 7) & 0xFFFFFFFF
            nb = (bits + 6) // 7
            out.append(0xE0 | nb)
            while nb > 0:
                nb -= 1
                out.append(((v >> 25) & 0x7F) | 0x80)
                v = (v << 7) & 0xFFFFFFFF
    return bytes(out)


def gram_decode(bs: bytes) -> str:
    """Inverse of `gram_encode` for full trie key extraction."""
    out: list[str] = []
    i = 0
    n = len(bs)
    while i < n:
        b = bs[i]
        if b < 0x80:
            out.append(chr(b))
            i += 1
        elif 0x80 <= b < 0xE0:
            out.append(chr(((b - 0x40) << 8) | bs[i + 1]))
            i += 2
        elif b == 0xE0:
            out.append("\x00")
            i += 1
        elif b == 0xE1:
            out.append(chr((bs[i + 1] - 0x40) << 8))
            i += 2
        else:
            nb = b & 0x0F
            cp = 0
            for j in range(1, nb + 1):
                cp = (cp << 7) | (bs[i + j] & 0x7F)
            out.append(chr(cp >> 3))
            i += 1 + nb
    return "".join(out)


def ensure_gram_tool(tools_dir: Path, *, out_bin: Path | None = None) -> Path:
    """Ensure `hakka_gram_tool` is compiled from `tools/hakka_gram_tool.cpp`."""
    binary = out_bin or (tools_dir / "hakka_gram_tool")
    src = tools_dir / "hakka_gram_tool.cpp"
    hdr = tools_dir / "darts.h"
    if binary.is_file() and binary.stat().st_mtime >= max(src.stat().st_mtime, hdr.stat().st_mtime):
        return binary
    cxx = shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        raise RuntimeError("No C++ compiler (g++/clang++) found to compile tools/hakka_gram_tool.cpp")
    binary.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [cxx, "-O3", "-std=c++17", str(src), "-o", str(binary)],
        check=True,
    )
    return binary


def build_gram_from_tsv(tsv_path: Path, out_gram_path: Path, tools_dir: Path) -> Path:
    """Compile a `<key>\\t<positive_weight>` TSV into an official `.gram` binary."""
    tool = ensure_gram_tool(tools_dir)
    out_gram_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(tool), "build", str(tsv_path), str(out_gram_path)], check=True)
    return out_gram_path


def build_backed_off_pmi_gram(
    corpus_lines: Iterable[str],
    out_gram_path: Path,
    tools_dir: Path,
    *,
    alpha_bg: float = 1.0,
    alpha_tg: float = 1.15,
    alpha_eos: float = 1.2,
    min_count: int = 2,
    min_pmi_bg: float = 0.25,
    min_pmi_tg_lift: float = 0.25,
    min_pmi_eos: float = 0.15,
    max_bg: int = 160_000,
    max_tg: int = 120_000,
    max_eos: int = 60_000,
) -> dict[str, int]:
    """Build a non-monotonic backed-off PMI `Rime::Grammar/1.0` `.gram` binary."""
    uni: Counter[str] = Counter()
    bg: Counter[tuple[str, str]] = Counter()
    tg: Counter[tuple[str, str, str]] = Counter()
    eos_bg: Counter[str] = Counter()
    eos_tg: Counter[tuple[str, str]] = Counter()
    n_clauses = 0

    for raw in corpus_lines:
        cl = "".join(HANZI_RE.findall(raw))
        if not cl:
            continue
        n_clauses += 1
        n = len(cl)
        for ch in cl:
            uni[ch] += 1
        for i in range(n - 1):
            bg[(cl[i], cl[i + 1])] += 1
        for i in range(n - 2):
            tg[(cl[i], cl[i + 1], cl[i + 2])] += 1
        eos_bg[cl[-1]] += 1
        if n >= 2:
            eos_tg[(cl[-2], cl[-1])] += 1

    tot_tok = max(1, sum(uni.values()))
    bg_pmi_map: dict[tuple[str, str], float] = {}
    bg_rows: list[tuple[float, str, float]] = []
    for (p1, c), cnt in bg.items():
        if cnt < min_count:
            continue
        p_cond = cnt / max(1, uni[p1])
        p_uni = max(1e-6, uni[c] / tot_tok)
        pmi = math.log(max(1e-12, p_cond)) - math.log(p_uni)
        if pmi > min_pmi_bg:
            bg_pmi_map[(p1, c)] = pmi
            prio = pmi * math.log1p(cnt)
            bg_rows.append((prio, p1 + c, math.exp(min(18.0, alpha_bg * pmi))))
    bg_rows.sort(key=lambda x: -x[0])
    bg_rows = bg_rows[:max_bg]

    tg_rows: list[tuple[float, str, float]] = []
    for (p2, p1, c), cnt in tg.items():
        if cnt < min_count:
            continue
        p_cond = cnt / max(1, bg[(p2, p1)])
        p_uni = max(1e-6, uni[c] / tot_tok)
        pmi = math.log(max(1e-12, p_cond)) - math.log(p_uni)
        bg_pmi = bg_pmi_map.get((p1, c), 0.0)
        if pmi > max(min_pmi_bg, bg_pmi + min_pmi_tg_lift):
            prio = (pmi - bg_pmi) * math.log1p(cnt)
            tg_rows.append((prio, p2 + p1 + c, math.exp(min(18.0, alpha_tg * pmi))))
    tg_rows.sort(key=lambda x: -x[0])
    tg_rows = tg_rows[:max_tg]

    p_eos_uni = max(1e-6, n_clauses / max(1, tot_tok + n_clauses))
    eos_rows: list[tuple[float, str, float]] = []
    for ch, cnt in eos_bg.items():
        if cnt < min_count:
            continue
        p_cond = cnt / max(1, uni[ch])
        pmi = math.log(max(1e-12, p_cond)) - math.log(p_eos_uni)
        if pmi > min_pmi_eos:
            eos_rows.append((pmi * math.log1p(cnt), ch + "$", math.exp(min(18.0, alpha_eos * pmi))))
    for (p1, ch), cnt in eos_tg.items():
        if cnt < min_count:
            continue
        p_cond = cnt / max(1, bg[(p1, ch)])
        pmi = math.log(max(1e-12, p_cond)) - math.log(p_eos_uni)
        if pmi > min_pmi_eos:
            eos_rows.append((pmi * math.log1p(cnt), p1 + ch + "$", math.exp(min(18.0, alpha_eos * pmi))))
    eos_rows.sort(key=lambda x: -x[0])
    eos_rows = eos_rows[:max_eos]

    tsv_path = out_gram_path.with_suffix(".gram.tsv")
    out_gram_path.parent.mkdir(parents=True, exist_ok=True)
    with tsv_path.open("w", encoding="utf-8", newline="\n") as f:
        for _prio, key, val in bg_rows + tg_rows + eos_rows:
            f.write(f"{key}\t{val:.6f}\n")
    try:
        build_gram_from_tsv(tsv_path, out_gram_path, tools_dir)
    finally:
        tsv_path.unlink(missing_ok=True)
    return {"n_bg": len(bg_rows), "n_tg": len(tg_rows), "n_eos": len(eos_rows)}


def read_gram_entries(gram_path: Path) -> dict[str, float]:
    """Decode every `(key, log_weight)` entry from a `Rime::Grammar/1.0` file."""
    data = gram_path.read_bytes()
    if len(data) < 44:
        raise ValueError(f"{gram_path.name}: file too short ({len(data)} bytes)")
    fmt = data[:32].rstrip(b"\x00").decode("ascii", errors="replace")
    if fmt != "Rime::Grammar/1.0":
        raise ValueError(f"{gram_path.name}: unexpected format {fmt!r}")
    _checksum, da_size, da_off = struct.unpack_from("<IIi", data, 32)
    da_base = 40 + da_off
    if da_base < 44 or da_base + da_size * 4 > len(data):
        raise ValueError(f"{gram_path.name}: invalid double-array bounds")
    units = struct.unpack_from(f"<{da_size}I", data, da_base)

    entries_raw: dict[bytes, int] = {}
    old_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old_limit, 4000))
    try:
        def dfs(pos: int, buf: bytearray) -> None:
            u = units[pos]
            off = (u >> 10) << ((u & (1 << 9)) >> 6)
            if (u >> 8) & 1:
                entries_raw[bytes(buf)] = units[pos ^ off] & 0x7FFFFFFF
            base = pos ^ off
            for b in range(1, 256):
                nxt = base ^ b
                if nxt < da_size and (units[nxt] & 0x800000FF) == b:
                    buf.append(b)
                    dfs(nxt, buf)
                    buf.pop()

        dfs(0, bytearray())
    finally:
        sys.setrecursionlimit(old_limit)

    gram: dict[str, float] = {}
    for k, v in entries_raw.items():
        s = gram_decode(k)
        if gram_encode(s) != k:
            raise ValueError(f"{gram_path.name}: roundtrip encode mismatch for key {k.hex()}")
        gram[s] = v / 10000.0
    return gram


def audit_gram_binary(
    gram_path: Path,
    *,
    collocation_min_length: int = 2,
    collocation_penalty: float = -1.5,
    non_collocation_penalty: float = -1.5,
    rear_penalty: float = -1.5,
) -> dict[str, Any]:
    """Static health audit verifying roundtrip integrity and non-shadowed reachability."""
    gram = read_gram_entries(gram_path)
    vals = list(gram.values())
    by_type = Counter(f"rear_L{len(k)-1}" if k.endswith("$") else f"L{len(k)}" for k in gram)

    l3_keys = [k for k in gram if not k.endswith("$") and len(k) == 3]
    l3_alive = 0
    for s in l3_keys:
        vs = gram[s]
        for k in range(1, 3):
            best = -1e9
            for i in range(k):
                for j in range(k + 1, 4):
                    if i == 0 and j == 3:
                        continue
                    sub = s[i:j]
                    if sub in gram and gram[sub] > best:
                        best = gram[sub]
            if collocation_min_length <= 2 and vs + collocation_penalty > best + collocation_penalty:
                l3_alive += 1
                break
            if collocation_min_length >= 3 and vs + collocation_penalty > best + non_collocation_penalty:
                l3_alive += 1
                break

    rear_keys = [k for k in gram if k.endswith("$")]
    rear_alive = sum(1 for k in rear_keys if gram[k] + rear_penalty > non_collocation_penalty)

    return {
        "file": gram_path.name,
        "bytes": gram_path.stat().st_size,
        "entries": len(gram),
        "val_min": round(min(vals), 4) if vals else 0.0,
        "val_max": round(max(vals), 4) if vals else 0.0,
        "breakdown": dict(sorted(by_type.items())),
        "l3_total": len(l3_keys),
        "l3_alive": l3_alive,
        "l3_alive_pct": round(100.0 * l3_alive / max(1, len(l3_keys)), 2),
        "rear_total": len(rear_keys),
        "rear_alive": rear_alive,
        "rear_alive_pct": round(100.0 * rear_alive / max(1, len(rear_keys)), 2),
    }


DEFAULT_KANGXI_TO_MODERN_TRAD: tuple[tuple[str, str], ...] = (
    ("爲", "為"), ("裏", "裡"), ("峯", "峰"), ("羣", "群"), ("衆", "眾"),
    ("温", "溫"), ("黄", "黃"), ("黒", "黑"), ("衞", "衛"), ("户", "戶"),
    ("啓", "啟"), ("敎", "教"), ("税", "稅"), ("説", "說"), ("脱", "脫"),
    ("閲", "閱"), ("綫", "線"), ("麪", "麵"), ("浄", "淨"), ("眞", "真"),
    ("硏", "研"), ("産", "產"),
)


def mirror_gram_orthography(
    src_gram: Path,
    out_gram: Path,
    tools_dir: Path,
    *,
    kangxi_pairs: Iterable[tuple[str, str]] = DEFAULT_KANGXI_TO_MODERN_TRAD,
    kangxi_penalty_log: float = 0.5,
) -> dict[str, int]:
    """Idempotently mirror `個→个` and Kangxi→Modern-Traditional aliases inside a `.gram` binary."""
    entries = read_gram_entries(src_gram)
    orig_cnt = len(entries)
    kx_map = dict(kangxi_pairs)
    new_entries = dict(entries)
    added_ge = 0
    added_kx = 0

    for key, log_v in entries.items():
        if "個" in key:
            alt = key.replace("個", "个")
            if alt not in new_entries or log_v > new_entries[alt]:
                if alt not in new_entries:
                    added_ge += 1
                new_entries[alt] = log_v
        alt2 = "".join(kx_map.get(ch, ch) for ch in key)
        if alt2 != key:
            if alt2 not in new_entries or log_v > new_entries[alt2]:
                if alt2 not in new_entries:
                    added_kx += 1
                new_entries[alt2] = log_v
            # Idempotent cap: keep archaic Kangxi key at least `kangxi_penalty_log` below modern standard.
            new_entries[key] = max(0.0, min(log_v, new_entries[alt2] - kangxi_penalty_log))

    for key, log_v in list(new_entries.items()):
        if "個" in key:
            alt3 = key.replace("個", "个")
            if alt3 not in new_entries or log_v > new_entries[alt3]:
                if alt3 not in new_entries:
                    added_ge += 1
                new_entries[alt3] = log_v

    tsv_path = out_gram.with_suffix(".mirror.tsv")
    out_gram.parent.mkdir(parents=True, exist_ok=True)
    with tsv_path.open("w", encoding="utf-8", newline="\n") as fh:
        for key in sorted(new_entries):
            if any(ch.isspace() for ch in key):
                continue
            val = math.exp(min(18.0, new_entries[key]) + 5e-6)
            fh.write(f"{key}\t{val:.10f}\n")
    try:
        build_gram_from_tsv(tsv_path, out_gram, tools_dir)
    finally:
        tsv_path.unlink(missing_ok=True)

    return {
        "orig_entries": orig_cnt,
        "new_entries": len(new_entries),
        "added_ge": added_ge,
        "added_kx": added_kx,
    }


def enrich_and_clean_gram(
    src_gram: Path,
    out_gram: Path,
    tools_dir: Path,
    es_words: dict[str, int] | None = None,
    *,
    kangxi_pairs: Iterable[tuple[str, str]] = DEFAULT_KANGXI_TO_MODERN_TRAD,
    bg_min_c: int = 100,
    tg_min_c: int = 200,
    bg_cap: int = 160_000,
    tg_cap: int = 80_000,
    scale_bg: float = 0.50,
    scale_tg: float = 0.45,
) -> dict[str, int]:
    """Idempotently migrate Kangxi/`部份` keys to Modern Traditional, mirror `個→个`,
    and enrich with clean open `essay.txt` word-internal bigrams/trigrams."""
    entries = read_gram_entries(src_gram)
    orig_cnt = len(entries)
    kx_map = dict(kangxi_pairs)
    kx_trans = str.maketrans(kx_map)
    kx_old = set(kx_map)

    new_e: dict[str, float] = {}
    kx_migrated = 0
    for k, v in entries.items():
        if any(c in kx_old for c in k) or "部份" in k:
            k_std = k.translate(kx_trans).replace("部份", "部分")
            if k_std != k:
                new_e[k_std] = max(new_e.get(k_std, -99.0), v)
                kx_migrated += 1
                continue
        new_e[k] = max(new_e.get(k, -99.0), v)

    added_ge = 0
    for k, v in list(new_e.items()):
        if "個" in k:
            k2 = k.replace("個", "个")
            if k2 not in new_e:
                new_e[k2] = v
                added_ge += 1

    added_bg = 0
    added_tg = 0
    if es_words:
        bg_c: Counter[str] = Counter()
        tg_c: Counter[str] = Counter()
        u_c: Counter[str] = Counter()
        tot_tok = 0
        for w, f in es_words.items():
            if f < 10 or len(w) < 2 or len(w) > 5:
                continue
            tot_tok += f * len(w)
            for ch in w:
                u_c[ch] += f
            for i in range(len(w) - 1):
                bg_c[w[i : i + 2]] += f
            if len(w) >= 3:
                for i in range(len(w) - 2):
                    tg_c[w[i : i + 3]] += f
        if tot_tok > 0:
            for bg, c in bg_c.most_common(bg_cap):
                if c < bg_min_c or bg in new_e:
                    continue
                pmi = math.log(
                    max(1e-12, (c / tot_tok) / ((u_c[bg[0]] / tot_tok) * (u_c[bg[1]] / tot_tok)))
                )
                if pmi >= 1.2:
                    new_e[bg] = min(4.8, max(0.3, scale_bg * pmi))
                    added_bg += 1
            for tg, c in tg_c.most_common(tg_cap):
                if c < tg_min_c or tg in new_e:
                    continue
                pmi = math.log(
                    max(
                        1e-12,
                        (c / tot_tok) / ((max(1, bg_c[tg[:2]]) / tot_tok) * (u_c[tg[2]] / tot_tok)),
                    )
                )
                if pmi >= 1.8:
                    new_e[tg] = min(4.8, max(0.3, scale_tg * pmi))
                    added_tg += 1

    tsv_path = out_gram.with_suffix(".enrich.tsv")
    out_gram.parent.mkdir(parents=True, exist_ok=True)
    with tsv_path.open("w", encoding="utf-8", newline="\n") as fh:
        for key in sorted(new_e):
            if any(ch.isspace() for ch in key):
                continue
            val = math.exp(min(18.0, new_e[key]) + 5e-6)
            fh.write(f"{key}\t{val:.10f}\n")
    try:
        build_gram_from_tsv(tsv_path, out_gram, tools_dir)
    finally:
        tsv_path.unlink(missing_ok=True)

    return {
        "orig_entries": orig_cnt,
        "new_entries": len(new_e),
        "kx_migrated": kx_migrated,
        "added_ge": added_ge,
        "added_bg": added_bg,
        "added_tg": added_tg,
    }
