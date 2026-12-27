#!/usr/bin/env python3
"""Unified CLI orchestrator for HakkaCL/rime-hakka (v0.2.7+).

Delegates cleanly to the modular `scripts/compiler/` package:
  - `--mode sync` (default): deterministically regenerate all 10 `.schema.yaml`,
    Plum 1.0/2.0 recipes (`recipe.yaml`, `recipe.toml`, `recipes/*.recipe.*`),
    `hakka_nl_fuzzy.yaml`, and bump `version:` in existing `.dict.yaml` headers
    without overwriting trained MT-LCRF / `.gram` production weights.
  - `--mode public`: rebuild schemas, recipes, and public HEB-V core `.dict.yaml`
    files using only sibling Layer-1 standard TSVs + `data/corpus_priors.tsv`.
  - `--mode full`: run the full local pipeline including corpus phrase mining
    (`*_frag.dict.yaml`), dispersion-gated calibration, optional MC-Pivot PanLex
    (`*_common.dict.yaml`), and `Rime::Grammar/1.0` `.gram` compilation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from compiler.frag import mine_training_phrases, split_core_and_frag  # noqa: E402
from compiler.gram import build_backed_off_pmi_gram  # noqa: E402
from compiler.panlex import filter_existing_common_entries  # noqa: E402
from compiler.render import (  # noqa: E402
    bump_dict_version_in_place,
    render_dict_yaml,
    render_plum_recipes,
    render_schema_yaml,
)
from compiler.upstream import (  # noqa: E402
    FRAG_DIALECTS,
    build_global_consensus,
    load_fieldwork_word_set,
    load_standard_dialect_records,
    resolve_dialect_paths,
)
from compiler.weights import (  # noqa: E402
    apply_dispersion_damping,
    compute_public_weights,
    rescale_weights_to_librime,
)
from compute_weights import load_common_chars, load_corpus_priors  # noqa: E402


def _sort_entries(tbl: dict[tuple[str, str], int]) -> list[tuple[str, str, int]]:
    return sorted(
        ((text, code, wt) for (text, code), wt in tbl.items()),
        key=lambda x: (-x[2], x[1], x[0]),
    )


def _load_existing_common(dict_path: Path) -> dict[tuple[str, str], int]:
    if not dict_path.exists():
        return {}
    text = dict_path.read_text(encoding="utf-8")
    if "\n...\n" not in text:
        return {}
    body = text.split("\n...\n", 1)[1]
    out: dict[tuple[str, str], int] = {}
    for line in body.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) == 3:
            out[(parts[0], parts[1])] = int(parts[2])
    return out


def run_sync(
    *,
    dialects: list[dict[str, Any]],
    version: str,
    out_dir: Path,
    only_ids: set[str] | None,
) -> dict[str, Any]:
    bumped: list[str] = []
    schemas: list[str] = []
    for d in dialects:
        sid = d["id"]
        if only_ids and sid not in only_ids:
            continue
        (out_dir / f"{sid}.schema.yaml").write_text(
            render_schema_yaml(d, version), encoding="utf-8", newline="\n"
        )
        schemas.append(f"{sid}.schema.yaml")
        for suffix in (".dict.yaml", "_common.dict.yaml", "_frag.dict.yaml"):
            dp = out_dir / f"{sid}{suffix}"
            if dp.exists() and bump_dict_version_in_place(dp, version):
                bumped.append(dp.name)
    if not only_ids:
        render_plum_recipes(dialects, version, out_dir)
    return {
        "mode": "sync",
        "version": version,
        "schemas_written": len(schemas),
        "dict_versions_bumped": bumped,
    }


def run_build(
    *,
    mode: str,
    dialects: list[dict[str, Any]],
    version: str,
    char_tables_dir: Path,
    word_tables_dir: Path,
    to_hakka_dir: Path,
    priors_path: Path,
    common_chars_path: Path,
    out_dir: Path,
    only_ids: set[str] | None,
    corpora_dir: Path | None,
    tools_dir: Path,
    build_grams: bool,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    priors = load_corpus_priors(priors_path)
    common_chars = load_common_chars(common_chars_path)
    global_char_cons, global_word_cons, _ = build_global_consensus(
        dialects, char_tables_dir, word_tables_dir, to_hakka_dir
    )
    damped_priors, damp_info = apply_dispersion_damping(priors, scope="all9", eta=0.50)

    summary: dict[str, Any] = {
        "mode": mode,
        "version": version,
        "corpus_priors_loaded": len(priors),
        "common_chars_loaded": len(common_chars),
        "hk_damping_triggered": damp_info["n_damped"],
        "dialects": {},
    }

    for d in dialects:
        sid = d["id"]
        if only_ids and sid not in only_ids:
            continue
        char_path, word_path = resolve_dialect_paths(
            d, char_tables_dir, word_tables_dir, to_hakka_dir
        )
        char_recs, word_recs = load_standard_dialect_records(d, char_path, word_path)
        fw_words = load_fieldwork_word_set(
            d, word_tables_dir, to_hakka_dir, char_tables_dir=char_tables_dir
        )
        use_priors = damped_priors if sid == "hakka_hk" else priors

        char_w, word_w, diag = compute_public_weights(
            dialect_slug=d["slug"],
            corpus_weights=d.get("corpus_weights", {}),
            char_records=char_recs,
            word_records=word_recs,
            priors=use_priors,
            common_chars=common_chars,
            global_char_consensus=global_char_cons,
            global_word_consensus=global_word_cons,
        )

        frag_w: dict[tuple[str, str], int] = {}
        if mode == "full" and corpora_dir is not None and sid in FRAG_DIALECTS:
            corp_file = corpora_dir / f"{d['slug']}.txt"
            if corp_file.is_file():
                lines = corp_file.read_text(encoding="utf-8").splitlines()
                mined = mine_training_phrases(char_recs, word_recs, lines)
                frag_w = {k: max(1, int(cnt)) for k, cnt in mined.items()}
                if build_grams:
                    build_backed_off_pmi_gram(lines, out_dir / f"{sid}.gram", tools_dir)

        allowed_chars = {r.char for r in char_recs}
        existing_comm = _load_existing_common(REPO_ROOT / f"{sid}_common.dict.yaml")
        comm_rows = filter_existing_common_entries(_sort_entries(existing_comm), allowed_chars)
        comm_w = {(w, c): wt for w, c, wt in comm_rows if (w, c) not in word_w}

        c_s, w_s, m_s, f_s = rescale_weights_to_librime(char_w, word_w, comm_w, frag_w)
        c_rows, w_core_rows, f_extra_rows = split_core_and_frag(
            _sort_entries(c_s) + _sort_entries(w_s), fw_words
        )
        f_rows = f_extra_rows + _sort_entries(f_s)

        imports: list[str] = []
        if m_s:
            imports.append(f"{sid}_common")
            (out_dir / f"{sid}_common.dict.yaml").write_text(
                render_dict_yaml(
                    name=f"{sid}_common",
                    version=version,
                    comment_line=f"{d['name']} 現代常用詞增補表（可於 {sid}.custom.yaml 關閉；中古音樞紐＋聲調類 G2P 與防劫持校準）",
                    entries=_sort_entries(m_s),
                ),
                encoding="utf-8",
                newline="\n",
            )
        if f_rows:
            imports.append(f"{sid}_frag")
            (out_dir / f"{sid}_frag.dict.yaml").write_text(
                render_dict_yaml(
                    name=f"{sid}_frag",
                    version=version,
                    comment_line=f"{d['name']} 語料挖掘解碼短語與片段層（可於 {sid}.dict.yaml 關閉；與田野核心詞典徹底分離）",
                    entries=f_rows,
                ),
                encoding="utf-8",
                newline="\n",
            )

        (out_dir / f"{sid}.schema.yaml").write_text(
            render_schema_yaml(d, version), encoding="utf-8", newline="\n"
        )
        (out_dir / f"{sid}.dict.yaml").write_text(
            render_dict_yaml(
                name=sid,
                version=version,
                comment_line=f"{d['name']}（H++ 1–8 調，全繁體，純田野字詞核心；總權對齊 librime W=1e8）",
                import_tables=imports,
                sections=[("單字", c_rows), ("本土田野詞彙", w_core_rows)],
            ),
            encoding="utf-8",
            newline="\n",
        )
        summary["dialects"][sid] = {
            "char_entries": len(c_rows),
            "core_word_entries": len(w_core_rows),
            "common_entries": len(m_s),
            "frag_entries": len(f_rows),
            "word_mass_share": round(diag["word_mass_share"], 4),
        }

    if not only_ids:
        render_plum_recipes(dialects, version, out_dir)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--mode",
        choices=("sync", "public", "full"),
        default="sync",
        help="sync (schemas/recipes/dict versions), public (HEB-V rebuild), or full (with local corpora)",
    )
    ap.add_argument("--presets", type=Path, default=REPO_ROOT / "presets/dialects.yaml")
    ap.add_argument("--char-tables", type=Path, default=REPO_ROOT.parent / "Hakka-Char-Tables")
    ap.add_argument("--word-tables", type=Path, default=REPO_ROOT.parent / "Hakka-Word-Tables")
    ap.add_argument("--to-hakka", type=Path, default=REPO_ROOT.parent / "to-hakka")
    ap.add_argument("--priors", type=Path, default=REPO_ROOT / "data/corpus_priors.tsv")
    ap.add_argument("--common-chars", type=Path, default=REPO_ROOT / "data/common_chars.txt")
    ap.add_argument("--corpora-dir", type=Path, default=None, help="Optional directory of <slug>.txt corpora for --mode full")
    ap.add_argument("--tools-dir", type=Path, default=REPO_ROOT / "tools")
    ap.add_argument("--build-grams", action="store_true", help="Compile .gram binaries in --mode full")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT)
    ap.add_argument("--only", type=str, default="", help="Comma-separated schema IDs to build")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.presets.read_text(encoding="utf-8"))
    version = str(cfg.get("repo_version", "0.2.7"))
    dialects: list[dict[str, Any]] = cfg["dialects"]
    only_ids = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None

    if args.mode == "sync":
        summary = run_sync(
            dialects=dialects,
            version=version,
            out_dir=args.out_dir,
            only_ids=only_ids,
        )
    else:
        summary = run_build(
            mode=args.mode,
            dialects=dialects,
            version=version,
            char_tables_dir=args.char_tables,
            word_tables_dir=args.word_tables,
            to_hakka_dir=args.to_hakka,
            priors_path=args.priors,
            common_chars_path=args.common_chars,
            out_dir=args.out_dir,
            only_ids=only_ids,
            corpora_dir=args.corpora_dir,
            tools_dir=args.tools_dir,
            build_grams=args.build_grams,
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
