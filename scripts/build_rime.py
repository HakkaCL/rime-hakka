#!/usr/bin/env python3
"""Unified CLI orchestrator for HakkaCL/rime-hakka (v0.2.8+).

Delegates cleanly to the modular `scripts/compiler/` package:
  - `--mode sync` (default): deterministically regenerate all 10 `.schema.yaml`,
    Plum 1.0/2.0 recipes (`recipe.yaml`, `recipe.toml`, `recipes/*.recipe.*`),
    `hakka_nl_fuzzy.yaml`, and bump `version:` in existing `.dict.yaml` headers
    without overwriting trained MT-LCRF / `.gram` production weights.
  - `--apply-upstream-common`: idempotently apply Layer-2 `upstream/wenbai_literary.tsv`
    and `upstream/variant_borrow.tsv` strictly to `hakka_<d>_common.dict.yaml`
    (never mutating Layer-1 core fieldwork tables), keeping combined weights aligned
    to `librime`'s `W = 1e8` scale.
  - `--mode public`: rebuild schemas, recipes, and public HEB-V core `.dict.yaml`
    files using only sibling Layer-1 standard TSVs + `data/corpus_priors.tsv`.
  - `--mode full`: run the full local pipeline including corpus phrase mining
    (`*_frag.dict.yaml`), dispersion-gated calibration, optional MC-Pivot PanLex
    (`*_common.dict.yaml`), optional MT-LCRF (`--fit-crf`), and 3-Tier HPYLM /
    backed-off PMI `Rime::Grammar/1.0` `.gram` compilation.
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
from compiler.gram import (  # noqa: E402
    build_backed_off_pmi_gram,
    enrich_and_clean_gram,
    mirror_gram_orthography,
)
from compiler.panlex import (  # noqa: E402
    PROD_PANLEX_CFG,
    apply_wenbai_to_common,
    build_borrowed_variant_entries,
    build_colloquial_entries,
    filter_existing_common_entries,
    load_colloquial_readings,
    load_variant_borrow,
    load_wenbai_rules,
)
from compiler.v030_upgrade import (  # noqa: E402
    apply_v030_dialect_upgrade,
    load_open_frequency_resources,
)
from compiler.render import (  # noqa: E402
    bump_dict_version_in_place,
    render_dict_yaml,
    render_plum_recipes,
    render_schema_yaml,
)
from compiler.upstream import (  # noqa: E402
    FRAG_DIALECTS,
    HANZI_RE,
    build_global_consensus,
    load_fieldwork_word_set,
    load_standard_dialect_records,
    resolve_dialect_paths,
)
from compiler.weights import (  # noqa: E402
    LIBRIME_TARGET_WEIGHT,
    apply_dispersion_damping,
    compute_public_weights,
    rescale_weights_to_librime,
)
from compute_weights import load_common_chars, load_corpus_priors  # noqa: E402

WEIGHT_MIN_OK = 99_900_000
WEIGHT_MAX_OK = 100_100_000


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


def _read_dict_parts(dict_path: Path) -> tuple[str, list[tuple[str, str, int]]]:
    text = dict_path.read_text(encoding="utf-8")
    marker = "\n...\n"
    idx = text.find(marker)
    if idx < 0:
        raise ValueError(f"{dict_path.name}: missing frontmatter terminator `...`")
    header = text[: idx + len(marker)]
    body = text[idx + len(marker) :]
    entries: list[tuple[str, str, int]] = []
    for line in body.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) == 3:
            entries.append((parts[0], parts[1], int(parts[2])))
    return header, entries


def _rewrite_dict_weights_in_place(
    dict_path: Path,
    weights: dict[tuple[str, str], int],
    *,
    version: str | None = None,
) -> None:
    text = dict_path.read_text(encoding="utf-8")
    marker = "\n...\n"
    idx = text.find(marker)
    if idx < 0:
        raise ValueError(f"{dict_path.name}: missing frontmatter terminator `...`")
    header = text[: idx + len(marker)]
    body_lines = text[idx + len(marker) :].splitlines()
    out_lines: list[str] = []
    for line in body_lines:
        if not line or line.startswith("#"):
            out_lines.append(line)
            continue
        parts = line.split("\t")
        if len(parts) == 3:
            key = (parts[0], parts[1])
            wt = weights.get(key, int(parts[2]))
            out_lines.append(f"{parts[0]}\t{parts[1]}\t{wt}")
        else:
            out_lines.append(line)
    dict_path.write_text(header + "\n".join(out_lines) + "\n", encoding="utf-8", newline="\n")
    if version is not None:
        bump_dict_version_in_place(dict_path, version)


def apply_upstream_common(
    *,
    dialects: list[dict[str, Any]],
    version: str,
    out_dir: Path,
    only_ids: set[str] | None,
    variant_borrow_path: Path,
    wenbai_path: Path,
    colloquial_path: Path | None = None,
    borrow_discount: float = 0.15,
) -> dict[str, Any]:
    """Idempotently apply Layer-2 wenbai, variant-borrow & colloquial tables to `*_common.dict.yaml`."""
    variant_pairs = load_variant_borrow(variant_borrow_path) if variant_borrow_path.is_file() else []
    wenbai_rules = load_wenbai_rules(wenbai_path) if wenbai_path.is_file() else []
    colloquial_rules = (
        load_colloquial_readings(colloquial_path)
        if (colloquial_path is not None and colloquial_path.is_file())
        else []
    )
    report: dict[str, Any] = {
        "variant_pairs_loaded": len(variant_pairs),
        "wenbai_rules_loaded": len(wenbai_rules),
        "colloquial_readings_loaded": len(colloquial_rules),
        "dialects": {},
    }

    for d in dialects:
        sid = d["id"]
        if only_ids and sid not in only_ids:
            continue
        core_path = out_dir / f"{sid}.dict.yaml"
        common_path = out_dir / f"{sid}_common.dict.yaml"
        frag_path = out_dir / f"{sid}_frag.dict.yaml"
        if not core_path.exists() or not common_path.exists():
            continue

        _core_hdr, core_entries = _read_dict_parts(core_path)
        comm_hdr, comm_entries = _read_dict_parts(common_path)
        frag_entries = _read_dict_parts(frag_path)[1] if frag_path.exists() else []

        core_char_w = {(w, c): wt for w, c, wt in core_entries if len(w) == 1}
        core_word_w = {(w, c): wt for w, c, wt in core_entries if len(w) > 1}
        frag_w = {(w, c): wt for w, c, wt in frag_entries}

        updated_comm, wb_audit = apply_wenbai_to_common(
            sid, core_char_w, comm_entries, wenbai_rules
        )
        borrowed = build_borrowed_variant_entries(
            core_char_w, updated_comm, variant_pairs, discount=borrow_discount
        )
        colloquial_added = build_colloquial_entries(
            sid, core_char_w, updated_comm + borrowed, colloquial_rules
        )
        rewritten = [a for a in wb_audit if a["status"] == "rewritten"]
        collisions = [a for a in wb_audit if a["status"] == "skipped_collision"]
        guard_skips = [a for a in wb_audit if a["status"] == "skipped_dialect_guard"]

        changed_common = bool(rewritten or borrowed or colloquial_added)
        combined_comm = updated_comm + borrowed + colloquial_added
        comm_w = {(w, c): wt for w, c, wt in combined_comm}
        tot_before = sum(core_char_w.values()) + sum(core_word_w.values()) + sum(comm_w.values()) + sum(frag_w.values())
        rescaled = False

        if changed_common:
            if not (WEIGHT_MIN_OK <= tot_before <= WEIGHT_MAX_OK):
                c_s, w_s, m_s, f_s = rescale_weights_to_librime(
                    core_char_w, core_word_w, comm_w, frag_w, target_total=LIBRIME_TARGET_WEIGHT
                )
                core_all = {**c_s, **w_s}
                _rewrite_dict_weights_in_place(core_path, core_all, version=version)
                if frag_path.exists():
                    _rewrite_dict_weights_in_place(frag_path, f_s, version=version)
                combined_comm = sorted(
                    ((w, c, m_s[(w, c)]) for w, c, _wt in combined_comm),
                    key=lambda x: -x[2],
                )
                rescaled = True
                tot_after = sum(c_s.values()) + sum(w_s.values()) + sum(m_s.values()) + sum(f_s.values())
            else:
                combined_comm = sorted(combined_comm, key=lambda x: -x[2])
                tot_after = tot_before

            body_lines = [f"{w}\t{c}\t{wt}" for w, c, wt in combined_comm]
            common_path.write_text(
                comm_hdr + "\n" + "\n".join(body_lines) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            bump_dict_version_in_place(common_path, version)
        else:
            tot_after = tot_before

        report["dialects"][sid] = {
            "wenbai_rewritten": len(rewritten),
            "wenbai_collisions": len(collisions),
            "wenbai_guard_skips": len(guard_skips),
            "borrowed_entries": len(borrowed),
            "borrowed_chars": sorted({w for w, _c, _wt in borrowed}),
            "colloquial_entries": len(colloquial_added),
            "total_before": tot_before,
            "total_after": tot_after,
            "rescaled_to_1e8": rescaled,
            "sample_rewrites": [
                f"{a['word']}:{a['old_code']}->{a['new_code']}" for a in rewritten[:8]
            ],
        }
    return report


def run_sync(
    *,
    dialects: list[dict[str, Any]],
    version: str,
    out_dir: Path,
    only_ids: set[str] | None,
    apply_common: bool = False,
    variant_borrow_path: Path | None = None,
    wenbai_path: Path | None = None,
    colloquial_path: Path | None = None,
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
    out: dict[str, Any] = {
        "mode": "sync",
        "version": version,
        "schemas_written": len(schemas),
        "dict_versions_bumped": bumped,
    }
    if apply_common:
        out["upstream_common"] = apply_upstream_common(
            dialects=dialects,
            version=version,
            out_dir=out_dir,
            only_ids=only_ids,
            variant_borrow_path=variant_borrow_path or (out_dir / "upstream/variant_borrow.tsv"),
            wenbai_path=wenbai_path or (out_dir / "upstream/wenbai_literary.tsv"),
            colloquial_path=colloquial_path or (out_dir / "upstream/colloquial_readings.tsv"),
        )
    return out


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
    mc_pivot_path: Path | None = None,
    typeduck_dict_path: Path | None = None,
    typeduck_essay_path: Path | None = None,
    rime_essay_path: Path | None = None,
    fit_crf: bool = False,
    hpylm_gram: bool = False,
    variant_borrow_path: Path | None = None,
    wenbai_path: Path | None = None,
    colloquial_path: Path | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    priors = load_corpus_priors(priors_path)
    common_chars = load_common_chars(common_chars_path)
    global_char_cons, global_word_cons, _ = build_global_consensus(
        dialects, char_tables_dir, word_tables_dir, to_hakka_dir
    )
    damped_priors, damp_info = apply_dispersion_damping(priors, scope="all9", eta=0.50)

    # Preload optional Layer-2 resources and full-mode MC-Pivot / TypeDuck assets lazily.
    variant_pairs = (
        load_variant_borrow(variant_borrow_path)
        if (variant_borrow_path and variant_borrow_path.is_file())
        else []
    )
    wenbai_rules = (
        load_wenbai_rules(wenbai_path)
        if (wenbai_path and wenbai_path.is_file())
        else []
    )
    colloquial_rules = (
        load_colloquial_readings(colloquial_path)
        if (colloquial_path and colloquial_path.is_file())
        else []
    )
    allowed_borrowed = {v for v, _s, _k, _n in variant_pairs}

    step2_res = None
    all_char_recs: dict[str, list[Any]] = {}
    all_word_recs: dict[str, list[Any]] = {}
    for d in dialects:
        sid = d["id"]
        if only_ids and sid not in only_ids:
            continue
        char_path, word_path = resolve_dialect_paths(
            d, char_tables_dir, word_tables_dir, to_hakka_dir
        )
        cr, wr = load_standard_dialect_records(d, char_path, word_path)
        all_char_recs[sid] = cr
        all_word_recs[sid] = wr

    if (
        mode == "full"
        and mc_pivot_path is not None
        and typeduck_dict_path is not None
        and typeduck_essay_path is not None
        and mc_pivot_path.is_file()
        and typeduck_dict_path.is_file()
        and typeduck_essay_path.is_file()
    ):
        from compiler.weights import load_step2_resources

        step2_res = load_step2_resources(
            mc_pivot_path, typeduck_dict_path, typeduck_essay_path, all_char_recs
        )

    summary: dict[str, Any] = {
        "mode": mode,
        "version": version,
        "corpus_priors_loaded": len(priors),
        "common_chars_loaded": len(common_chars),
        "hk_damping_triggered": damp_info["n_damped"],
        "step2_mc_pivot_loaded": step2_res is not None,
        "dialects": {},
    }

    for d in dialects:
        sid = d["id"]
        if only_ids and sid not in only_ids:
            continue
        char_recs = all_char_recs[sid]
        word_recs = all_word_recs[sid]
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

        if mode == "full" and step2_res is not None:
            from compiler.weights import apply_reading_mass_calibration

            if sid in ("hakka_hk", "hakka_baoan", "hakka_huidong", "hakka_danshui"):
                char_w = apply_reading_mass_calibration(
                    char_recs,
                    word_recs,
                    char_w,
                    word_w,
                    step2_res.dialect_mc_align.get(sid, {}),
                    step2_res.mc_yue_share,
                )

        frag_w: dict[tuple[str, str], int] = {}
        corp_lines: list[str] = []
        if mode == "full" and corpora_dir is not None and sid in FRAG_DIALECTS:
            corp_file = corpora_dir / f"{d['slug']}.txt"
            if corp_file.is_file():
                corp_lines = corp_file.read_text(encoding="utf-8").splitlines()
                mined = mine_training_phrases(char_recs, word_recs, corp_lines)
                frag_w = {k: max(1, int(cnt)) for k, cnt in mined.items()}
                if fit_crf and corp_lines:
                    from compiler.crf import fit_multitask_lattice_crf

                    char_prim: dict[str, str] = {}
                    for r in sorted(char_recs, key=lambda x: x.order_idx):
                        char_prim.setdefault(r.char, r.code)
                    clauses_seq = []
                    for raw in corp_lines:
                        han = "".join(HANZI_RE.findall(raw))
                        if han and all(ch in char_prim for ch in han):
                            clauses_seq.append((han, [char_prim[ch] for ch in han]))
                    if clauses_seq:
                        char_w, word_w, _crf_info = fit_multitask_lattice_crf(
                            char_w, word_w, clauses_seq
                        )
                if build_grams:
                    if hpylm_gram and step2_res is not None:
                        from compiler.hpylm import (
                            build_three_tier_hpylm,
                            build_typeduck_ngrams,
                            export_hpylm_to_gram,
                        )
                        from compiler.panlex import build_dialect_char_normalizer

                        by_ch: dict[str, list[Any]] = {}
                        for r in char_recs:
                            by_ch.setdefault(r.char, []).append(r)
                        ortho = build_dialect_char_normalizer(by_ch)
                        branch = "tingzhou" if sid == "hakka_changting" else "yuetai"
                        td_ng = build_typeduck_ngrams(step2_res.td_essay, branch, ortho)
                        lm = build_three_tier_hpylm(corp_lines, (), td_ng, char_w)
                        export_hpylm_to_gram(lm, out_dir / f"{sid}.gram", tools_dir)
                    else:
                        build_backed_off_pmi_gram(corp_lines, out_dir / f"{sid}.gram", tools_dir)

        allowed_chars = {r.char for r in char_recs}
        if mode == "full" and step2_res is not None:
            from compiler.panlex import build_pansinitic_supplement

            sup = build_pansinitic_supplement(
                sid=sid,
                char_records=char_recs,
                word_records=word_recs,
                char_weights=char_w,
                word_weights=word_w,
                res=step2_res,
                cfg=PROD_PANLEX_CFG,
                existing_extra=frag_w or None,
                rime_essay_path=rime_essay_path,
            )
            comm_rows = [(w, c, wt) for (w, c), wt in _sort_entries(sup.entries)]
        else:
            existing_comm = _load_existing_common(REPO_ROOT / f"{sid}_common.dict.yaml")
            allowed_colloquial_pairs = {
                (r.char, r.code) for r in colloquial_rules if r.dialect_id == sid
            }
            comm_rows = filter_existing_common_entries(
                _sort_entries(existing_comm),
                allowed_chars,
                allowed_borrowed_chars=allowed_borrowed,
                allowed_colloquial_pairs=allowed_colloquial_pairs,
            )

        comm_rows, _wb_audit = apply_wenbai_to_common(sid, char_w, comm_rows, wenbai_rules)
        borrowed_rows = build_borrowed_variant_entries(char_w, comm_rows, variant_pairs, discount=0.15)
        colloquial_rows = build_colloquial_entries(sid, char_w, comm_rows + borrowed_rows, colloquial_rules)
        comm_w = {
            (w, c): wt
            for w, c, wt in comm_rows + borrowed_rows + colloquial_rows
            if (w, c) not in word_w
        }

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


def _parse_dict_entries_text(text: str) -> list[tuple[str, str, int]]:
    marker = "\n...\n"
    idx = text.find(marker)
    if idx < 0:
        return []
    body = text[idx + len(marker) :]
    entries: list[tuple[str, str, int]] = []
    for line in body.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) == 3:
            entries.append((parts[0], parts[1], int(parts[2])))
    return entries


def _git_show_bytes(repo_dir: Path, ref: str, rel_path: str) -> bytes | None:
    import subprocess

    proc = subprocess.run(
        ["git", "-C", str(repo_dir), "show", f"{ref}:{rel_path}"],
        capture_output=True,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout


def run_v030(
    *,
    dialects: list[dict[str, Any]],
    version: str,
    out_dir: Path,
    only_ids: set[str] | None,
    priors_path: Path,
    tshetuinh_path: Path,
    typeduck_essay_path: Path,
    rime_essay_path: Path,
    variant_borrow_path: Path,
    wenbai_path: Path,
    colloquial_path: Path | None = None,
    tools_dir: Path,
    common_top_k: int = 180_000,
    max_len: int = 5,
    beta: float = 0.65,
    sup_alpha: float = 1.05,
    word_scale_power: float = 1.22,
    min_word_wt: int = 5,
    core_word_floor: int = 35_000,
    char_boost: float = 0.55,
    build_ext_dir: Path | None = None,
    ext_top_k: int = 240_000,
    mirror_grams: bool = True,
    baseline_git_ref: str | None = None,
) -> dict[str, Any]:
    """Run the v0.3.x upgrade: universal L1 tone-mismatch lift + Kangxi cleanup +
    TshetUinh char completion + word-level Traditional `_common` + enriched `.gram`."""
    import tempfile
    import zipfile

    pyhakka_mod = None
    try:
        import pyhakka  # type: ignore[import-not-found]
        pyhakka_mod = pyhakka
    except ImportError:
        pyhakka_mod = None

    tu_all = json.loads(tshetuinh_path.read_text(encoding="utf-8"))
    resources = load_open_frequency_resources(
        typeduck_essay_path, rime_essay_path, priors_path, max_len=max_len
    )
    variant_pairs = load_variant_borrow(variant_borrow_path) if variant_borrow_path.is_file() else []
    wenbai_rules = load_wenbai_rules(wenbai_path) if wenbai_path.is_file() else []
    colloquial_rules = (
        load_colloquial_readings(colloquial_path)
        if (colloquial_path is not None and colloquial_path.is_file())
        else []
    )

    report: dict[str, Any] = {
        "mode": "v030",
        "version": version,
        "baseline_git_ref": baseline_git_ref,
        "common_top_k": common_top_k,
        "max_len": max_len,
        "beta": beta,
        "open_word_pool": len(resources["word_pool"]),
        "hakka_corpus_words": len(resources["hakka_words"]),
        "dialects": {},
    }

    if build_ext_dir is not None:
        build_ext_dir.mkdir(parents=True, exist_ok=True)

    for d in dialects:
        sid = d["id"]
        if only_ids and sid not in only_ids:
            continue
        core_path = out_dir / f"{sid}.dict.yaml"
        common_path = out_dir / f"{sid}_common.dict.yaml"
        frag_path = out_dir / f"{sid}_frag.dict.yaml"
        gram_path = out_dir / f"{sid}.gram"

        if baseline_git_ref:
            c_bytes = _git_show_bytes(out_dir, baseline_git_ref, f"{sid}.dict.yaml")
            m_bytes = _git_show_bytes(out_dir, baseline_git_ref, f"{sid}_common.dict.yaml")
            f_bytes = _git_show_bytes(out_dir, baseline_git_ref, f"{sid}_frag.dict.yaml")
            if c_bytes is None or m_bytes is None:
                raise ValueError(f"Missing {sid} dicts at git ref {baseline_git_ref}")
            core_entries = _parse_dict_entries_text(c_bytes.decode("utf-8"))
            common_entries = _parse_dict_entries_text(m_bytes.decode("utf-8"))
            frag_entries = _parse_dict_entries_text(f_bytes.decode("utf-8")) if f_bytes else []
        else:
            _c_hdr, core_entries = _read_dict_parts(core_path)
            _m_hdr, common_entries = _read_dict_parts(common_path)
            frag_entries = _read_dict_parts(frag_path)[1] if frag_path.exists() else []
        tu_map = tu_all.get(sid, {})

        c_s, w_s, m_s, f_s, stats = apply_v030_dialect_upgrade(
            d,
            core_entries,
            common_entries,
            frag_entries,
            resources=resources,
            tshetuinh_map=tu_map,
            wenbai_rules=wenbai_rules,
            variant_pairs=variant_pairs,
            colloquial_readings=colloquial_rules,
            top_k=common_top_k,
            max_len=max_len,
            beta=beta,
            sup_alpha=sup_alpha,
            word_scale_power=word_scale_power,
            min_word_wt=min_word_wt,
            core_word_floor=core_word_floor,
            char_boost=char_boost,
            pyhakka_mod=pyhakka_mod,
        )

        # Rewrite core weights strictly in-place (preserving exact L1 entries & order).
        core_all = {**c_s, **w_s}
        _rewrite_dict_weights_in_place(core_path, core_all, version=version)
        if frag_path.exists():
            _rewrite_dict_weights_in_place(frag_path, f_s, version=version)

        # Write upgraded L2 `_common.dict.yaml`.
        m_rows = _sort_entries(m_s)
        common_path.write_text(
            render_dict_yaml(
                name=f"{sid}_common",
                version=version,
                comment_line=(
                    f"{d['name']}·現代常用詞與純繁體補字層（H++ 1–8 調，含正統助詞 个、"
                    f"Hakka-TshetUinh 缺字補全、文白精校與 {common_top_k // 1000}k 詞級繁體擴編）"
                ),
                import_tables=(),
                sections=[(f"現代常用詞與繁體補字增補（v{version}）", m_rows)],
            ),
            encoding="utf-8",
            newline="\n",
        )

        # Clean Kangxi/`部份` keys, mirror `個→个`, and enrich `.gram` with open `essay.txt` co-occurrences.
        if mirror_grams and gram_path.exists():
            if baseline_git_ref:
                g_bytes = _git_show_bytes(out_dir, baseline_git_ref, f"{sid}.gram")
                if g_bytes is not None:
                    with tempfile.NamedTemporaryFile(suffix=".gram", delete=False) as tf:
                        tf.write(g_bytes)
                        src_g = Path(tf.name)
                    try:
                        gstats = enrich_and_clean_gram(
                            src_g, gram_path, tools_dir, es_words=resources.get("es_words")
                        )
                    finally:
                        src_g.unlink(missing_ok=True)
                else:
                    gstats = enrich_and_clean_gram(
                        gram_path, gram_path, tools_dir, es_words=resources.get("es_words")
                    )
            else:
                gstats = enrich_and_clean_gram(
                    gram_path, gram_path, tools_dir, es_words=resources.get("es_words")
                )
            stats["gram_mirror"] = gstats

        # Optional standalone `ext` 240k drop-in `_common.dict.yaml`.
        if build_ext_dir is not None:
            _ec_s, _ew_s, em_s, _ef_s, estats = apply_v030_dialect_upgrade(
                d,
                core_entries,
                common_entries,
                frag_entries,
                resources=resources,
                tshetuinh_map=tu_map,
                wenbai_rules=wenbai_rules,
                variant_pairs=variant_pairs,
                colloquial_readings=colloquial_rules,
                top_k=ext_top_k,
                max_len=max_len,
                beta=beta,
                sup_alpha=sup_alpha,
                word_scale_power=word_scale_power,
                min_word_wt=min_word_wt,
                core_word_floor=core_word_floor,
                char_boost=char_boost,
                pyhakka_mod=pyhakka_mod,
            )
            em_rows = _sort_entries(em_s)
            ext_comm_path = build_ext_dir / f"{sid}_common.dict.yaml"
            ext_comm_path.write_text(
                render_dict_yaml(
                    name=f"{sid}_common",
                    version=f"{version}-ext",
                    comment_line=(
                        f"{d['name']}·大容量擴展包 ext（{ext_top_k // 1000}k 純繁體詞級擴編；"
                        f"可替換同名 _common.dict.yaml，不改變 L1 核心詞表）"
                    ),
                    import_tables=(),
                    sections=[(f"大容量擴展詞庫（ext {ext_top_k // 1000}k）", em_rows)],
                ),
                encoding="utf-8",
                newline="\n",
            )
            stats["ext_common_entries"] = estats["common_entries"]

        report["dialects"][sid] = stats

    # Regenerate schemas, recipes, and README-consistent headers via run_sync.
    sync_info = run_sync(
        dialects=dialects,
        version=version,
        out_dir=out_dir,
        only_ids=only_ids,
        apply_common=False,
    )
    report["schemas_written"] = sync_info["schemas_written"]

    if build_ext_dir is not None:
        ext_readme = build_ext_dir / "README.txt"
        ext_readme.write_text(
            f"HakkaCL/rime-hakka v{version} Optional Extended Pack ({ext_top_k // 1000}k Pure-Traditional _common)\n"
            "Drop any hakka_<dialect>_common.dict.yaml into your Rime user folder to replace the default 100k table,\n"
            "then click Redeploy.\n",
            encoding="utf-8",
        )
        zip_path = build_ext_dir / f"rime-hakka-v{version}-ext-{ext_top_k // 1000}k.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(ext_readme, arcname="README.txt")
            for p in sorted(build_ext_dir.glob("hakka_*_common.dict.yaml")):
                zf.write(p, arcname=p.name)
        report["ext_zip"] = str(zip_path)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--mode",
        choices=("sync", "public", "full", "v030"),
        default="sync",
        help="sync, public, full, or v030 (Option A 100k _common v2 + TshetUinh + ortho-mirrored .gram)",
    )
    ap.add_argument(
        "--apply-upstream-common",
        action="store_true",
        help="Idempotently apply upstream/wenbai_literary.tsv and upstream/variant_borrow.tsv to *_common.dict.yaml",
    )
    ap.add_argument("--presets", type=Path, default=REPO_ROOT / "presets/dialects.yaml")
    ap.add_argument("--char-tables", type=Path, default=REPO_ROOT.parent / "Hakka-Char-Tables")
    ap.add_argument("--word-tables", type=Path, default=REPO_ROOT.parent / "Hakka-Word-Tables")
    ap.add_argument("--to-hakka", type=Path, default=REPO_ROOT.parent / "to-hakka")
    ap.add_argument("--priors", type=Path, default=REPO_ROOT / "data/corpus_priors.tsv")
    ap.add_argument("--common-chars", type=Path, default=REPO_ROOT / "data/common_chars.txt")
    ap.add_argument("--variant-borrow", type=Path, default=REPO_ROOT / "upstream/variant_borrow.tsv")
    ap.add_argument("--wenbai", type=Path, default=REPO_ROOT / "upstream/wenbai_literary.tsv")
    ap.add_argument("--colloquial", type=Path, default=REPO_ROOT / "upstream/colloquial_readings.tsv")
    ap.add_argument("--tshetuinh-table", type=Path, default=REPO_ROOT / "dist/tshetuinh_toned.json")
    ap.add_argument("--common-top-k", type=int, default=180_000)
    ap.add_argument("--baseline-git-ref", type=str, default=None, help="Read clean baseline dicts/grams from git ref in --mode v030")
    ap.add_argument("--build-ext-dir", type=Path, default=None)
    ap.add_argument("--ext-top-k", type=int, default=240_000)
    ap.add_argument("--corpora-dir", type=Path, default=None, help="Optional directory of <slug>.txt corpora for --mode full")
    ap.add_argument("--mc-pivot", type=Path, default=None, help="Optional mc_pivot_table.json for --mode full")
    ap.add_argument("--typeduck-dict", type=Path, default=None, help="Optional TypeDuck jyut6ping3.dict.yaml for --mode full")
    ap.add_argument("--typeduck-essay", type=Path, default=None, help="Optional TypeDuck essay.txt for --mode full")
    ap.add_argument("--rime-essay", type=Path, default=None, help="Optional Rime essay.txt for --mode full PanLex")
    ap.add_argument("--fit-crf", action="store_true", help="Fit Multi-Task Lattice CRF weights in --mode full")
    ap.add_argument("--hpylm-gram", action="store_true", help="Export .gram via 3-Tier HPYLM in --mode full")
    ap.add_argument("--tools-dir", type=Path, default=REPO_ROOT / "tools")
    ap.add_argument("--build-grams", action="store_true", help="Compile .gram binaries in --mode full")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT)
    ap.add_argument("--only", type=str, default="", help="Comma-separated schema IDs to build")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.presets.read_text(encoding="utf-8"))
    version = str(cfg.get("repo_version", "0.3.0"))
    dialects: list[dict[str, Any]] = cfg["dialects"]
    only_ids = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None

    if args.mode == "sync":
        summary = run_sync(
            dialects=dialects,
            version=version,
            out_dir=args.out_dir,
            only_ids=only_ids,
            apply_common=args.apply_upstream_common,
            variant_borrow_path=args.variant_borrow,
            wenbai_path=args.wenbai,
            colloquial_path=args.colloquial,
        )
    elif args.mode == "v030":
        if not args.typeduck_essay or not args.rime_essay:
            raise SystemExit("--mode v030 requires --typeduck-essay and --rime-essay")
        summary = run_v030(
            dialects=dialects,
            version=version,
            out_dir=args.out_dir,
            only_ids=only_ids,
            priors_path=args.priors,
            tshetuinh_path=args.tshetuinh_table,
            typeduck_essay_path=args.typeduck_essay,
            rime_essay_path=args.rime_essay,
            variant_borrow_path=args.variant_borrow,
            wenbai_path=args.wenbai,
            colloquial_path=args.colloquial,
            tools_dir=args.tools_dir,
            common_top_k=args.common_top_k,
            build_ext_dir=args.build_ext_dir,
            ext_top_k=args.ext_top_k,
            baseline_git_ref=args.baseline_git_ref,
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
            mc_pivot_path=args.mc_pivot,
            typeduck_dict_path=args.typeduck_dict,
            typeduck_essay_path=args.typeduck_essay,
            rime_essay_path=args.rime_essay,
            fit_crf=args.fit_crf,
            hpylm_gram=args.hpylm_gram,
            variant_borrow_path=args.variant_borrow,
            wenbai_path=args.wenbai,
            colloquial_path=args.colloquial,
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
