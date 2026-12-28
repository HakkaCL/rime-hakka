"""Unit & integration tests for the modular `scripts/compiler/` package."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from compiler.crf import (  # noqa: E402
    fit_multitask_lattice_crf,
    prepare_multitask_lattice_data,
    verify_multitask_gradient,
)
from compiler.gram import audit_gram_binary  # noqa: E402
from compiler.hpylm import (  # noqa: E402
    build_three_tier_hpylm,
    build_typeduck_ngrams,
    export_hpylm_to_gram,
)
from compiler.panlex import (  # noqa: E402
    WenbaiRule,
    apply_wenbai_to_common,
    build_borrowed_variant_entries,
    load_variant_borrow,
    load_wenbai_rules,
)
from validate_rime import load_dict_entries  # noqa: E402


def test_multitask_crf_gradient_exact() -> None:
    char_weights = {
        ("𠊎", "ngai2"): 1200,
        ("崖", "ngai2"): 250,
        ("係", "he5"): 950,
        ("系", "he5"): 300,
        ("食", "sid8"): 800,
        ("識", "sid7"): 450,
        ("飯", "fan5"): 700,
        ("客", "hag7"): 600,
        ("家", "ga1"): 650,
        ("人", "ngin2"): 900,
    }
    word_weights = {
        ("食飯", "sid8 fan5"): 900,
        ("客家", "hag7 ga1"): 550,
        ("家人", "ga1 ngin2"): 400,
    }
    clauses = [
        ("𠊎係客家人", ["ngai2", "he5", "hag7", "ga1", "ngin2"]),
        ("𠊎食飯", ["ngai2", "sid8", "fan5"]),
        ("客家人食飯", ["hag7", "ga1", "ngin2", "sid8", "fan5"]),
        ("係人", ["he5", "ngin2"]),
    ]
    mt_data = prepare_multitask_lattice_data(char_weights, word_weights, clauses)
    for margin in (0.0, 0.25):
        chk = verify_multitask_gradient(mt_data, lam=2.0, gamma_iso=0.25, margin=margin, n_check=15)
        assert chk["max_rel_err"] < 1e-5, f"margin={margin}: {chk}"

    cw_out, ww_out, info = fit_multitask_lattice_crf(
        char_weights, word_weights, clauses, lam=1.5, gamma_iso=0.20, maxiter=30, mt_data=mt_data
    )
    assert info["f_opt"] < info["f0"], f"Expected loss decrease: {info}"
    assert cw_out[("𠊎", "ngai2")] > cw_out[("崖", "ngai2")]
    assert ("食飯", "sid8 fan5") in ww_out


def test_three_tier_hpylm_and_gram_roundtrip(tmp_path: Path) -> None:
    td_essay = {"客家人": 5000, "食飯": 8000, "你好": 9000, "問題": 4000, "其實": 7500}
    td_ng = build_typeduck_ngrams(td_essay, branch="yuetai", ortho_map={})
    local_clauses = [
        "𠊎係客家人",
        "𠊎去食飯",
        "佢係客家人",
        "𠊎等去食飯",
        "佢唔係客家人",
        "你好啊",
        "食飯啊",
    ] * 4
    pan_clauses = [("客家人食飯", 1.0), ("你好嗎", 0.25), ("佢係好人", 1.0)] * 3
    char_weights = {
        ("𠊎", "ngai2"): 1000,
        ("係", "he5"): 900,
        ("佢", "gi2"): 800,
        ("客", "hag7"): 500,
        ("家", "ga1"): 500,
        ("人", "ngin2"): 700,
        ("食", "sid8"): 700,
        ("飯", "fan5"): 650,
        ("好", "hau3"): 600,
        ("啊", "a1"): 400,
    }
    lm = build_three_tier_hpylm(local_clauses, pan_clauses, td_ng, char_weights)
    assert lm.score_sequence("𠊎係客家人") < 0.0

    out_gram = tmp_path / "toy.gram"
    meta = export_hpylm_to_gram(
        lm,
        out_gram,
        REPO_ROOT / "tools",
        min_pmi_bg=0.05,
        min_pmi_tg_lift=0.05,
        min_pmi_eos=0.05,
    )
    assert out_gram.is_file()
    assert meta["n_bg"] > 0
    assert meta["n_eos"] > 0

    audit = audit_gram_binary(out_gram)
    assert audit["entries"] > 0
    assert audit["rear_alive"] > 0


def test_wenbai_and_variant_borrow_guards() -> None:
    core_cw = {
        ("清", "ciang1"): 500,
        ("清", "ceng1"): 4000,
        ("獨", "tug8"): 300,
        ("表", "biau3"): 2000,
        ("裏", "li3"): 1500,
        ("已", "i3"): 1000,
    }
    rules = [
        WenbaiRule("清", "hakka_toy", ("ciang",), ("ceng",), frozenset({"清明"}), "test"),
        # Must be skipped by dialect-closed guard (only 1 reading in core)
        WenbaiRule("獨", "hakka_toy", ("tug",), ("dug",), frozenset(), "single"),
    ]
    common = [
        ("清真寺", "ciang1 zheng1 cii6", 200),
        ("清明", "ciang1 miang2", 150),
        ("清楚", "ciang1 cu3", 100),
        ("清楚", "ceng1 cu3", 120),  # collision guard!
        ("獨立", "tug8 lib8", 80),
    ]
    updated, audit = apply_wenbai_to_common("hakka_toy", core_cw, common, rules)
    updated_map = {(w, c): wt for w, c, wt in updated}
    assert ("清真寺", "ceng1 zheng1 cii6") in updated_map
    assert ("清明", "ciang1 miang2") in updated_map  # excluded
    assert ("清楚", "ciang1 cu3") in updated_map and ("清楚", "ceng1 cu3") in updated_map  # collision kept both
    assert ("獨立", "tug8 lib8") in updated_map  # guard skipped
    assert any(a["status"] == "skipped_dialect_guard" and a["char"] == "獨" for a in audit)
    assert any(a["status"] == "skipped_collision" and a["word"] == "清楚" for a in audit)

    pairs = [
        ("錶", "表", "異體", "should borrow"),
        ("已", "表", "異體", "already in core, skip"),
        ("裡", "裏", "異體", "already in common, skip dup"),
    ]
    existing_common = [("裡", "li3", 500)]
    borrowed = build_borrowed_variant_entries(core_cw, existing_common, pairs, discount=0.15)
    assert borrowed == [("錶", "biau3", 300)]

    # Real repo tables load cleanly and are strictly idempotent on real *_common.dict.yaml
    repo_pairs = load_variant_borrow(REPO_ROOT / "upstream/variant_borrow.tsv")
    repo_rules = load_wenbai_rules(REPO_ROOT / "upstream/wenbai_literary.tsv")
    assert len(repo_pairs) == 40
    assert len(repo_rules) == 21
    checked_sids = {r.dialect_id for r in repo_rules} | {"hakka_huiyang", "hakka_hk"}
    for sid in sorted(checked_sids):
        _, c_entries = load_dict_entries(REPO_ROOT / f"{sid}.dict.yaml")
        _, m_entries = load_dict_entries(REPO_ROOT / f"{sid}_common.dict.yaml")
        c_w = {(w, c): wt for w, c, wt in c_entries if len(w) == 1}
        _u, wb_audit = apply_wenbai_to_common(sid, c_w, m_entries, repo_rules)
        assert not [a for a in wb_audit if a["status"] == "rewritten"], f"{sid} not idempotent: {wb_audit}"
        assert build_borrowed_variant_entries(c_w, m_entries, repo_pairs, discount=0.15) == [], (
            f"{sid} still has unborrowed variants"
        )


def test_v030_upgrade_and_gram_mirroring(tmp_path: Path) -> None:
    from compiler.gram import (
        build_gram_from_tsv,
        enrich_and_clean_gram,
        mirror_gram_orthography,
        read_gram_entries,
    )
    from compiler.v030_upgrade import apply_v030_dialect_upgrade, is_clean_trad_word

    # 1. Word-level Traditional filter retains polysemous Traditional words & blocks Simplified.
    assert is_clean_trad_word("阿里山", 5)
    assert is_clean_trad_word("公里", 5)
    assert is_clean_trad_word("游泳", 5)
    assert is_clean_trad_word("台灣", 5)
    assert is_clean_trad_word("分布", 5)
    assert not is_clean_trad_word("我们", 5)
    assert not is_clean_trad_word("中国", 5)
    assert not is_clean_trad_word("发展", 5)
    assert not is_clean_trad_word("的時候", 5)
    assert not is_clean_trad_word("沒有", 5)

    # 2. Lossless `.gram` mirroring is strictly idempotent (`個->个` and Kangxi->Modern Trad).
    src_tsv = tmp_path / "src.tsv"
    src_tsv.write_text("一個\t20.0\n作爲\t15.0\n爲人\t10.0\n好$\t5.0\n", encoding="utf-8")
    g_path = tmp_path / "toy.gram"
    build_gram_from_tsv(src_tsv, g_path, REPO_ROOT / "tools")
    s1 = mirror_gram_orthography(g_path, g_path, REPO_ROOT / "tools")
    assert s1["added_ge"] >= 1 and s1["added_kx"] >= 1
    e1 = read_gram_entries(g_path)
    assert "一个" in e1 and "一個" in e1
    assert abs(e1["一个"] - e1["一個"]) < 1e-3
    assert "作為" in e1 and "作爲" in e1
    assert e1["作為"] > e1["作爲"]
    # Run twice -> exact idempotency!
    mirror_gram_orthography(g_path, g_path, REPO_ROOT / "tools")
    e2 = read_gram_entries(g_path)
    assert e1 == e2

    # 2b. `enrich_and_clean_gram` migrates Kangxi/`部份` cleanly, mirrors `個->个`, and is idempotent.
    enr_src = tmp_path / "enr_src.tsv"
    enr_src.write_text("一個\t20.0\n成爲\t15.0\n部份\t12.0\n好$\t5.0\n", encoding="utf-8")
    enr_g = tmp_path / "enr.gram"
    build_gram_from_tsv(enr_src, enr_g, REPO_ROOT / "tools")
    es_toy = {"社會": 500, "經濟": 400, "使用": 600}
    enrich_and_clean_gram(enr_g, enr_g, REPO_ROOT / "tools", es_words=es_toy, bg_min_c=100, tg_min_c=100)
    ge1 = read_gram_entries(enr_g)
    assert "成為" in ge1 and "成爲" not in ge1
    assert "部分" in ge1 and "部份" not in ge1
    assert "一个" in ge1 and "一個" in ge1
    enrich_and_clean_gram(enr_g, enr_g, REPO_ROOT / "tools", es_words=es_toy, bg_min_c=100, tg_min_c=100)
    ge2 = read_gram_entries(enr_g)
    assert ge1 == ge2

    # 3. `apply_v030_dialect_upgrade` keeps L1 headwords untouched, lifts L1 across tone mismatch,
    #    demotes Kangxi/`部份` variants, adds `个`, rescales to 1e8, deterministic.
    dialect = {"id": "hakka_huiyang", "slug": "huiyang", "tones": ["1", "2", "3", "5", "7", "8"]}
    core = [
        ("𠊎", "ngai2", 500000),
        ("係", "he5", 300000),
        ("唔", "m1", 300000),
        ("佢", "gi2", 250000),
        ("食", "sid8", 200000),
        ("飯", "fan5", 200000),
        ("人", "ngin2", 250000),
        ("個", "go5", 60000),
        ("為", "vui2", 1000),
        ("爲", "vui2", 5000),
        ("日", "ngid7", 50000),
        ("頭", "teu2", 50000),
        ("使", "su3", 20000),
        ("用", "iung5", 25000),
        ("成", "sin2", 20000),
        ("食飯", "sid8 fan5", 100000),
        ("日頭", "ngid7 teu2", 80000),
        ("唔係", "m1 he5", 90000),
        ("攤屍", "tan1 si1", 1632),
        # L1 reading (`si3 iung5`) differs from top-char G2P (`su3 iung5`) -> must still get lifted!
        ("使用", "si3 iung5", 2000),
        ("成為", "sin2 vui2", 1000),
        ("成爲", "sin2 vui2", 4000),
    ]
    resources = {
        "td_all": {"為": 50000, "人": 60000, "台灣": 40000},
        "td_chars": {"為": 50000, "人": 60000, "灣": 20000},
        "cp_uni": {"人": 700000},
        "word_pool": [("使用", 280.0), ("台灣", 120.0), ("游泳", 80.0)],
        "char_ppm": {"灣": 30.0},
        "hakka_words": [("客家人", 50.0)],
    }
    tu_map = {"灣": ["van1"], "台": ["toi2"], "游": ["iu2"], "泳": ["iung3"]}
    c1, w1, m1, f1, st1 = apply_v030_dialect_upgrade(
        dialect, core, [], [],
        resources=resources, tshetuinh_map=tu_map,
        wenbai_rules=[], variant_pairs=[], top_k=10,
    )
    c2, w2, m2, f2, _ = apply_v030_dialect_upgrade(
        dialect, core, [], [],
        resources=resources, tshetuinh_map=tu_map,
        wenbai_rules=[], variant_pairs=[], top_k=10,
    )
    assert (c1, w1, m1, f1) == (c2, w2, m2, f2)
    assert set(c1) | set(w1) == {(w, c) for w, c, _ in core}  # zero L1 headword additions!
    assert ("个", "ge5") in m1
    assert ("灣", "van1") in m1
    assert c1[("為", "vui2")] > c1[("爲", "vui2")]
    assert w1[("成為", "sin2 vui2")] > w1[("成爲", "sin2 vui2")]
    assert st1["l1_tone_lifted"] >= 1
    assert st1["kx_demoted"] >= 1
    assert 99_900_000 <= st1["total_weight"] <= 100_100_000
    assert st1["floor_discounted"] == 1

