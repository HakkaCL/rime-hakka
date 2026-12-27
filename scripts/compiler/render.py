"""Deterministic renderer for `.schema.yaml`, `.dict.yaml`, and Plum 1.0/2.0 recipes."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Sequence

from .upstream import FRAG_DIALECTS


def build_algebra_lines(dialect: dict[str, Any]) -> list[tuple[str, str]]:
    """Build verified ordered Rime `speller/algebra` rules for `dialect`."""
    feat = dialect["features"]
    tones = set(dialect["tones"])
    has_checked = "7" in tones or "8" in tones
    rules: list[tuple[str, str]] = []

    if feat.get("has_meixian_iim"):
        rules.append(
            ("derive/^([zcs])ii([mnbd])([0-8]?)$/$1e$2$3/", "相容梅縣廣東客拼 em/en/eb/ed")
        )
    if feat.get("has_meixian_jqx"):
        rules.append(("derive/^zi(?!i)/ji/", "相容梅縣廣東客拼 ji/qi/xi"))
        rules.append(("derive/^ci(?!i)/qi/", ""))
        rules.append(("derive/^si(?!i)/xi/", ""))
    if feat.get("has_meixian_ng_to_n"):
        rules.append(
            ("derive/^ng([0-8]?)$/n$1/", "相容梅縣廣東客拼成音節鼻音 ng 寫作 n")
        )
    if feat.get("has_apical_ii"):
        if feat.get("has_rh"):
            rules.append(
                ("derive/^([zcs]h?|rh)ii([0-8]?)$/$1i$2/", "相容舌尖元音 ii 簡寫作 i")
            )
        elif feat.get("has_zh_ch_sh"):
            rules.append(
                ("derive/^([zcs]h?)ii([0-8]?)$/$1i$2/", "相容舌尖元音 ii 簡寫作 i")
            )
        else:
            rules.append(
                ("derive/^([zcs])ii([0-8]?)$/$1i$2/", "相容舌尖元音 ii 簡寫作 i")
            )
    if feat.get("has_oo"):
        rules.append(("derive/oo/o/", "相容長汀 oo 簡寫作 o"))
    if feat.get("has_ee"):
        rules.append(("derive/ee/e/", "相容大埔百侯 ee 簡寫作 e"))
    if feat.get("has_zh_ch_sh"):
        rules.append(("derive/^([zcs])h/$1/", "相容 zh/ch/sh 簡寫作 z/c/s"))
    if feat.get("has_rh"):
        rules.append(("derive/^rh/r/", "相容 rh 簡寫作 r"))

    rules.append(("derive/^i([aeo])/y$1/", "相容齊齒零聲母 y- 拼寫（如 ia→ya, ie→ye, ien→yen）"))
    rules.append(("derive/^iu([a-z])/yu$1/", "iu 帶韻尾時去 i：iun→yun, iung→yung, iud→yud, iug→yug, iui→yui"))
    rules.append(("derive/^iu([0-8]?)$/yiu$1/", "單獨 iu 保留 i：iu→yiu"))
    rules.append(("derive/^i([bdgmn])/yi$1/", "相容齊齒零聲母 yi- 拼寫（如 id→yid, in→yin）"))
    rules.append(("derive/^i([0-8]?)$/yi$1/", ""))
    rules.append(("derive/^u([aeio])/w$1/", "相容合口零聲母 w- 拼寫（如 ua→wa, ui→wi）"))
    rules.append(("derive/^u([bdgmn])/wu$1/", "相容合口零聲母 wu- 拼寫（如 un→wun, ud→wud）"))
    rules.append(("derive/^u([0-8]?)$/wu$1/", ""))

    if feat.get("enable_v_to_w"):
        rules.append(("derive/^v([aeiou])/w$1/", "相容民間以 w 代 v"))
    if feat.get("has_iiu"):
        rules.append(("derive/^iiu([0-8]?)$/iu$1/", "喉塞音 iiu（'iu）相容打 iu 出候選"))
    if has_checked:
        rules.append(("derive/b([0-8]?)$/p$1/", "相容入聲尾 -b/-d/-g 寫作 -p/-t/-k"))
        rules.append(("derive/d([0-8]?)$/t$1/", ""))
        rules.append(("derive/([aeiou])g([0-8]?)$/$1k$2/", ""))

    rules.append(("xform/[0-8]$//", "略去聲調輸入（詞典保留 1–8 調供候選標調與反查，數字鍵 1–9 專用於選詞）"))
    rules.append(("abbrev/^(ng|[zcs]h).+$/$1/", "雙字母聲母簡拼（ng, zh, ch, sh）"))
    rules.append(("abbrev/^([a-z]).+$/$1/", "首字母簡拼"))
    return rules


def render_schema_yaml(dialect: dict[str, Any], version: str) -> str:
    """Render a production Rime `.schema.yaml` matching v0.2.x grammar & OpenCC layout."""
    schema_id = dialect["id"]
    name = dialect["name"]
    desc = re.sub(r"([，。、；：（）「」])\s+", r"\1", dialect["description"])
    algebra_lines = build_algebra_lines(dialect)

    lines: list[str] = [
        "# Rime schema",
        "# encoding: utf-8",
        "",
        "schema:",
        f"  schema_id: {schema_id}",
        f"  name: {name}",
        f'  version: "{version}"',
        "  author:",
        "    - 客家話計算語言學工作組 HakkaCL <https://github.com/HakkaCL>",
        "  description: |",
        f"    {desc}",
        "  dependencies:",
        "    - luna_pinyin",
        "",
        "switches:",
        "  - name: ascii_mode",
        "    reset: 0",
        "    states: [ 中文, 西文 ]",
        "  - name: full_shape",
        "    states: [ 半角, 全角 ]",
        "  - name: ascii_punct",
        "    states: [ 。，, ．， ]",
        "  - options: [ noop, variants_hk, trad_tw ]",
        "    reset: 0",
        "    states: [ 原生繁體, 香港繁體, 臺灣繁體 ]",
        "",
        "engine:",
        "  processors:",
        "    - ascii_composer",
        "    - recognizer",
        "    - key_binder",
        "    - speller",
        "    - punctuator",
        "    - selector",
        "    - navigator",
        "    - express_editor",
        "  segmentors:",
        "    - ascii_segmentor",
        "    - matcher",
        "    - abc_segmentor",
        "    - punct_segmentor",
        "    - fallback_segmentor",
        "  translators:",
        "    - punct_translator",
        "    - script_translator",
        "    - reverse_lookup_translator",
        "  filters:",
        "    - simplifier@variants_hk",
        "    - simplifier@trad_tw",
        "    - uniquifier",
        "",
        "speller:",
        "  alphabet: zyxwvutsrqponmlkjihgfedcba",
        '  delimiter: " \'"',
        "  algebra:",
    ]

    if dialect["features"].get("has_nl_distinction"):
        lines.append(
            f"    # 泥來混同（單向 n- → l- 懶音，預設關閉；取消下行註釋或在 {schema_id}.custom.yaml 啟用後重新部署）"
        )
        lines.append("    # - derive/^n([aeiou])/l$1/")

    for rule, comment in algebra_lines:
        if comment:
            lines.append(f"    - {rule}  # {comment}")
        else:
            lines.append(f"    - {rule}")

    if not dialect["features"].get("enable_v_to_w"):
        lines.append(
            f"    # 如需將 v 併入 w，可在 {schema_id}.custom.yaml 透過 speller/algebra/+ 加入 - derive/^v([aeiou])/w$1/"
        )

    lines.extend(
        [
            "",
            "translator:",
            f"  dictionary: {schema_id}",
            "  spelling_hints: 8",
            "  contextual_suggestions: true",
            "  max_homophones: 7",
            "  max_homographs: 7",
            "",
            "grammar:",
            f"  language: {schema_id}",
            "  collocation_max_length: 4",
            "  collocation_min_length: 2",
            "  collocation_penalty: -1.5",
            "  non_collocation_penalty: -1.5",
            "  weak_collocation_penalty: -24",
            "  rear_penalty: -1.5",
            "",
            "reverse_lookup:",
            "  dictionary: luna_pinyin",
            '  prefix: "`"',
            "  suffix: \"'\"",
            "  tips: 〔普通話反查〕",
            "  preedit_format:",
            "    - xform/([nl])v/$1ü/",
            "    - xform/([nl])ue/$1üe/",
            "    - xform/([jqxy])v/$1u/",
            "  comment_format:",
            "    - xform/^/[/ ",
            "    - xform/$/]/",
            "",
            "variants_hk:",
            "  option_name: variants_hk",
            "  opencc_config: t2hk.json",
            "",
            "trad_tw:",
            "  option_name: trad_tw",
            "  opencc_config: t2tw.json",
            "",
            "punctuator:",
            "  import_preset: default",
            "",
            "key_binder:",
            "  import_preset: default",
            "",
            "recognizer:",
            "  import_preset: default",
            "  patterns:",
            "    reverse_lookup: \"^`[a-z']*'?$\"",
            "",
        ]
    )
    return "\n".join(line.replace("xform/^/[/ ", "xform/^/[/") for line in lines)


def render_dict_yaml(
    *,
    name: str,
    version: str,
    comment_line: str,
    import_tables: Sequence[str] = (),
    sections: Sequence[tuple[str, Sequence[tuple[str, str, int]]]] | None = None,
    entries: Sequence[tuple[str, str, int]] = (),
) -> str:
    """Render a strictly Traditional Rime `.dict.yaml`."""
    header = [
        "# Rime dictionary",
        "# encoding: utf-8",
        f"# {comment_line}",
        "# https://github.com/HakkaCL/rime-hakka",
        "",
        "---",
        f"name: {name}",
        f'version: "{version}"',
        "sort: by_weight",
        "use_preset_vocabulary: false",
    ]
    if import_tables:
        header.append("import_tables:")
        for tbl in import_tables:
            header.append(f"  - {tbl}")
    header.extend(["columns:", "  - text", "  - code", "  - weight", "...", ""])

    body: list[str] = []
    if sections is not None:
        for title, rows in sections:
            body.append(f"# {title}")
            for text, code, weight in rows:
                body.append(f"{text}\t{code}\t{weight}")
            body.append("")
    else:
        for text, code, weight in entries:
            body.append(f"{text}\t{code}\t{weight}")
        body.append("")

    return "\n".join(header + body)


def bump_dict_version_in_place(dict_path: Path, version: str) -> bool:
    """Update only the YAML frontmatter `version:` line of an existing `.dict.yaml`."""
    txt = dict_path.read_text(encoding="utf-8")
    new_txt, n = re.subn(
        r'^version:\s*"[^"]*"$',
        f'version: "{version}"',
        txt,
        count=1,
        flags=re.M,
    )
    if n != 1:
        raise ValueError(f"{dict_path.name}: expected exactly one version line, found {n}")
    if new_txt != txt:
        dict_path.write_text(new_txt, encoding="utf-8", newline="\n")
        return True
    return False


def _dialect_files(schema_id: str, include_frag: bool | None = None) -> tuple[list[str], list[str]]:
    """Return `(source_files, asset_files)` for one dialect."""
    use_frag = (schema_id in FRAG_DIALECTS) if include_frag is None else include_frag
    source = [
        f"{schema_id}.schema.yaml",
        f"{schema_id}.dict.yaml",
        f"{schema_id}_common.dict.yaml",
    ]
    if use_frag:
        source.append(f"{schema_id}_frag.dict.yaml")
    assets = [f"{schema_id}.gram"]
    return source, assets


def _format_toml_list(items: Sequence[str]) -> str:
    body = "\n".join(f'  "{item}",' for item in items)
    return f"[\n{body}\n]"


def _render_recipe_yaml(rx: str, desc: str, files: Sequence[str]) -> str:
    file_block = "\n  ".join(files)
    return "\n".join(
        [
            "# encoding: utf-8",
            "---",
            "recipe:",
            f"  Rx: {rx}",
            "  args:",
            "  description: >-",
            f"    {desc}",
            "install_files: >-",
            f"  {file_block}",
            "",
        ]
    )


def _render_recipe_toml(
    *,
    recipe_id: str,
    name: str,
    desc: str,
    source_files: Sequence[str],
    asset_files: Sequence[str],
    add_schemas: Sequence[str],
) -> str:
    add_list = ", ".join(f'"{sid}"' for sid in add_schemas)
    return "\n".join(
        [
            "[recipe]",
            f'id = "{recipe_id}"',
            f'name = "{name}"',
            f'description = "{desc}"',
            'dependencies = ["prelude", "luna-pinyin"]',
            "",
            "[install]",
            f"source = {_format_toml_list(source_files)}",
            f"assets = {_format_toml_list(asset_files)}",
            "",
            "[[steps]]",
            f"add = [{add_list}]",
            "",
        ]
    )


def render_plum_recipes(
    dialects: list[dict[str, Any]],
    version: str,
    out_dir: Path,
) -> None:
    """Generate complete Plum 1.0 (`.recipe.yaml`) and Plum 2.0 (`.recipe.toml`) sets."""
    all_ids = [d["id"] for d in dialects]
    nl_dist_ids = [d["id"] for d in dialects if d.get("features", {}).get("has_nl_distinction")]

    # Root default recipe: Standard Huiyang
    hy_src, hy_assets = _dialect_files("hakka_huiyang")
    (out_dir / "recipe.yaml").write_text(
        _render_recipe_yaml(
            "HakkaCL/rime-hakka",
            f"客家話 Rime 輸入方案 v{version}（預設標準惠陽腔；全繁體、H++ 1–8 調、四層模組化詞庫與 2.64 MB 客語語法模型、支援普通話反查）",
            [*hy_src, *hy_assets],
        ),
        encoding="utf-8",
        newline="\n",
    )
    (out_dir / "recipe.toml").write_text(
        _render_recipe_toml(
            recipe_id="hakka",
            name="客家話拼音",
            desc=f"客家話 Rime 輸入方案 v{version}（預設標準惠陽腔；全繁體、H++ 1–8 調、四層模組化詞庫與客語語法模型、支援普通話反查）",
            source_files=hy_src,
            asset_files=hy_assets,
            add_schemas=["hakka_huiyang"],
        ),
        encoding="utf-8",
        newline="\n",
    )

    recipes_dir = out_dir / "recipes"
    recipes_dir.mkdir(parents=True, exist_ok=True)

    # All 10 dialects
    all_yaml_files: list[str] = []
    all_src_files: list[str] = []
    all_asset_files: list[str] = []
    for sid in all_ids:
        src, assets = _dialect_files(sid)
        all_yaml_files.extend([*src, *assets])
        all_src_files.extend(src)
        all_asset_files.extend(assets)

    (recipes_dir / "all.recipe.yaml").write_text(
        _render_recipe_yaml(
            "recipes/all",
            f"客家話全部十個方言點 Rime 輸入方案 v{version}（四層模組化詞庫與客語語法模型）",
            all_yaml_files,
        ),
        encoding="utf-8",
        newline="\n",
    )
    (recipes_dir / "all.recipe.toml").write_text(
        _render_recipe_toml(
            recipe_id="hakka-all",
            name="客家話拼音（全部十腔）",
            desc=f"客家話全部十個方言點 Rime 輸入方案 v{version}（四層模組化詞庫與客語語法模型）",
            source_files=all_src_files,
            asset_files=all_asset_files,
            add_schemas=all_ids,
        ),
        encoding="utf-8",
        newline="\n",
    )

    # Individual dialect recipes
    for d in dialects:
        sid = d["id"]
        short_key = sid.removeprefix("hakka_")
        src, assets = _dialect_files(sid)
        if sid in FRAG_DIALECTS:
            desc = f"{d['name']} Rime 輸入方案 v{version}（全繁體、H++ 1–8 調、含現代詞增補、語料解碼短語與客語語法模型、支援普通話反查）"
        else:
            desc = f"{d['name']} Rime 輸入方案 v{version}（全繁體、H++ 1–8 調、含現代詞增補與客語語法模型、支援普通話反查）"
        (recipes_dir / f"{short_key}.recipe.yaml").write_text(
            _render_recipe_yaml(f"recipes/{short_key}", desc, [*src, *assets]),
            encoding="utf-8",
            newline="\n",
        )
        (recipes_dir / f"{short_key}.recipe.toml").write_text(
            _render_recipe_toml(
                recipe_id=f"hakka-{short_key}",
                name=d["name"],
                desc=desc,
                source_files=src,
                asset_files=assets,
                add_schemas=[sid],
            ),
            encoding="utf-8",
            newline="\n",
        )

    # Optional unidirectional n- -> l- lazy-sound patch + Plum 1.0 & 2.0 recipes
    (out_dir / "hakka_nl_fuzzy.yaml").write_text(
        "\n".join(
            [
                "# encoding: utf-8",
                "# 客家話泥來混同（單向 n- → l- 懶音）補丁",
                "# 僅將泥母 n- 併入來母 l-，不影響 ng-（如 𠊎 ngai、人 ngin）與成音節鼻音 n。",
                "",
                "patch:",
                '  "speller/algebra/+":',
                "    - derive/^n([aeiou])/l$1/",
                "    - abbrev/^l.+$/l/",
                "",
            ]
        ),
        encoding="utf-8",
        newline="\n",
    )
    (recipes_dir / "nl_fuzzy.recipe.yaml").write_text(
        "\n".join(
            [
                "# encoding: utf-8",
                "---",
                "recipe:",
                "  Rx: recipes/nl_fuzzy",
                "  args:",
                "    - schema=hakka_huiyang",
                "  description: >-",
                "    啟用泥來混同（單向 n- → l- 懶音，預設應用於標準惠陽腔）",
                "",
                "install_files: >-",
                "  hakka_nl_fuzzy.yaml",
                "",
                "patch_files:",
                "  ${schema:-hakka_huiyang}.custom.yaml:",
                "    - patch/+:",
                "        __include: hakka_nl_fuzzy:/patch",
                "",
            ]
        ),
        encoding="utf-8",
        newline="\n",
    )
    nl_values = ", ".join(f'"{sid}"' for sid in nl_dist_ids)
    (recipes_dir / "nl_fuzzy.recipe.toml").write_text(
        "\n".join(
            [
                "[recipe]",
                'id = "hakka-nl-fuzzy"',
                'name = "客家話泥來混同補丁（n- → l-）"',
                'description = "啟用泥來混同（單向 n- → l- 懶音，預設應用於標準惠陽腔，不影響 ng-）"',
                "",
                "[params.schema]",
                'default = "hakka_huiyang"',
                f"values = [{nl_values}]",
                'description = "要啟用泥來混同補丁的泥來分立方言方案 ID"',
                "",
                "[install]",
                'source = ["hakka_nl_fuzzy.yaml"]',
                "assets = []",
                "",
                "[[steps]]",
                'patch = { config = "{schema}", key = "__include", value = "hakka_nl_fuzzy:/patch" }',
                "",
            ]
        ),
        encoding="utf-8",
        newline="\n",
    )
