# rime-hakka｜客家話 Rime 輸入方案

[![CI](https://github.com/HakkaCL/rime-hakka/actions/workflows/ci.yml/badge.svg)](https://github.com/HakkaCL/rime-hakka/actions/workflows/ci.yml)

適用於 Rime（鼠鬚管 Squirrel／小狼毫 Weasel／中州韻 Fcitx5-Rime／同文 Trime／倉輸入法）的客家話拼音輸入方案（**v0.2.1**），預設採用**標準惠陽腔**（`hakka_huiyang`，收錄 9,852 單字、26,634 原生詞彙，並附帶 9,880 條現代常用詞增補與 2.35 MB 官方客語語法模型）。

- **全繁體詞庫**：單字與詞彙均為繁體中文，不含簡體詞條。
- **H++ 1–8 調詞典＋純字母無調輸入**：詞典完整保留 H++ 1–8 調（用於候選標調提示與普通話反查），日常直接無調連打，數字鍵 `1–9` 專心選詞。
- **客語上下文語法模型（`.gram`）**：每個方言點內建 2.23–2.45 MB 官方 `Rime::Grammar/1.0`（`librime-octagram`）語法模型，大幅提升整句連打與模糊音容錯準確率（`<1 ms`）；鼠鬚管 ≥ 1.0、小狼毫 ≥ 0.15、Fcitx5-Rime、倉輸入法、同文新版皆原生支援，未內建 `octagram` 的舊版前端會自動優雅退化為獨立詞典而不會報錯。
- **可開關現代常用詞增補（`_common.dict.yaml`）**：透過《廣韻》中古音樞紐＋聲調類 G2P 與防劫持權重上限生成，補齊「其實、手機、銀行、電腦」等日常現代詞，同時保護客語原生口語搭配不被劫持，核心方言詞典與增補表分離存放；**v0.2.1** 進一步針對零連續語料方言點（香港、寶安、惠東、淡水）加入多字讀音質量校準與未見古舊詞條折扣，顯著改善香港新界腔與深圳寶安腔的常用詞與口語多音字排序。
- **相容常見拼寫習慣**：`y-`/`w-` 零聲母、`-p/-t/-k` 入聲尾、`v-→w-` 與首字母簡拼皆可直輸。
- **普通話反查**：按 `` ` `` 鍵輸入普通話拼音，即時查出對應漢字與客拼讀音。
- **客語專屬詞頻**：停用官話預設詞頻，總權重對齊 `librime` 內部 10⁸ 尺度，`𠊎、佢、係、唔、食、屋下` 等日常客語字詞優先排序（校準框架與說明見 [`docs/weighting-algorithm.md`](docs/weighting-algorithm.md)）。

---

## 安裝方式

### 方式一：東風破（Plum）安裝（推薦）

```bash
# 預設僅安裝標準惠陽腔（hakka_huiyang）
bash rime-install HakkaCL/rime-hakka
```

> 普通話反查需要本地已安裝朙月拼音；若尚未安裝，執行 `bash rime-install luna-pinyin` 即可。

### 方式二：手動下載安裝

1. 從 [Releases](https://github.com/HakkaCL/rime-hakka/releases) 下載 `rime-hakka.zip`（標準惠陽腔）並解壓；
2. 將 `hakka_huiyang.schema.yaml`、`hakka_huiyang.dict.yaml`、`hakka_huiyang_common.dict.yaml` 與 `hakka_huiyang.gram` 複製到 Rime 用戶目錄：
   - **macOS（鼠鬚管 Squirrel）**：`~/Library/Rime/`
   - **Windows（小狼毫 Weasel）**：`%APPDATA%\Rime\`
   - **Linux（Fcitx5-Rime）**：`~/.local/share/fcitx5/rime/`
   - **Android（同文 Trime）／iOS（倉輸入法）**：App 對應的 `rime` 目錄
3. 參考 [`default.custom.yaml.example`](default.custom.yaml.example) 將 `hakka_huiyang` 加入 `default.custom.yaml` 的 `schema_list`，點擊「重新部署」後按 `` Ctrl+` ``（或 `F4`）切換啟用。

---

## 打字與按鍵說明

### 1. 無調連打與選詞

- 直接輸入純字母即可整句連打，`Space` 與數字鍵 `1–9` 照常選詞，例如輸入 `ngai he hag ga ngin` → `𠊎係客家人`，`sid fan` → `食飯`。
- 詞典內部完整保留 H++ 1–8 調（標準惠陽腔為六調 `1` 陰平、`2` 陽平、`3` 上聲、`5` 去聲、`7` 陰入、`8` 陽入），候選詞旁與普通話反查皆會自動顯示完整帶調客拼。

### 2. 常見拼寫相容

| 習慣 | 規範寫法 | 相容輸入 |
|---|---|---|
| 齊齒／合口零聲母 | `i-` / `u-`（如 `id7`、`iu1`、`un1`） | `y-` / `yi-` / `w-` / `wu-`（`yid`、`yu`、`wun`） |
| 入聲韻尾 | `-b` / `-d` / `-g` | `-p` / `-t` / `-k`（`sit`、`hak`、`yip`） |
| 聲母 `v-` | `v-`（如 `va5`、`vug7`） | `w-`（`wa`、`wuk`） |
| 簡拼 | 完整拼音 | 首字母或雙字母聲母 `ng` |

### 3. 普通話反查

輸入反引號 `` ` `` 後鍵入普通話拼音（如 `` `chifan ``、`` `shuijiao ``、`` `xi'an ``），候選詞旁即以 `[...]` 顯示對應的 H++ 客拼讀音。

### 4. 泥來混同（`n- → l-` 懶音，預設關閉）

標準惠陽腔預設保持泥來分立（`n-` 與 `l-` 區分）。若日常口語習慣將泥母 `n-` 讀作 `l-`（如打 `la` 出 `拿`、`lam` 出 `男／南`、`li` 出 `你`、`lan` 出 `難`、`lui` 出 `內`；**單向 `n- → l-`**，不影響 `ng-` 如 `𠊎`/`人`，候選旁仍顯示規範 `n-` 讀音），可任選其一方式開啟：

- **方式一：東風破一鍵啟用（推薦，升級方案不丟設定）**

  ```bash
  bash rime-install HakkaCL/rime-hakka:recipes/nl_fuzzy
  # 如需套用到其他泥來分立方案（例如梅縣腔）：
  # bash rime-install HakkaCL/rime-hakka:recipes/nl_fuzzy:schema=hakka_meixian
  ```

- **方式二：手動補丁（升級不丟設定）**

  在 Rime 用戶目錄新建或編輯 `hakka_huiyang.custom.yaml`，加入：

  ```yaml
  patch:
    "speller/algebra/+":
      - derive/^n([aeiou])/l$1/
      - abbrev/^l.+$/l/
  ```

- **方式三：** 直接取消 `hakka_huiyang.schema.yaml` 內 `# - derive/^n([aeiou])/l$1/` 前的 `#` 號。

修改後點擊「**重新部署**」即生效；如需關閉恢復泥來分立，刪除上述補丁行（或加回 `#` 號）並重新部署即可。

### 5. 關閉候選注音提示、語法模型或現代詞增補（可選）

方案預設在候選詞旁顯示客拼讀音以便核對聲調；如需關閉，在 `hakka_huiyang.custom.yaml` 加入：

```yaml
patch:
  translator/spelling_hints: 0
```

- **如需停用 `.gram` 語法模型**（改回純單元詞頻解碼），在 `hakka_huiyang.custom.yaml` 加入 `translator/contextual_suggestions: false` 與 `grammar/language: ""` 並重新部署。
- **如需停用現代常用詞增補**（僅保留田野原生方言詞典），在 `hakka_<方言>.dict.yaml` 的 `import_tables:` 下方註釋掉 `- hakka_<方言>_common`（或刪除該行）並重新部署即可。

---

## 其他方言點（可選）

預設安裝不會下載其他方言點檔案。若需使用其他客家方言點，可透過東風破按需單獨安裝，或於 [Releases](https://github.com/HakkaCL/rime-hakka/releases) 下載對應單獨壓縮包：

```bash
# 按需安裝單一方言點（例：梅縣腔）
bash rime-install HakkaCL/rime-hakka:recipes/meixian

# 或一次安裝全部方言點
bash rime-install HakkaCL/rime-hakka:recipes/all
```

| 東風破配方 | 方案 ID | 顯示名稱 | 調號 | 單字 | 原生詞 | ＋現代詞 | `.gram` | 備註 |
|---|---|---|---|---:|---:|---:|---:|---|
| `recipes/meixian` | `hakka_meixian` | 客家話·梅縣腔 | `123578` | 2,886 | 4,087 | +6,433 | 2.40 MB | 相容 `em/en/eb/ed`、`ji/qi/xi`、`ii→i` |
| `recipes/changting` | `hakka_changting` | 客家話·長汀腔 | `12356` | 4,714 | 16,120 | +8,760 | 2.45 MB | 五調無入聲；相容 `oo→o`、`zh/ch/sh→z/c/s`、`rh→r`、`ii→i` |
| `recipes/xingning` | `hakka_xingning` | 客家話·興寧腔 | `123578` | 7,251 | 5,787 | +11,179 | 2.40 MB | 相容 `zh/ch/sh→z/c/s`、`rh→r`、`ii→i` |
| `recipes/wuhua` | `hakka_wuhua` | 客家話·五華腔 | `123578` | 4,804 | 3,214 | +11,811 | 2.24 MB | 華城；相容 `zh/ch/sh→z/c/s`、`rh→r`、`ii→i` |
| `recipes/dabu` | `hakka_dabu` | 客家話·大埔百侯腔 | `123578` | 3,728 | 2,099 | +11,538 | 2.35 MB | 相容 `ee→e`、`zh/ch/sh→z/c/s`、`rh→r`、`ii→i` |
| `recipes/baoan` | `hakka_baoan` | 客家話·深圳寶安腔 | `123578` | 15,506 | 60,867 | +6,760 | 2.25 MB | 喉塞音 `'iu` 寫作 `iiu` 並相容 `iu` |
| `recipes/hk` | `hakka_hk` | 客家話·香港新界腔 | `123578` | 9,833 | 26,634 | +9,888 | 2.25 MB | 喉塞音 `'iu` 寫作 `iiu` 並相容 `iu` |
| `recipes/huidong` | `hakka_huidong` | 客家話·惠東大嶺腔 | `123578` | 967 | 760 | +2,570 | 2.23 MB | 地方土語精簡詞庫 |
| `recipes/danshui` | `hakka_danshui` | 客家話·惠陽淡水腔 | `123578` | 790 | 607 | +2,386 | 2.23 MB | 地方土語精簡詞庫；相容 `ii→i` |

---

## 參與開發與本地重建

詞庫由同級目錄的 [`Hakka-Char-Tables`](https://github.com/HakkaCL/Hakka-Char-Tables)、[`Hakka-Word-Tables`](https://github.com/HakkaCL/Hakka-Word-Tables) 與 [`to-hakka`](https://github.com/HakkaCL/to-hakka) 生成：

```bash
python3 scripts/build_rime.py      # 重新生成方案、詞典與 Plum 配方
python3 scripts/validate_rime.py   # 執行方案、音節與排序校驗
```

## 授權

- **方案設定、配方與腳本**：[MIT License](LICENSE)
- **資料來源與授權歸屬**：詳見 [NOTICE.md](NOTICE.md)
