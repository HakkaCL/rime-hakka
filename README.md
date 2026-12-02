# rime-hakka｜客家話多腔 Rime 輸入方案

[![CI](https://github.com/HakkaCL/rime-hakka/actions/workflows/ci.yml/badge.svg)](https://github.com/HakkaCL/rime-hakka/actions/workflows/ci.yml)

適用於 Rime（鼠鬚管 Squirrel／小狼毫 Weasel／中州韻 Fcitx5-Rime／同文 Trime／倉輸入法）的多腔調客家話拼音輸入方案。

- **全繁體詞庫**：單字與詞彙均為繁體中文，不含簡體詞條。
- **H++ 1–8 調詞典＋純字母無調輸入**：詞典完整保留 H++ 1–8 調（用於候選標調提示與普通話反查），日常直接無調連打，數字鍵 `1–9` 專心選詞。
- **相容常見拼寫習慣**：`y-`/`w-` 零聲母、`-p/-t/-k` 入聲尾、`v-→w-`、`ii→i`、各腔特色簡寫與首字母簡拼皆可直輸。
- **普通話反查**：按 `` ` `` 鍵輸入普通話拼音，即時查出對應漢字與客拼讀音。
- **客語專屬詞頻**：停用官話預設詞頻，`𠊎、佢、係、唔、食、屋下` 等日常客語字詞優先排序（演算法見 [`docs/weighting-algorithm.md`](docs/weighting-algorithm.md)）。

---

## 收錄方案

| 方案 ID | 顯示名稱 | 片區 | 調號 | 單字 | 詞彙 | 說明 |
|---|---|---|---|---:|---:|---|
| `hakka_huiyang` | **客家話·標準惠陽腔** | 粵臺·梅惠 | `123578` | 9,852 | 26,634 | 預設推薦（標準惠陽／新惠通用） |
| `hakka_baoan` | 客家話·深圳寶安腔 | 粵臺·梅惠 | `123578` | 15,505 | 60,867 | 收詞最全；`'iu` 寫作 `iiu` 並相容 `iu` |
| `hakka_hk` | 客家話·香港新界腔 | 粵臺·梅惠 | `123578` | 9,828 | 26,634 | `'iu` 寫作 `iiu` 並相容 `iu` |
| `hakka_changting` | 客家話·長汀腔 | 汀州片 | `12356` | 4,714 | 16,120 | 福建長汀（五調無入聲） |
| `hakka_xingning` | 客家話·興寧腔 | 粵臺·梅惠 | `123578` | 7,241 | 5,774 | 廣東興寧 |
| `hakka_meixian` | 客家話·梅縣腔 | 粵臺·梅惠 | `123578` | 2,886 | 4,087 | 廣東梅縣（相容廣東客拼習慣） |
| `hakka_wuhua` | 客家話·五華腔 | 粵臺·梅惠 | `123578` | 4,803 | 3,214 | 廣東五華華城 |
| `hakka_dabu` | 客家話·大埔百侯腔 | 粵臺·梅惠 | `123578` | 3,728 | 2,099 | 廣東大埔百侯 |
| `hakka_huidong` | 客家話·惠東大嶺腔 | 粵臺·梅惠 | `123578` | 966 | 760 | 地方土語精簡詞庫（`recipes/all` 或單裝） |
| `hakka_danshui` | 客家話·惠陽淡水腔 | 粵臺·梅惠 | `123578` | 790 | 607 | 地方土語精簡詞庫（`recipes/all` 或單裝） |

---

## 安裝方式

### 方式一：東風破（Plum）安裝（推薦）

```bash
# 預設安裝主力八腔（惠陽、梅縣、長汀、興寧、五華、大埔百侯、深圳寶安、香港新界）
bash rime-install HakkaCL/rime-hakka

# 安裝全部十腔（含惠東大嶺、惠陽淡水）
bash rime-install HakkaCL/rime-hakka:recipes/all

# 或按需只裝單一腔調（可替換為 huiyang / meixian / changting / xingning / wuhua / dabu / baoan / hk / huidong / danshui）
bash rime-install HakkaCL/rime-hakka:recipes/huiyang
```

> 普通話反查需要本地已安裝朙月拼音；若尚未安裝，執行 `bash rime-install luna-pinyin` 即可。

### 方式二：手動下載安裝

1. 從 [Releases](https://github.com/HakkaCL/rime-hakka/releases) 下載 `rime-hakka-main8.zip`（或單腔 `rime-hakka-<腔調>.zip`）並解壓；
2. 將 `*.schema.yaml` 與 `*.dict.yaml` 複製到 Rime 用戶目錄：
   - **macOS（鼠鬚管 Squirrel）**：`~/Library/Rime/`
   - **Windows（小狼毫 Weasel）**：`%APPDATA%\Rime\`
   - **Linux（Fcitx5-Rime）**：`~/.local/share/fcitx5/rime/`
   - **Android（同文 Trime）／iOS（倉輸入法）**：App 對應的 `rime` 目錄
3. 參考 [`default.custom.yaml.example`](default.custom.yaml.example) 將需要的方案加入 `default.custom.yaml` 的 `schema_list`，點擊「重新部署」後按 `` Ctrl+` ``（或 `F4`）切換啟用。

---

## 打字與按鍵說明

### 1. 無調連打與選詞

- 直接輸入純字母即可整句連打，`Space` 與數字鍵 `1–9` 照常選詞，例如標準惠陽腔輸入 `ngai he hag ga ngin` → `𠊎係客家人`，`sid fan` → `食飯`。
- 詞典內部完整保留 H++ 1–8 調（`1` 陰平、`2` 陽平、`3` 上聲、`5` 陰去／去、`6` 陽去、`7` 陰入、`8` 陽入），候選詞旁與普通話反查皆會自動顯示完整帶調客拼。

### 2. 常見拼寫相容

| 習慣 | 規範寫法 | 相容輸入 | 適用方案 |
|---|---|---|---|
| 喉塞音 `'iu` | `iiu`（如 `歐 iiu1`） | 直接打 `iu` 亦會帶出候選 | 深圳寶安、香港新界 |
| 齊齒／合口零聲母 | `i-` / `u-`（如 `id7`、`iu1`、`un1`） | `y-` / `yi-` / `w-` / `wu-`（`yid`、`yu`、`wun`） | 全部 |
| 入聲韻尾 | `-b` / `-d` / `-g` | `-p` / `-t` / `-k`（`sit`、`hak`、`yip`） | 全部入聲腔 |
| 聲母 `v-` | `v-`（如 `va5`、`vug7`） | `w-`（`wa`、`wuk`） | 全部（長汀預設關閉，可自行開啟） |
| 舌尖元音 `ii` | `zii` / `zhii` / `rhii` | `zi` / `zhi` / `ri` | 梅縣、長汀、興寧、五華、大埔、淡水 |
| 翹舌／捲舌聲母 | `zh` / `ch` / `sh` / `rh` | `z` / `c` / `s` / `r` | 長汀、興寧、五華、大埔 |
| 腔調特色拼法 | 梅縣 `iim/iin/iib/iid`、`zi/ci/si`<br>長汀 `oo`、大埔 `ee` | 梅縣 `em/en/eb/ed`、`ji/qi/xi`<br>長汀 `o`、大埔 `e` | 對應腔調 |
| 簡拼 | 完整拼音 | 首字母或雙字母聲母（`ng`/`zh`/`ch`/`sh`） | 全部 |

### 3. 普通話反查

輸入反引號 `` ` `` 後鍵入普通話拼音（如 `` `chifan ``、`` `shuijiao ``、`` `xi'an ``），候選詞旁即以 `[...]` 顯示當前腔調的 H++ 客拼讀音。

### 4. 關閉候選注音提示（可選）

方案預設在候選詞旁顯示客拼讀音以便核對聲調；如需關閉，在 `<方案ID>.custom.yaml` 加入：

```yaml
patch:
  translator/spelling_hints: 0
```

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
