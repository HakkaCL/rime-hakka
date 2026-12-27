# 資料來源與授權聲明（NOTICE）

`HakkaCL/rime-hakka` 的輸入方案設定檔（`*.schema.yaml`）、Plum 1.0/2.0 配方（`recipe.yaml`、`recipe.toml`、`recipes/*.recipe.{yaml,toml}`）、構建腳本（`scripts/`、`scripts/compiler/`）與 `.gram` 編譯工具（`tools/hakka_gram_tool.cpp`）以 [MIT License](LICENSE) 開源發佈；內置標頭檔 `tools/darts.h`（`Darts-clone 0.32`）依其原始 [BSD-3-Clause](https://github.com/s-yata/darts-clone) 條款授權。

本倉庫產出的 Rime 詞典（`*.dict.yaml`）僅收錄**客觀「繁體字／詞—讀音—詞頻權重」對應事實**，不含任何原書釋義、普通話對譯、例句正文或書面版面，依各上游開源資料授權編譯：

## 1. 字音表與詞音表上游

- **[`HakkaCL/Hakka-Char-Tables`](https://github.com/HakkaCL/Hakka-Char-Tables)**（十點客家話字音表，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）
- **[`HakkaCL/Hakka-Word-Tables`](https://github.com/HakkaCL/Hakka-Word-Tables)**（九點客家話詞音表，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）
- **[`HakkaCL/to-hakka`](https://github.com/HakkaCL/to-hakka)**（標準惠陽腔字詞庫，[MIT](https://github.com/HakkaCL/to-hakka/blob/main/LICENSE)／[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）
- **香港本土語言保育協會 [`hkilang/TTS`](https://github.com/hkilang/TTS)**（香港新界客家話字詞表，[MIT License](https://github.com/hkilang/TTS)）

## 2. 詞頻統計先驗

- **`data/common_chars.txt`**：取自 [`nk2028/commonly-used-chinese-characters-and-words`](https://github.com/nk2028/commonly-used-chinese-characters-and-words)（4,159 常用漢字表，[CC0 1.0 Public Domain](https://creativecommons.org/publicdomain/zero/1.0/)）。
- **`data/corpus_priors.tsv`**：由客家話語料彙總所得之純數字字詞頻次與跨來源離散度統計（嚴格限定於上述公開繁體字詞表之詞目範圍內，不含任何句子、釋義或原文）。

## 3. 中古音樞紐、現代詞增補與語法模型

- **`Hakka-TshetUinh`（`gwongzau.js`／《廣韻》中古音切韻表）**：用於跨方言同源先驗與三階段中古音樞紐 G2P（[MIT License](https://github.com/nk2028)）。
- **[`TypeDuck-HK/schema`](https://github.com/TypeDuck-HK/schema)** 與 **Rime [`essay.txt`](https://github.com/rime/rime-essay)**：嚴格限定用於同源守衛先驗、三層 HPYLM Tier-0 平滑及獨立可開關的 `*_common.dict.yaml` 現代常用詞增補（不作客語核心詞頻預設）。
- **`*.gram` 二進位語法模型**：依循 [`lotem/librime-octagram`](https://github.com/lotem/librime-octagram)（BSD-3-Clause）官方 `Rime::Grammar/1.0` 格式編譯，僅含彙總後之 PMI 統計量，不含任何原文句子。**v0.2.4** 在原有詞頻與 `<EOS>` 統計之上，額外以開放授權書面客語語料彙總句內（非 `<EOS>`）PMI 增補統計：**客家話維基百科**（`hak.wikipedia.org`，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)）、**`i3thuan5/Elearning-Hakka`**（[MIT](https://github.com/i3thuan5/Elearning-Hakka)／臺灣政府資料開放授權條款 OGDL v1.0）及 **`moedict-data-tiengong`**（[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)）；嚴格排除 `CC BY-ND` 授權辭典例句於 `.gram` 編譯之外。

## 4. 反查依賴

- 普通話反查功能依賴 Rime 朙月拼音方案（`luna_pinyin`，[`rime/rime-luna-pinyin`](https://github.com/rime/rime-luna-pinyin)，LGPL-3.0，由使用者本地 Rime 環境提供，本倉庫不分發其檔案）。
