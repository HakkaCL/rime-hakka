# 資料來源與授權聲明（NOTICE）

`HakkaCL/rime-hakka` 的輸入方案設定檔（`*.schema.yaml`）、Plum 配方（`recipe.yaml`、`recipes/*.recipe.yaml`）與構建腳本（`scripts/`）以 [MIT License](LICENSE) 開源發佈。

本倉庫產出的 Rime 詞典（`*.dict.yaml`）僅收錄**客觀「繁體字／詞—讀音—詞頻權重」對應事實**，不含任何原書釋義、普通話對譯、例句正文或書面版面，依各上游開源資料授權編譯：

## 1. 字音表與詞音表上游

- **[`HakkaCL/Hakka-Char-Tables`](https://github.com/HakkaCL/Hakka-Char-Tables)**（十點客家話字音表，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）
- **[`HakkaCL/Hakka-Word-Tables`](https://github.com/HakkaCL/Hakka-Word-Tables)**（九點客家話詞音表，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）
- **[`HakkaCL/to-hakka`](https://github.com/HakkaCL/to-hakka)**（標準惠陽腔字詞庫，[MIT](https://github.com/HakkaCL/to-hakka/blob/main/LICENSE)／[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）
- **香港本土語言保育協會 [`hkilang/TTS`](https://github.com/hkilang/TTS)**（香港新界客家話字詞表，[MIT License](https://github.com/hkilang/TTS)）

## 2. 詞頻統計先驗

- **`data/common_chars.txt`**：取自 [`nk2028/commonly-used-chinese-characters-and-words`](https://github.com/nk2028/commonly-used-chinese-characters-and-words)（4,159 常用漢字表，[CC0 1.0 Public Domain](https://creativecommons.org/publicdomain/zero/1.0/)）。
- **`data/corpus_priors.tsv`**：由客家話語料彙總所得之純數字字詞頻次與跨來源離散度統計（嚴格限定於上述公開繁體字詞表之詞目範圍內，不含任何句子、釋義或原文）。

## 3. 反查依賴

- 普通話反查功能依賴 Rime 朙月拼音方案（`luna_pinyin`，[`rime/rime-luna-pinyin`](https://github.com/rime/rime-luna-pinyin)，LGPL-3.0，由使用者本地 Rime 環境提供，本倉庫不分發其檔案）。
