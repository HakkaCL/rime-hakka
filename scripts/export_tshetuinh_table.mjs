#!/usr/bin/env node
/**
 * Export toned H++ readings for all 10 HakkaCL/rime-hakka dialects from
 * sibling `Hakka-TshetUinh/dist/index.js` (MIT), strictly from open lexicons.
 *
 * Usage:
 *   node scripts/export_tshetuinh_table.mjs \
 *     --out /path/to/tshetuinh_toned.json \
 *     --sources /path/to/typeduck_essay.txt,/path/to/essay.txt,data/corpus_priors.tsv,data/common_chars.txt
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..");

function parseArgs(argv) {
  const args = {
    out: path.join(REPO_ROOT, "dist", "tshetuinh_toned.json"),
    tu: path.resolve(REPO_ROOT, "..", "Hakka-TshetUinh", "dist", "index.js"),
    sources: [
      path.join(REPO_ROOT, "data", "corpus_priors.tsv"),
      path.join(REPO_ROOT, "data", "common_chars.txt"),
    ],
  };
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--out" && argv[i + 1]) args.out = path.resolve(argv[++i]);
    else if (argv[i] === "--tu" && argv[i + 1]) args.tu = path.resolve(argv[++i]);
    else if (argv[i] === "--sources" && argv[i + 1]) {
      args.sources = argv[++i].split(",").filter(Boolean).map((p) => path.resolve(p));
    }
  }
  return args;
}

const DIALECT_MAP = {
  hakka_changting: "changting",
  hakka_xingning: "xingning",
  hakka_meixian: "meixian",
  hakka_dabu: "dabu_baihou",
  hakka_wuhua: "wuhua",
  hakka_huiyang: "huiyang_1987",
  hakka_hk: "hongkong_newterritories",
  hakka_baoan: "shenzhen_baoan",
  hakka_huidong: "huidong_daling",
  hakka_danshui: "huiyang_danshui",
};

function normToned(tuName, raw) {
  let s = String(raw || "").trim().toLowerCase();
  if (!s) return "";
  // Handle leading glottal stop `'iu` -> `iiu` (H++ convention for Bao'an / HK).
  s = s.replace(/^'iu/, "iiu").replace(/[^a-z0-8]/g, "");
  const m = s.match(/^([a-z]+)([0-8])$/);
  if (!m) return "";
  let [, body, tone] = m;

  if (tuName === "hongkong_newterritories") {
    if (body.startsWith("yi")) body = "i" + body.slice(2);
    else if (body.startsWith("y")) body = "i" + body.slice(1);
    if (body.endsWith("p")) body = body.slice(0, -1) + "b";
    else if (body.endsWith("t")) body = body.slice(0, -1) + "d";
    else if (body.endsWith("k")) body = body.slice(0, -1) + "g";
    if (tone === "4") tone = "5";
    else if (tone === "5") tone = "7";
    else if (tone === "6") tone = "8";
  } else if (tuName === "huiyang_1987") {
    body = body.replace(/([zcs])ii$/, "$1i");
    body = body.replace(/ia([nd])$/, "ie$1");
  }
  return body + tone;
}

const HAN_RE = /[\u3400-\u9fff\U00020000-\U0002fa1f]/g;

const args = parseArgs(process.argv.slice(2));
const TU = await import(`file://${args.tu}`);

const chars = new Set();
for (const src of args.sources) {
  if (!fs.existsSync(src)) continue;
  const txt = fs.readFileSync(src, "utf8");
  const matches = txt.match(HAN_RE);
  if (matches) {
    for (const ch of matches) chars.add(ch);
  }
}
console.log(`Collected ${chars.size} unique Han chars from ${args.sources.length} sources`);

const out = {};
for (const [sid, tuName] of Object.entries(DIALECT_MAP)) {
  const tbl = {};
  let covered = 0;
  for (const ch of chars) {
    let res;
    try {
      res = TU.from字頭(tuName, ch);
    } catch {
      continue;
    }
    if (!res || !res.length) continue;
    const counts = new Map();
    for (const r of res) {
      const syl = normToned(tuName, r.推導結果);
      if (!syl) continue;
      counts.set(syl, (counts.get(syl) || 0) + 1);
    }
    if (!counts.size) continue;
    tbl[ch] = [...counts.entries()]
      .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
      .map(([k]) => k);
    covered++;
  }
  out[sid] = tbl;
  console.log(`  ${sid.padEnd(16)} (${tuName}): ${covered}/${chars.size} chars`);
}

fs.mkdirSync(path.dirname(args.out), { recursive: true });
fs.writeFileSync(args.out, JSON.stringify(out), "utf8");
console.log(`Wrote ${args.out}`);
