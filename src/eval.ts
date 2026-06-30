import "dotenv/config";

import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import OpenAI from "openai";

import { cosineSimilarity } from "./similarity.js";

const EMBEDDING_MODEL = "text-embedding-3-small";
const DEFAULT_TOP_K = 3;

interface StoreItem {
  id: string;
  source: string;
  chunkIndex: number;
  text: string;
  embedding: number[];
}

interface RankedChunk extends StoreItem {
  score: number;
}

interface EvalCase {
  id: string;
  question: string;
  expectedSource?: string;
  expectedNoSource?: boolean;
}

interface EvalOptions {
  minScore?: number;
  topK: number;
}

interface EvalResult extends EvalCase {
  chunks: RankedChunk[];
  passed: boolean;
  reason: string;
}

const evalCases: EvalCase[] = [
  {
    id: "alpha-q1-revenue",
    question: "What was Alpha Technologies Q1 revenue?",
    expectedSource: "alpha-tech-q1.txt",
  },
  {
    id: "alpha-q2-revenue",
    question: "What was Alpha Technologies Q2 revenue?",
    expectedSource: "alpha-tech-q2.txt",
  },
  {
    id: "alpha-guidance",
    question: "What revenue growth guidance did Alpha Technologies provide for 2026?",
    expectedSource: "alpha-tech-guidance.txt",
  },
  {
    id: "example-bank-share-price",
    question: "What happened to Example Bank share price?",
    expectedSource: "market-news-bank.txt",
  },
  {
    id: "example-bank-dividend",
    question: "What did Example Bank say about its dividend policy?",
    expectedSource: "example-bank-dividend.txt",
  },
  {
    id: "bond-yields",
    question: "Why did government bond yields move higher?",
    expectedSource: "market-rates-update.txt",
  },
  {
    id: "beta-energy-revenue",
    question: "Why did Beta Energy revenue decline?",
    expectedSource: "beta-energy-report.txt",
  },
  {
    id: "unknown-ceo",
    question: "Who is the CEO of Alpha Technologies?",
    expectedNoSource: true,
  },
];

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const projectRoot = path.resolve(__dirname, "..");
const storePath = path.join(projectRoot, "store.json");
const answersDir = path.join(projectRoot, "answers");
const evalReportPath = path.join(answersDir, "eval.html");

/**
 * מוודאת שיש מפתח API לפני יצירת embeddings לשאלות הבדיקה.
 */
function requireApiKey(): string {
  const apiKey = process.env.OPENAI_API_KEY;

  if (!apiKey) {
    throw new Error("Missing OPENAI_API_KEY. Copy .env.example to .env and set your API key.");
  }

  return apiKey;
}

/**
 * טוענת את המאגר המקומי שנוצר ב-ingest.
 */
async function loadStore(): Promise<StoreItem[]> {
  let rawStore: string;

  try {
    rawStore = await fs.readFile(storePath, "utf8");
  } catch {
    throw new Error("store.json was not found. Run npm run ingest first.");
  }

  const parsed = JSON.parse(rawStore) as StoreItem[];

  if (!Array.isArray(parsed) || parsed.length === 0) {
    throw new Error("store.json is empty or invalid. Run npm run ingest again.");
  }

  return parsed;
}

/**
 * מנתחת דגלים פשוטים מה-CLI: --top-k ו---min-score.
 */
function parseOptions(args: string[]): EvalOptions {
  let minScore: number | undefined;
  let topK = DEFAULT_TOP_K;

  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i];

    if (arg.startsWith("--top-k=")) {
      topK = Number(arg.slice("--top-k=".length));
      continue;
    }

    if (arg === "--top-k") {
      const value = args[i + 1];

      if (!value) {
        throw new Error("Missing value after --top-k");
      }

      topK = Number(value);
      i += 1;
      continue;
    }

    if (arg.startsWith("--min-score=")) {
      minScore = Number(arg.slice("--min-score=".length));
      continue;
    }

    if (arg === "--min-score") {
      const value = args[i + 1];

      if (!value) {
        throw new Error("Missing value after --min-score");
      }

      minScore = Number(value);
      i += 1;
    }
  }

  if (!Number.isInteger(topK) || topK < 1) {
    throw new Error("--top-k must be a positive integer");
  }

  if (minScore !== undefined && (Number.isNaN(minScore) || minScore < -1 || minScore > 1)) {
    throw new Error("--min-score must be a number between -1 and 1");
  }

  return { minScore, topK };
}

/**
 * מחשבת retrieval לשאלה אחת ומחזירה את ה-top chunks אחרי סינון אופציונלי.
 */
function retrieve(questionEmbedding: number[], store: StoreItem[], options: EvalOptions): RankedChunk[] {
  return store
    .map((item) => ({
      ...item,
      score: cosineSimilarity(questionEmbedding, item.embedding),
    }))
    .sort((a, b) => b.score - a.score)
    .filter((item) => options.minScore === undefined || item.score >= options.minScore)
    .slice(0, options.topK);
}

function evaluateCase(evalCase: EvalCase, chunks: RankedChunk[]): EvalResult {
  if (evalCase.expectedNoSource) {
    const passed = chunks.length === 0;

    return {
      ...evalCase,
      chunks,
      passed,
      reason: passed ? "No source retrieved, as expected." : "Expected no source, but retrieval returned chunks.",
    };
  }

  const expectedSource = evalCase.expectedSource;
  const topSource = chunks[0]?.source;
  const inTopK = expectedSource ? chunks.some((chunk) => chunk.source === expectedSource) : false;

  return {
    ...evalCase,
    chunks,
    passed: inTopK,
    reason: inTopK
      ? `Expected source found in top-${chunks.length}. Top source: ${topSource}.`
      : `Expected source ${expectedSource} was not found in retrieved chunks.`,
  };
}

function escapeHtml(value: string): string {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function renderEvalReport(results: EvalResult[], options: EvalOptions): string {
  const passedCount = results.filter((result) => result.passed).length;
  const minScoreText = options.minScore === undefined ? "none" : options.minScore.toFixed(2);

  const rows = results
    .map((result) => {
      const expected = result.expectedNoSource ? "No source" : result.expectedSource ?? "Not configured";
      const chunks =
        result.chunks.length > 0
          ? result.chunks
              .map((chunk, index) => {
                const snippet = chunk.text.replaceAll(/\s+/g, " ").slice(0, 220);
                return `<li>
                  <div class="chunk-head">
                    <span class="rank">#${index + 1}</span>
                    <strong>${escapeHtml(chunk.source)}#${chunk.chunkIndex}</strong>
                    <span class="score">${chunk.score.toFixed(4)}</span>
                  </div>
                  <p>${escapeHtml(snippet)}${chunk.text.length > 220 ? "..." : ""}</p>
                </li>`;
              })
              .join("\n")
          : `<li class="empty">No chunks returned.</li>`;

      return `<section class="case ${result.passed ? "pass" : "fail"}">
        <div class="case-top">
          <span class="status">${result.passed ? "PASS" : "FAIL"}</span>
          <span class="id">${escapeHtml(result.id)}</span>
        </div>
        <h2>${escapeHtml(result.question)}</h2>
        <dl>
          <dt>Expected</dt>
          <dd>${escapeHtml(expected)}</dd>
          <dt>Result</dt>
          <dd>${escapeHtml(result.reason)}</dd>
        </dl>
        <ol>${chunks}</ol>
      </section>`;
    })
    .join("\n");

  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>RAG Retrieval Eval</title>
  <style>
    :root {
      --ink: #17202a;
      --muted: #667085;
      --border: #d6deea;
      --pass: #15803d;
      --pass-bg: #dcfce7;
      --fail: #be123c;
      --fail-bg: #ffe4e6;
      --panel: #ffffff;
    }

    * {
      box-sizing: border-box;
    }

    body {
      max-width: 1040px;
      margin: 40px auto;
      padding: 0 24px;
      font-family: Arial, sans-serif;
      line-height: 1.55;
      color: var(--ink);
      background: linear-gradient(180deg, #f8fafc 0%, #eef2f7 100%);
    }

    header {
      margin-bottom: 24px;
    }

    h1 {
      margin-bottom: 6px;
    }

    .summary {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      color: var(--muted);
    }

    .summary span {
      background: #ffffff;
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 5px 11px;
    }

    .case {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 18px 20px;
      margin: 16px 0;
      box-shadow: 0 10px 24px rgba(15, 23, 42, 0.07);
    }

    .case.pass {
      border-left: 6px solid var(--pass);
    }

    .case.fail {
      border-left: 6px solid var(--fail);
    }

    .case-top {
      display: flex;
      gap: 10px;
      align-items: center;
    }

    .status {
      border-radius: 999px;
      padding: 3px 9px;
      font-size: 12px;
      font-weight: 700;
    }

    .pass .status {
      background: var(--pass-bg);
      color: var(--pass);
    }

    .fail .status {
      background: var(--fail-bg);
      color: var(--fail);
    }

    .id {
      color: var(--muted);
      font-size: 13px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }

    h2 {
      margin: 8px 0 14px;
      font-size: 21px;
    }

    dl {
      display: grid;
      grid-template-columns: 90px 1fr;
      gap: 6px 12px;
      margin: 0 0 14px;
    }

    dt {
      color: var(--muted);
      font-weight: 700;
    }

    dd {
      margin: 0;
    }

    ol {
      display: grid;
      gap: 10px;
      padding: 0;
      margin: 0;
      list-style: none;
    }

    li {
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
      background: #fbfdff;
    }

    .chunk-head {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      margin-bottom: 4px;
    }

    .rank,
    .score {
      border-radius: 999px;
      padding: 3px 9px;
      background: #e2e8f0;
      color: #334155;
      font-weight: 700;
      font-size: 12px;
    }

    .score {
      margin-left: auto;
    }

    .empty {
      color: var(--fail);
      background: #fff7ed;
      border-style: dashed;
      font-weight: 700;
    }

    p {
      margin: 0;
      color: #334155;
    }
  </style>
</head>
<body>
  <header>
    <h1>RAG Retrieval Eval</h1>
    <div class="summary">
      <span>${passedCount}/${results.length} passed</span>
      <span>top-k: ${options.topK}</span>
      <span>min-score: ${minScoreText}</span>
    </div>
  </header>
  ${rows}
</body>
</html>
`;
}

async function main(): Promise<void> {
  const apiKey = requireApiKey();
  const openai = new OpenAI({ apiKey });
  const store = await loadStore();
  const options = parseOptions(process.argv.slice(2));

  console.log(`📚 Loaded ${store.length} chunks from store.json`);
  console.log(`🧪 Evaluating ${evalCases.length} retrieval cases with top-k=${Math.min(options.topK, store.length)}`);
  if (options.minScore !== undefined) {
    console.log(`🎚️ Filtering chunks below min-score ${options.minScore}`);
  }

  const embeddingResponse = await openai.embeddings.create({
    model: EMBEDDING_MODEL,
    input: evalCases.map((evalCase) => evalCase.question),
  });

  const results = evalCases.map((evalCase, index) => {
    const embedding = embeddingResponse.data[index]?.embedding;

    if (!embedding) {
      throw new Error(`No embedding was returned for eval case: ${evalCase.id}`);
    }

    return evaluateCase(evalCase, retrieve(embedding, store, options));
  });

  const passedCount = results.filter((result) => result.passed).length;
  await fs.mkdir(answersDir, { recursive: true });
  await fs.writeFile(evalReportPath, renderEvalReport(results, options), "utf8");

  console.log(`✅ ${passedCount}/${results.length} retrieval cases passed`);
  console.log(`📝 Saved eval report: ${evalReportPath}`);

  if (passedCount < results.length) {
    process.exitCode = 1;
  }
}

main().catch((error: unknown) => {
  const message = error instanceof Error ? error.message : String(error);
  console.error(`❌ eval failed: ${message}`);
  process.exitCode = 1;
});
