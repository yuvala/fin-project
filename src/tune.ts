import "dotenv/config";

import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import OpenAI from "openai";

import { cosineSimilarity } from "./similarity.js";

const EMBEDDING_MODEL = "text-embedding-3-small";
const DEFAULT_TOP_K = 3;
const DEFAULT_THRESHOLDS = [undefined, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7];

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

interface TuneCase {
  id: string;
  question: string;
  expectedSource?: string;
  expectedNoSource?: boolean;
}

interface TuneOptions {
  topK: number;
  thresholds: Array<number | undefined>;
}

interface CaseResult extends TuneCase {
  chunks: RankedChunk[];
  passed: boolean;
  reason: string;
}

interface ThresholdResult {
  minScore?: number;
  passedCount: number;
  failedCount: number;
  results: CaseResult[];
}

const tuneCases: TuneCase[] = [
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
const tuneReportPath = path.join(answersDir, "tune.html");

/**
 * בודקת שיש מפתח API, כי כדי לבדוק retrieval צריך ליצור embedding לשאלות הבדיקה.
 */
function requireApiKey(): string {
  const apiKey = process.env.OPENAI_API_KEY;

  if (!apiKey) {
    throw new Error("Missing OPENAI_API_KEY. Copy .env.example to .env and set your API key.");
  }

  return apiKey;
}

/**
 * טוענת את ה-vector store המקומי שנוצר ב-npm run ingest.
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
 * מפרקת דגלים מה-CLI. אפשר לתת top-k ואפשר להחליף את רשימת הספים.
 */
function parseOptions(args: string[]): TuneOptions {
  let topK = DEFAULT_TOP_K;
  let thresholds = DEFAULT_THRESHOLDS;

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

    if (arg.startsWith("--thresholds=")) {
      thresholds = parseThresholdList(arg.slice("--thresholds=".length));
      continue;
    }

    if (arg === "--thresholds") {
      const value = args[i + 1];

      if (!value) {
        throw new Error("Missing value after --thresholds");
      }

      thresholds = parseThresholdList(value);
      i += 1;
    }
  }

  if (!Number.isInteger(topK) || topK < 1) {
    throw new Error("--top-k must be a positive integer");
  }

  return { topK, thresholds };
}

/**
 * הופכת מחרוזת כמו none,0.5,0.6 לרשימת ספים לבדיקה.
 */
function parseThresholdList(value: string): Array<number | undefined> {
  const thresholds = value.split(",").map((part) => {
    const trimmed = part.trim().toLowerCase();

    if (trimmed === "none") {
      return undefined;
    }

    const threshold = Number(trimmed);

    if (Number.isNaN(threshold) || threshold < -1 || threshold > 1) {
      throw new Error("--thresholds values must be numbers between -1 and 1, or none");
    }

    return threshold;
  });

  if (thresholds.length === 0) {
    throw new Error("--thresholds must include at least one value");
  }

  return thresholds;
}

/**
 * מחשבת את הדמיון בין embedding של שאלה לבין כל chunk ושומרת את הדירוג המלא.
 */
function rankAll(questionEmbedding: number[], store: StoreItem[]): RankedChunk[] {
  return store
    .map((item) => ({
      ...item,
      score: cosineSimilarity(questionEmbedding, item.embedding),
    }))
    .sort((a, b) => b.score - a.score);
}

/**
 * מחילה top-k ו-min-score על דירוג שכבר חושב, כדי להשוות ספים בלי לחשב embeddings מחדש.
 */
function applyRetrievalFilters(rankedChunks: RankedChunk[], topK: number, minScore?: number): RankedChunk[] {
  return rankedChunks.filter((chunk) => minScore === undefined || chunk.score >= minScore).slice(0, topK);
}

/**
 * בודקת אם תוצאת retrieval אחת עומדת בציפייה שהגדרנו מראש.
 */
function evaluateCase(tuneCase: TuneCase, chunks: RankedChunk[]): CaseResult {
  if (tuneCase.expectedNoSource) {
    const passed = chunks.length === 0;

    return {
      ...tuneCase,
      chunks,
      passed,
      reason: passed ? "No source retrieved, as expected." : "Expected no source, but retrieval returned chunks.",
    };
  }

  const expectedSource = tuneCase.expectedSource;
  const inTopK = expectedSource ? chunks.some((chunk) => chunk.source === expectedSource) : false;

  return {
    ...tuneCase,
    chunks,
    passed: inTopK,
    reason: inTopK
      ? `Expected source ${expectedSource} was found.`
      : `Expected source ${expectedSource} was not found.`,
  };
}

/**
 * מריצה את כל שאלות הבדיקה על סף אחד.
 */
function evaluateThreshold(
  minScore: number | undefined,
  topK: number,
  rankedByCase: Map<string, RankedChunk[]>,
): ThresholdResult {
  const results = tuneCases.map((tuneCase) => {
    const rankedChunks = rankedByCase.get(tuneCase.id);

    if (!rankedChunks) {
      throw new Error(`Missing ranked chunks for tune case: ${tuneCase.id}`);
    }

    return evaluateCase(tuneCase, applyRetrievalFilters(rankedChunks, topK, minScore));
  });

  const passedCount = results.filter((result) => result.passed).length;

  return {
    minScore,
    passedCount,
    failedCount: results.length - passedCount,
    results,
  };
}

/**
 * בוחרת את הסף המומלץ.
 * קודם מצמצמים טעויות no-source, כי אלה המקרים שבהם RAG עלול לענות בלי בסיס במסמכים.
 * אחר כך בוחרים את הסף עם הכי הרבה הצלחות רגילות.
 */
function chooseBestThreshold(results: ThresholdResult[]): ThresholdResult {
  return [...results].sort((a, b) => {
    const noSourceGap = countNoSourceFailures(a) - countNoSourceFailures(b);

    if (noSourceGap !== 0) {
      return noSourceGap;
    }

    if (b.passedCount !== a.passedCount) {
      return b.passedCount - a.passedCount;
    }

    return thresholdSortValue(a.minScore) - thresholdSortValue(b.minScore);
  })[0]!;
}

function countNoSourceFailures(result: ThresholdResult): number {
  return result.results.filter((caseResult) => caseResult.expectedNoSource && !caseResult.passed).length;
}

function thresholdSortValue(minScore?: number): number {
  return minScore === undefined ? Number.NEGATIVE_INFINITY : minScore;
}

function formatThreshold(minScore?: number): string {
  return minScore === undefined ? "none" : minScore.toFixed(2);
}

function escapeHtml(value: string): string {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function renderTuneReport(thresholdResults: ThresholdResult[], best: ThresholdResult, topK: number): string {
  const summaryRows = thresholdResults
    .map((result) => {
      const failures = result.results
        .filter((caseResult) => !caseResult.passed)
        .map((caseResult) => caseResult.id)
        .join(", ");

      const isBest = result.minScore === best.minScore;

      return `<tr class="${isBest ? "best" : ""}">
        <td>${formatThreshold(result.minScore)}</td>
        <td><strong>${result.passedCount}/${result.results.length}</strong></td>
        <td>${result.failedCount}</td>
        <td>${countNoSourceFailures(result)}</td>
        <td>${failures ? escapeHtml(failures) : "none"}</td>
      </tr>`;
    })
    .join("\n");

  const detailSections = thresholdResults
    .map((thresholdResult) => {
      const caseRows = thresholdResult.results
        .map((caseResult) => {
          const topChunk = caseResult.chunks[0];
          const topSource = topChunk ? `${topChunk.source}#${topChunk.chunkIndex}` : "none";
          const topScore = topChunk ? topChunk.score.toFixed(4) : "-";
          const expected = caseResult.expectedNoSource ? "No source" : caseResult.expectedSource ?? "Not configured";

          return `<tr class="${caseResult.passed ? "pass" : "fail"}">
            <td><span>${caseResult.passed ? "PASS" : "FAIL"}</span></td>
            <td>${escapeHtml(caseResult.id)}</td>
            <td>${escapeHtml(caseResult.question)}</td>
            <td>${escapeHtml(expected)}</td>
            <td>${escapeHtml(topSource)}</td>
            <td>${topScore}</td>
          </tr>`;
        })
        .join("\n");

      return `<section class="panel">
        <h2>min-score: ${formatThreshold(thresholdResult.minScore)}</h2>
        <table>
          <thead>
            <tr>
              <th>Status</th>
              <th>Case</th>
              <th>Question</th>
              <th>Expected</th>
              <th>Top source</th>
              <th>Top score</th>
            </tr>
          </thead>
          <tbody>${caseRows}</tbody>
        </table>
      </section>`;
    })
    .join("\n");

  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>RAG Min-Score Tune</title>
  <style>
    :root {
      --ink: #111827;
      --muted: #64748b;
      --line: #d7e0ea;
      --panel: #ffffff;
      --brand: #155e75;
      --brand-soft: #cffafe;
      --pass: #166534;
      --pass-soft: #dcfce7;
      --fail: #b91c1c;
      --fail-soft: #fee2e2;
      --warn-soft: #fef3c7;
    }

    * {
      box-sizing: border-box;
    }

    body {
      max-width: 1180px;
      margin: 36px auto;
      padding: 0 24px 40px;
      color: var(--ink);
      background:
        linear-gradient(180deg, #f8fafc 0%, #e8eef6 100%);
      font-family: Arial, sans-serif;
      line-height: 1.5;
    }

    header {
      margin-bottom: 22px;
    }

    h1 {
      margin: 0 0 8px;
      font-size: 34px;
      letter-spacing: 0;
    }

    .intro {
      max-width: 760px;
      color: var(--muted);
      margin: 0;
    }

    .chips {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-top: 16px;
    }

    .chip {
      border: 1px solid var(--line);
      border-radius: 999px;
      background: #ffffff;
      padding: 6px 12px;
      color: #334155;
      font-weight: 700;
      font-size: 14px;
    }

    .chip.best {
      border-color: #0891b2;
      background: var(--brand-soft);
      color: var(--brand);
    }

    .panel {
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--panel);
      box-shadow: 0 16px 34px rgba(15, 23, 42, 0.08);
      margin: 18px 0;
      overflow: hidden;
    }

    h2 {
      margin: 0;
      padding: 16px 18px;
      background: #f8fafc;
      border-bottom: 1px solid var(--line);
      font-size: 21px;
    }

    table {
      width: 100%;
      border-collapse: collapse;
      table-layout: fixed;
    }

    th,
    td {
      padding: 12px 14px;
      border-bottom: 1px solid #e7edf5;
      text-align: left;
      vertical-align: top;
      word-break: break-word;
    }

    th {
      color: #475569;
      background: #fbfdff;
      font-size: 13px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }

    tbody tr:last-child td {
      border-bottom: 0;
    }

    .best td {
      background: var(--warn-soft);
    }

    .pass span,
    .fail span {
      display: inline-block;
      border-radius: 999px;
      padding: 3px 9px;
      font-size: 12px;
      font-weight: 800;
    }

    .pass span {
      color: var(--pass);
      background: var(--pass-soft);
    }

    .fail span {
      color: var(--fail);
      background: var(--fail-soft);
    }

    @media (max-width: 760px) {
      body {
        margin-top: 24px;
        padding: 0 14px 28px;
      }

      h1 {
        font-size: 28px;
      }

      table,
      thead,
      tbody,
      tr,
      th,
      td {
        display: block;
      }

      thead {
        display: none;
      }

      tr {
        border-bottom: 1px solid var(--line);
        padding: 10px 0;
      }

      td {
        border: 0;
        padding: 6px 14px;
      }
    }
  </style>
</head>
<body>
  <header>
    <h1>RAG Min-Score Tune</h1>
    <p class="intro">This report compares several retrieval thresholds against known test questions. The recommendation prioritizes no-source cases first, then overall retrieval accuracy.</p>
    <div class="chips">
      <span class="chip best">Recommended min-score: ${formatThreshold(best.minScore)}</span>
      <span class="chip">Best score: ${best.passedCount}/${best.results.length}</span>
      <span class="chip">No-source failures: ${countNoSourceFailures(best)}</span>
      <span class="chip">top-k: ${topK}</span>
    </div>
  </header>

  <section class="panel">
    <h2>Threshold Summary</h2>
    <table>
      <thead>
        <tr>
          <th>min-score</th>
          <th>Passed</th>
          <th>Failed</th>
          <th>No-source failures</th>
          <th>Failures</th>
        </tr>
      </thead>
      <tbody>${summaryRows}</tbody>
    </table>
  </section>

  ${detailSections}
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
  console.log(`🧪 Tuning ${options.thresholds.length} min-score values with top-k=${Math.min(options.topK, store.length)}`);
  console.log(`🧠 Creating embeddings for ${tuneCases.length} test questions ...`);

  const embeddingResponse = await openai.embeddings.create({
    model: EMBEDDING_MODEL,
    input: tuneCases.map((tuneCase) => tuneCase.question),
  });

  const rankedByCase = new Map<string, RankedChunk[]>();

  for (const [index, tuneCase] of tuneCases.entries()) {
    const embedding = embeddingResponse.data[index]?.embedding;

    if (!embedding) {
      throw new Error(`No embedding was returned for tune case: ${tuneCase.id}`);
    }

    rankedByCase.set(tuneCase.id, rankAll(embedding, store));
  }

  const thresholdResults = options.thresholds.map((minScore) =>
    evaluateThreshold(minScore, options.topK, rankedByCase),
  );
  const best = chooseBestThreshold(thresholdResults);

  await fs.mkdir(answersDir, { recursive: true });
  await fs.writeFile(tuneReportPath, renderTuneReport(thresholdResults, best, options.topK), "utf8");

  console.log("📊 Threshold results:");
  for (const result of thresholdResults) {
    console.log(`   min-score=${formatThreshold(result.minScore)} -> ${result.passedCount}/${result.results.length} passed`);
  }
  console.log(`✅ Recommended min-score: ${formatThreshold(best.minScore)} (${best.passedCount}/${best.results.length} passed)`);
  console.log(`📝 Saved tune report: ${tuneReportPath}`);
}

main().catch((error: unknown) => {
  const message = error instanceof Error ? error.message : String(error);
  console.error(`❌ tune failed: ${message}`);
  process.exitCode = 1;
});
