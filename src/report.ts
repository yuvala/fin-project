import "dotenv/config";

import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import OpenAI from "openai";

import { cosineSimilarity } from "./similarity.js";

const EMBEDDING_MODEL = "text-embedding-3-small";
const CHAT_MODEL = "gpt-4o-mini";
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

interface ReportQuestion {
  id: string;
  question: string;
}

interface ReportResult extends ReportQuestion {
  answer: string;
  chunks: RankedChunk[];
  skipped: boolean;
}

interface ReportOptions {
  minScore?: number;
  topK: number;
}

const reportQuestions: ReportQuestion[] = [
  {
    id: "alpha-q1-revenue",
    question: "What was Alpha Technologies Q1 revenue?",
  },
  {
    id: "alpha-guidance",
    question: "What revenue growth guidance did Alpha Technologies provide for 2026?",
  },
  {
    id: "example-bank-dividend",
    question: "Did Example Bank announce a dividend?",
  },
  {
    id: "bond-yields",
    question: "Why did government bond yields move higher?",
  },
  {
    id: "beta-energy-revenue",
    question: "Why did Beta Energy revenue decline?",
  },
  {
    id: "unknown-ceo",
    question: "Who is the CEO of Alpha Technologies?",
  },
];

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const projectRoot = path.resolve(__dirname, "..");
const storePath = path.join(projectRoot, "store.json");
const answersDir = path.join(projectRoot, "answers");
const reportPath = path.join(answersDir, "report.html");

/**
 * מוודאת שיש מפתח API לפני יצירת דוח.
 */
function requireApiKey(): string {
  const apiKey = process.env.OPENAI_API_KEY;

  if (!apiKey) {
    throw new Error("Missing OPENAI_API_KEY. Copy .env.example to .env and set your API key.");
  }

  return apiKey;
}

/**
 * קוראת את store.json שנוצר על ידי npm run ingest.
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
 * מנתחת --top-k ו---min-score מהפקודה בלי להוסיף ספריית CLI.
 */
function parseOptions(args: string[]): ReportOptions {
  let minScore: number | undefined;
  let topK = DEFAULT_TOP_K;

  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i];

    if (arg.startsWith("--top-k=")) {
      topK = Number(arg.slice("--top-k=".length));
      continue;
    }

    if (arg.startsWith("--min-score=")) {
      minScore = Number(arg.slice("--min-score=".length));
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

  return {
    minScore,
    topK,
  };
}

/**
 * מוצאת את ה-chunks הקרובים ביותר לשאלה לפי cosine similarity.
 */
function findMostSimilarChunks(
  questionEmbedding: number[],
  store: StoreItem[],
  topK: number,
  minScore?: number,
): RankedChunk[] {
  return store
    .map((item) => ({
      ...item,
      score: cosineSimilarity(questionEmbedding, item.embedding),
    }))
    .sort((a, b) => b.score - a.score)
    .filter((item) => minScore === undefined || item.score >= minScore)
    .slice(0, topK);
}

/**
 * בונה את ההקשר שנשלח למודל, כולל מקור וציון similarity.
 */
function buildContext(chunks: RankedChunk[]): string {
  return chunks
    .map(
      (chunk, index) =>
        `[Source ${index + 1}: ${chunk.source}, chunk ${chunk.chunkIndex}, similarity ${chunk.score.toFixed(3)}]\n${chunk.text}`,
    )
    .join("\n\n---\n\n");
}

function escapeHtml(value: string): string {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

async function answerQuestion(
  openai: OpenAI,
  question: string,
  store: StoreItem[],
  options: ReportOptions,
): Promise<{ answer: string; chunks: RankedChunk[]; skipped: boolean }> {
  const embeddingResponse = await openai.embeddings.create({
    model: EMBEDDING_MODEL,
    input: question,
  });

  const questionEmbedding = embeddingResponse.data[0]?.embedding;

  if (!questionEmbedding) {
    throw new Error(`No embedding was returned for question: ${question}`);
  }

  const chunks = findMostSimilarChunks(questionEmbedding, store, options.topK, options.minScore);

  if (chunks.length === 0) {
    const threshold = options.minScore?.toFixed(2) ?? "none";

    return {
      answer: `No relevant source found in the documents above min-score ${threshold}.`,
      chunks,
      skipped: true,
    };
  }

  const context = buildContext(chunks);

  const chatResponse = await openai.chat.completions.create({
    model: CHAT_MODEL,
    temperature: 0.2,
    messages: [
      {
        role: "system",
        content:
          "You are a RAG assistant for capital-market documents. Answer only from the provided context. If the answer is not in the context, say that the documents do not contain enough information. Always cite the source file name and chunk number.",
      },
      {
        role: "user",
        content: `Context:\n${context}\n\nQuestion:\n${question}`,
      },
    ],
  });

  return {
    answer: chatResponse.choices[0]?.message.content?.trim() ?? "No answer was returned by the model.",
    chunks,
    skipped: false,
  };
}

function renderReport(results: ReportResult[], options: ReportOptions): string {
  const rows = results
    .map((result, resultIndex) => {
      const chunks = result.chunks
        .map((chunk, chunkIndex) => {
          const snippet = chunk.text.replaceAll(/\s+/g, " ").slice(0, 260);
          const scoreClass = chunk.score >= 0.7 ? "high" : chunk.score >= 0.55 ? "medium" : "low";

          return `<li class="chunk">
            <div class="chunk-head">
              <span class="rank">#${chunkIndex + 1}</span>
              <span class="source">${escapeHtml(chunk.source)}#${chunk.chunkIndex}</span>
              <span class="score ${scoreClass}">${chunk.score.toFixed(4)}</span>
            </div>
            <p>${escapeHtml(snippet)}${chunk.text.length > 260 ? "..." : ""}</p>
          </li>`;
        })
        .join("\n");
      const statusClass = result.skipped ? "miss" : "hit";
      const statusText = result.skipped ? "No source above threshold" : "Answered";
      const renderedChunks = chunks || `<li class="empty">No retrieved chunks passed the min-score filter.</li>`;

      return `<section class="card accent-${(resultIndex % 4) + 1}">
        <div class="card-top">
          <div class="qid">${escapeHtml(result.id)}</div>
          <div class="badges">
            <div class="status ${statusClass}">${statusText}</div>
            <div class="count">${result.chunks.length} chunks</div>
          </div>
        </div>
        <h2>${escapeHtml(result.question)}</h2>
        <h3>Answer</h3>
        <p class="answer">${escapeHtml(result.answer)}</p>
        <h3>Retrieved Chunks</h3>
        <ol class="chunks">${renderedChunks}</ol>
      </section>`;
    })
    .join("\n");
  const minScoreText = options.minScore === undefined ? "none" : options.minScore.toFixed(2);

  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>RAG Answers Report</title>
  <style>
    :root {
      --ink: #17202a;
      --muted: #667085;
      --border: #d6deea;
      --panel: #ffffff;
      --blue: #2563eb;
      --teal: #0f766e;
      --amber: #b45309;
      --rose: #be123c;
      --green: #15803d;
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
      background:
        radial-gradient(circle at top left, rgba(37, 99, 235, 0.12), transparent 34%),
        linear-gradient(180deg, #f4f7fb 0%, #eef2f7 100%);
    }

    h1 {
      margin-bottom: 4px;
      font-size: 34px;
      letter-spacing: 0;
    }

    .meta {
      color: var(--muted);
      margin-top: 0;
      margin-bottom: 28px;
    }

    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 20px 22px;
      margin: 18px 0;
      box-shadow: 0 12px 30px rgba(15, 23, 42, 0.08);
      position: relative;
      overflow: hidden;
    }

    .card::before {
      content: "";
      position: absolute;
      inset: 0 auto 0 0;
      width: 6px;
      background: var(--blue);
    }

    .accent-2::before {
      background: var(--teal);
    }

    .accent-3::before {
      background: var(--amber);
    }

    .accent-4::before {
      background: var(--rose);
    }

    .card-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }

    .qid {
      color: var(--muted);
      font-size: 13px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }

    .count {
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 3px 10px;
      color: var(--muted);
      background: #f8fafc;
      font-size: 13px;
      white-space: nowrap;
    }

    .badges {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      justify-content: flex-end;
    }

    .status {
      border-radius: 999px;
      padding: 3px 10px;
      font-size: 13px;
      font-weight: 700;
      white-space: nowrap;
    }

    .status.hit {
      color: var(--green);
      background: #dcfce7;
    }

    .status.miss {
      color: var(--rose);
      background: #ffe4e6;
    }

    h2 {
      margin-top: 6px;
      margin-bottom: 16px;
      font-size: 22px;
    }

    h3 {
      margin-bottom: 6px;
      color: #334155;
      font-size: 15px;
    }

    .answer {
      background: #eef6ff;
      border: 1px solid #c7ddff;
      border-radius: 6px;
      padding: 13px 14px;
      white-space: pre-wrap;
      margin-top: 0;
    }

    .chunks {
      display: grid;
      gap: 10px;
      margin: 0;
      padding-left: 0;
      list-style: none;
    }

    .chunk {
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
      background: #fbfdff;
    }

    .empty {
      border: 1px dashed var(--border);
      border-radius: 8px;
      padding: 12px;
      background: #fff7ed;
      color: var(--amber);
      font-weight: 700;
    }

    .chunk-head {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      margin-bottom: 6px;
    }

    .rank {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 30px;
      height: 24px;
      border-radius: 999px;
      background: #e2e8f0;
      color: #334155;
      font-weight: 700;
      font-size: 12px;
    }

    .source {
      font-weight: 700;
      color: #0f172a;
    }

    .score {
      margin-left: auto;
      border-radius: 999px;
      padding: 3px 9px;
      font-weight: 700;
      font-size: 12px;
      background: #e2e8f0;
      color: #334155;
    }

    .score.high {
      background: #dcfce7;
      color: var(--green);
    }

    .score.medium {
      background: #fef3c7;
      color: var(--amber);
    }

    .score.low {
      background: #ffe4e6;
      color: var(--rose);
    }

    li p {
      margin-top: 4px;
      margin-bottom: 0;
      color: #334155;
    }
  </style>
</head>
<body>
  <h1>RAG Answers Report</h1>
  <p class="meta">Questions: ${results.length} | top-k: ${options.topK} | min-score: ${minScoreText}</p>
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
  const results: ReportResult[] = [];

  console.log(`📚 Loaded ${store.length} chunks from store.json`);
  console.log(`🧪 Running ${reportQuestions.length} report questions with top-k=${Math.min(options.topK, store.length)}`);
  if (options.minScore !== undefined) {
    console.log(`🎚️ Filtering chunks below min-score ${options.minScore}`);
  }

  for (const reportQuestion of reportQuestions) {
    console.log(`🔎 ${reportQuestion.question}`);
    const result = await answerQuestion(openai, reportQuestion.question, store, options);
    results.push({
      ...reportQuestion,
      ...result,
    });
  }

  await fs.mkdir(answersDir, { recursive: true });
  await fs.writeFile(reportPath, renderReport(results, options), "utf8");
  console.log(`📝 Saved report: ${reportPath}`);
}

main().catch((error: unknown) => {
  const message = error instanceof Error ? error.message : String(error);
  console.error(`❌ report failed: ${message}`);
  process.exitCode = 1;
});
