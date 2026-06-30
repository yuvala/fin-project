import "dotenv/config";

import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import OpenAI from "openai";

import { cosineSimilarity } from "./similarity.js";

const EMBEDDING_MODEL = "text-embedding-3-small";
const DEFAULT_TOP_K = 5;
const DEFAULT_SNIPPET_CHARS = 420;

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

interface SearchOptions {
  minScore?: number;
  snippetChars: number;
  topK: number;
}

interface CliArgs extends SearchOptions {
  question: string;
}

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const projectRoot = path.resolve(__dirname, "..");
const storePath = path.join(projectRoot, "store.json");
const answersDir = path.join(projectRoot, "answers");
const searchReportPath = path.join(answersDir, "search.html");

/**
 * בודקת שיש API key, כי גם חיפוש בלבד צריך embedding לשאלה.
 */
function requireApiKey(): string {
  const apiKey = process.env.OPENAI_API_KEY;

  if (!apiKey) {
    throw new Error("Missing OPENAI_API_KEY. Copy .env.example to .env and set your API key.");
  }

  return apiKey;
}

/**
 * טוענת את מאגר ה-vectors המקומי שנבנה ב-ingest.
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
 * מנתחת דגלים פשוטים מה-CLI ומשאירה את שאר המילים כשאלה.
 */
function parseCliArgs(args: string[]): CliArgs {
  const questionParts: string[] = [];
  let minScore: number | undefined;
  let snippetChars = DEFAULT_SNIPPET_CHARS;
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
      continue;
    }

    if (arg.startsWith("--snippet-chars=")) {
      snippetChars = Number(arg.slice("--snippet-chars=".length));
      continue;
    }

    if (arg === "--snippet-chars") {
      const value = args[i + 1];

      if (!value) {
        throw new Error("Missing value after --snippet-chars");
      }

      snippetChars = Number(value);
      i += 1;
      continue;
    }

    questionParts.push(arg);
  }

  if (!Number.isInteger(topK) || topK < 1) {
    throw new Error("--top-k must be a positive integer");
  }

  if (!Number.isInteger(snippetChars) || snippetChars < 80) {
    throw new Error("--snippet-chars must be an integer of at least 80");
  }

  if (minScore !== undefined && (Number.isNaN(minScore) || minScore < -1 || minScore > 1)) {
    throw new Error("--min-score must be a number between -1 and 1");
  }

  return {
    minScore,
    question: questionParts.join(" ").trim(),
    snippetChars,
    topK,
  };
}

/**
 * מדרגת את כל ה-chunks לפי דמיון לשאלה, ואז מחילה min-score ו-top-k.
 */
function searchChunks(questionEmbedding: number[], store: StoreItem[], options: SearchOptions): RankedChunk[] {
  return store
    .map((item) => ({
      ...item,
      score: cosineSimilarity(questionEmbedding, item.embedding),
    }))
    .sort((a, b) => b.score - a.score)
    .filter((item) => options.minScore === undefined || item.score >= options.minScore)
    .slice(0, options.topK);
}

function createSnippet(text: string, maxChars: number): string {
  const compactText = text.replaceAll(/\s+/g, " ").trim();
  return compactText.length > maxChars ? `${compactText.slice(0, maxChars)}...` : compactText;
}

function escapeHtml(value: string): string {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

/**
 * מדפיסה את תוצאות החיפוש לטרמינל בצורה שמבליטה מקור, chunk ו-score.
 */
function printResults(chunks: RankedChunk[], options: SearchOptions): void {
  if (chunks.length === 0) {
    console.log("🔎 No chunks passed the retrieval filters.");
    return;
  }

  chunks.forEach((chunk, index) => {
    console.log(`\n${index + 1}. ${chunk.source}#${chunk.chunkIndex}`);
    console.log(`   score: ${chunk.score.toFixed(4)}`);
    console.log(`   ${createSnippet(chunk.text, options.snippetChars)}`);
  });
}

/**
 * שומרת דוח HTML שמאפשר לראות בנוחות את ה-retrieval בלי תשובת LLM.
 */
async function saveSearchReport(question: string, chunks: RankedChunk[], options: SearchOptions): Promise<string> {
  await fs.mkdir(answersDir, { recursive: true });

  const minScoreText = options.minScore === undefined ? "none" : options.minScore.toFixed(2);
  const rows =
    chunks.length > 0
      ? chunks
          .map(
            (chunk, index) => `<article class="result">
              <div class="result-top">
                <span class="rank">#${index + 1}</span>
                <strong>${escapeHtml(chunk.source)}#${chunk.chunkIndex}</strong>
                <span class="score">${chunk.score.toFixed(4)}</span>
              </div>
              <p>${escapeHtml(createSnippet(chunk.text, options.snippetChars))}</p>
            </article>`,
          )
          .join("\n")
      : `<article class="empty">No chunks passed the retrieval filters.</article>`;

  const html = `<!doctype html>
<html lang="en" dir="ltr">
<head>
  <meta charset="utf-8">
  <title>RAG Search Results</title>
  <style>
    :root {
      --ink: #111827;
      --muted: #64748b;
      --line: #d7e0ea;
      --panel: #ffffff;
      --accent: #0f766e;
      --accent-soft: #ccfbf1;
      --warn: #be123c;
    }

    * {
      box-sizing: border-box;
    }

    body {
      max-width: 980px;
      margin: 36px auto;
      padding: 0 24px 40px;
      color: var(--ink);
      background: linear-gradient(180deg, #f8fafc 0%, #edf3f8 100%);
      font-family: Arial, sans-serif;
      line-height: 1.6;
    }

    h1 {
      margin: 0 0 12px;
      font-size: 34px;
      letter-spacing: 0;
    }

    .question,
    .result,
    .empty {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: 0 12px 28px rgba(15, 23, 42, 0.07);
    }

    .question {
      padding: 16px 18px;
      margin-bottom: 16px;
    }

    .meta {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin: 12px 0 20px;
      color: var(--muted);
    }

    .meta span,
    .rank,
    .score {
      border-radius: 999px;
      padding: 5px 10px;
      background: #ffffff;
      border: 1px solid var(--line);
      font-size: 13px;
      font-weight: 700;
    }

    .result,
    .empty {
      padding: 16px 18px;
      margin: 14px 0;
    }

    .result-top {
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
      margin-bottom: 8px;
    }

    .rank {
      color: var(--accent);
      background: var(--accent-soft);
      border-color: #99f6e4;
    }

    .score {
      margin-left: auto;
      color: #334155;
      background: #f8fafc;
    }

    p {
      margin: 0;
      color: #334155;
      white-space: pre-wrap;
    }

    .empty {
      color: var(--warn);
      font-weight: 800;
      border-style: dashed;
    }
  </style>
</head>
<body>
  <h1>RAG Search Results</h1>
  <section class="question" dir="auto">${escapeHtml(question)}</section>
  <div class="meta">
    <span>top-k: ${options.topK}</span>
    <span>min-score: ${minScoreText}</span>
    <span>returned: ${chunks.length}</span>
  </div>
  ${rows}
</body>
</html>
`;

  await fs.writeFile(searchReportPath, html, "utf8");
  return searchReportPath;
}

async function main(): Promise<void> {
  const apiKey = requireApiKey();
  const openai = new OpenAI({ apiKey });
  const store = await loadStore();
  const cliArgs = parseCliArgs(process.argv.slice(2));

  if (!cliArgs.question) {
    throw new Error('Missing question. Example: npm run search -- --top-k=5 "What was Alpha Technologies revenue?"');
  }

  console.log(`📚 Loaded ${store.length} chunks from store.json`);
  console.log(`🧠 Creating embedding for the question ...`);

  const embeddingResponse = await openai.embeddings.create({
    model: EMBEDDING_MODEL,
    input: cliArgs.question,
  });

  const questionEmbedding = embeddingResponse.data[0]?.embedding;

  if (!questionEmbedding) {
    throw new Error("No embedding was returned for the question.");
  }

  const chunks = searchChunks(questionEmbedding, store, cliArgs);
  const reportPath = await saveSearchReport(cliArgs.question, chunks, cliArgs);

  console.log(`🔢 Retrieved ${chunks.length} chunks with top-k=${Math.min(cliArgs.topK, store.length)}`);
  if (cliArgs.minScore !== undefined) {
    console.log(`🎚️ Filtered chunks below min-score ${cliArgs.minScore}`);
  }
  printResults(chunks, cliArgs);
  console.log(`\n📝 Saved search report: ${reportPath}`);
}

main().catch((error: unknown) => {
  const message = error instanceof Error ? error.message : String(error);
  console.error(`❌ search failed: ${message}`);
  process.exitCode = 1;
});
