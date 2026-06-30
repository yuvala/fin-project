import "dotenv/config";

import fs from "node:fs/promises";
import path from "node:path";
import readline from "node:readline/promises";
import { stdin as input, stdout as output } from "node:process";
import { fileURLToPath } from "node:url";
import OpenAI from "openai";

import { cosineSimilarity } from "./similarity.js";

const EMBEDDING_MODEL = "text-embedding-3-small";
const CHAT_MODEL = "gpt-4o-mini";
const DEFAULT_TOP_K = 4;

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

interface AnswerabilityResult {
  answerable: boolean;
  reason: string;
}

interface AnswerResult {
  answer: string;
  answerability?: AnswerabilityResult;
  chunks: RankedChunk[];
  skipped: boolean;
}

interface AskOptions {
  checkAnswerable: boolean;
  debug: boolean;
  minScore?: number;
  topK: number;
}

interface CliArgs extends AskOptions {
  question: string;
}

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const projectRoot = path.resolve(__dirname, "..");
const storePath = path.join(projectRoot, "store.json");
const answersDir = path.join(projectRoot, "answers");
const lastAnswerPath = path.join(answersDir, "last-answer.html");

/**
 * מוודאת שיש API key לפני שמתחילים לשאול שאלות.
 */
function requireApiKey(): string {
  const apiKey = process.env.OPENAI_API_KEY;

  if (!apiKey) {
    throw new Error("Missing OPENAI_API_KEY. Copy .env.example to .env and set your API key.");
  }

  return apiKey;
}

/**
 * טוענת את store.json שנוצר בסקריפט ingest.
 * אם הקובץ חסר, המשתמש צריך להריץ קודם npm run ingest.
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
 * מוצאת את ה-chunks הכי דומים לשאלה לפי cosine similarity.
 * זו ליבת ה-retrieval: קודם מחפשים הקשר רלוונטי, ורק אחר כך שולחים אותו למודל.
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
 * בונה טקסט הקשר עם סימון מקור לכל chunk.
 * אחר כך נבקש מהמודל לצטט את המקורות האלה בתשובה.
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

/**
 * שומרת את התשובה האחרונה לקובץ HTML עם כיוון RTL.
 * זה עוקף בעיות תצוגת עברית נפוצות ב-CLI של Windows.
 */
async function saveLastAnswerHtml(
  question: string,
  answer: string,
  chunks: RankedChunk[],
  answerability?: AnswerabilityResult,
): Promise<string> {
  await fs.mkdir(answersDir, { recursive: true });

  const sourcesHtml =
    chunks.length > 0
      ? chunks
          .map(
            (chunk) =>
              `<li><strong>${escapeHtml(chunk.source)}#${chunk.chunkIndex}</strong> - similarity ${chunk.score.toFixed(3)}</li>`,
          )
          .join("\n")
      : `<li class="empty-source">No source passed the configured retrieval filters.</li>`;
  const answerabilityHtml = answerability
    ? `<h2>Answerability</h2>
  <div class="box">
    <strong>${answerability.answerable ? "Answerable" : "Not answerable"}</strong>
    <br>
    ${escapeHtml(answerability.reason)}
  </div>`
    : "";

  const html = `<!doctype html>
<html lang="en" dir="ltr">
<head>
  <meta charset="utf-8">
  <title>RAG Answer</title>
  <style>
    body {
      max-width: 860px;
      margin: 40px auto;
      padding: 0 24px;
      font-family: Arial, "Noto Sans Hebrew", sans-serif;
      line-height: 1.7;
      color: #17202a;
      background: #fafafa;
    }

    h1, h2 {
      line-height: 1.25;
    }

    .box {
      background: #ffffff;
      border: 1px solid #d7dde5;
      border-radius: 8px;
      padding: 16px 18px;
      white-space: pre-wrap;
    }

    .meta {
      direction: ltr;
      text-align: left;
      color: #52616f;
      font-size: 14px;
    }

    .empty-source {
      color: #be123c;
      font-weight: 700;
    }
  </style>
</head>
<body>
  <h1>RAG Answer</h1>
  <p class="meta">Generated by npm run ask</p>

  <h2>Question</h2>
  <div class="box" dir="auto">${escapeHtml(question)}</div>

  <h2>Answer</h2>
  <div class="box" dir="auto">${escapeHtml(answer)}</div>

  ${answerabilityHtml}

  <h2>Sources</h2>
  <ul dir="ltr">
${sourcesHtml}
  </ul>
</body>
</html>
`;

  await fs.writeFile(lastAnswerPath, html, "utf8");
  return lastAnswerPath;
}

/**
 * מנתחת ארגומנטים מה-CLI בלי ספרייה חיצונית.
 * זה מספיק לפרויקט לימודי: --debug, --top-k=1, --min-score=0.6, ואז השאלה עצמה.
 */
function parseCliArgs(
  args: string[],
  defaults: AskOptions = { checkAnswerable: false, debug: false, topK: DEFAULT_TOP_K },
): CliArgs {
  const questionParts: string[] = [];
  let checkAnswerable = defaults.checkAnswerable;
  let debug = defaults.debug;
  let minScore = defaults.minScore;
  let topK = defaults.topK;

  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i];

    if (arg === "--debug") {
      debug = true;
      continue;
    }

    if (arg === "--check-answerable") {
      checkAnswerable = true;
      continue;
    }

    if (arg === "--no-check-answerable") {
      checkAnswerable = false;
      continue;
    }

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
      continue;
    }

    questionParts.push(arg);
  }

  if (!Number.isInteger(topK) || topK < 1) {
    throw new Error("--top-k must be a positive integer");
  }

  if (minScore !== undefined && (Number.isNaN(minScore) || minScore < -1 || minScore > 1)) {
    throw new Error("--min-score must be a number between -1 and 1");
  }

  return {
    checkAnswerable,
    debug,
    minScore,
    topK,
    question: questionParts.join(" ").trim(),
  };
}

function printDebugChunks(chunks: RankedChunk[]): void {
  console.log("\nDebug retrieval results:");

  if (chunks.length === 0) {
    console.log("No chunks passed the retrieval filters.");
    return;
  }

  chunks.forEach((chunk, index) => {
    const snippet = chunk.text.replaceAll(/\s+/g, " ").slice(0, 220);
    console.log(`${index + 1}. ${chunk.source}#${chunk.chunkIndex} score=${chunk.score.toFixed(4)}`);
    console.log(`   ${snippet}${chunk.text.length > 220 ? "..." : ""}`);
  });
}

/**
 * בודקת האם ה-context באמת מכיל תשובה לשאלה, ולא רק טקסט שנראה קשור סמנטית.
 * זה שלב guard לפני יצירת התשובה הסופית, ולכן הוא אופציונלי כדי לא להכפיל עלויות API תמיד.
 */
async function checkAnswerability(openai: OpenAI, question: string, context: string): Promise<AnswerabilityResult> {
  const response = await openai.chat.completions.create({
    model: CHAT_MODEL,
    temperature: 0,
    response_format: { type: "json_object" },
    messages: [
      {
        role: "system",
        content:
          'You are an answerability checker for a RAG system. Return JSON only with this shape: {"answerable": boolean, "reason": string}. Mark answerable true only when the provided context explicitly contains enough information to answer the question. Related context is not enough. If the question asks for a specific fact and the context does not state it, answerable must be false.',
      },
      {
        role: "user",
        content: `Context:\n${context}\n\nQuestion:\n${question}`,
      },
    ],
  });

  const rawContent = response.choices[0]?.message.content;

  if (!rawContent) {
    return {
      answerable: false,
      reason: "The answerability check did not return a response.",
    };
  }

  try {
    const parsed = JSON.parse(rawContent) as Partial<AnswerabilityResult>;

    return {
      answerable: parsed.answerable === true,
      reason:
        typeof parsed.reason === "string" && parsed.reason.trim()
          ? parsed.reason.trim()
          : "The checker did not provide a reason.",
    };
  } catch {
    return {
      answerable: false,
      reason: "The answerability check returned invalid JSON.",
    };
  }
}

async function answerQuestion(
  openai: OpenAI,
  question: string,
  store: StoreItem[],
  options: AskOptions,
): Promise<AnswerResult> {
  const embeddingResponse = await openai.embeddings.create({
    model: EMBEDDING_MODEL,
    input: question,
  });

  const questionEmbedding = embeddingResponse.data[0]?.embedding;

  if (!questionEmbedding) {
    throw new Error("No embedding was returned for the question.");
  }

  const relevantChunks = findMostSimilarChunks(questionEmbedding, store, options.topK, options.minScore);

  if (relevantChunks.length === 0) {
    const threshold = options.minScore?.toFixed(2) ?? "none";
    const answer = `No relevant source found in the documents above min-score ${threshold}.`;
    console.log("🔎 Found 0 relevant sources");

    return {
      answer,
      chunks: [],
      skipped: true,
    };
  }

  const context = buildContext(relevantChunks);

  console.log(
    `🔎 Found ${relevantChunks.length} relevant sources: ${relevantChunks
      .map((chunk) => `${chunk.source}#${chunk.chunkIndex}`)
      .join(", ")}`,
  );

  let answerability: AnswerabilityResult | undefined;

  if (options.checkAnswerable) {
    console.log("🧪 Checking whether the retrieved context can answer the question ...");
    answerability = await checkAnswerability(openai, question, context);

    if (!answerability.answerable) {
      return {
        answer: `The retrieved documents are related, but they do not contain enough information to answer. ${answerability.reason}`,
        answerability,
        chunks: relevantChunks,
        skipped: true,
      };
    }

    console.log(`✅ Context is answerable: ${answerability.reason}`);
  }

  const chatResponse = await openai.chat.completions.create({
    model: CHAT_MODEL,
    temperature: 0.2,
    messages: [
      {
        role: "system",
        content:
          "You are a RAG assistant for capital-market documents. Answer only from the provided context. If the answer is not in the context, say that the documents do not contain enough information. Answer in the same language as the user's question. Always cite the source file name and chunk number.",
      },
      {
        role: "user",
        content: `Context:\n${context}\n\nQuestion:\n${question}`,
      },
    ],
  });

  return {
    answer: chatResponse.choices[0]?.message.content?.trim() ?? "No answer was returned by the model.",
    answerability,
    chunks: relevantChunks,
    skipped: false,
  };
}

async function askAndPrint(openai: OpenAI, question: string, store: StoreItem[], options: AskOptions): Promise<void> {
  console.log("🧠 Searching documents and writing an answer ...");
  const result = await answerQuestion(openai, question, store, options);
  const htmlPath = await saveLastAnswerHtml(question, result.answer, result.chunks, result.answerability);

  if (options.debug) {
    printDebugChunks(result.chunks);
  }

  console.log(`\n${result.answer}`);
  console.log(`\n📝 Saved RTL view: ${htmlPath}`);
}

async function main(): Promise<void> {
  const apiKey = requireApiKey();
  const openai = new OpenAI({ apiKey });
  const store = await loadStore();
  const cliArgs = parseCliArgs(process.argv.slice(2));

  console.log(`📚 Loaded ${store.length} chunks from store.json`);
  console.log(`🔢 Retrieving top ${Math.min(cliArgs.topK, store.length)} of ${store.length} chunks`);
  if (cliArgs.minScore !== undefined) {
    console.log(`🎚️ Filtering chunks below min-score ${cliArgs.minScore}`);
  }
  if (cliArgs.checkAnswerable) {
    console.log("🧪 Answerability check is enabled");
  }
  console.log("ℹ️ Hebrew answers are also saved to answers/last-answer.html for correct RTL display.");

  if (cliArgs.question) {
    await askAndPrint(openai, cliArgs.question, store, cliArgs);
    return;
  }

  console.log("💬 Type a question and press Enter. Type exit or quit to leave.");

  const rl = readline.createInterface({ input, output });

  try {
    while (true) {
      const rawQuestion = (await rl.question("\nquestion> ")).trim();

      if (!rawQuestion) {
        continue;
      }

      if (["exit", "quit"].includes(rawQuestion.toLowerCase())) {
        console.log("👋 Bye");
        break;
      }

      try {
        const parsedInput = parseCliArgs(rawQuestion.split(/\s+/), cliArgs);

        if (!parsedInput.question) {
          console.error("❌ Missing question text.");
          continue;
        }

        await askAndPrint(openai, parsedInput.question, store, parsedInput);
      } catch (error: unknown) {
        const message = error instanceof Error ? error.message : String(error);
        console.error(`❌ Question failed: ${message}`);
      }
    }
  } finally {
    rl.close();
  }
}

main().catch((error: unknown) => {
  const message = error instanceof Error ? error.message : String(error);
  console.error(`❌ ask failed: ${message}`);
  process.exitCode = 1;
});
