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
const TOP_K = 4;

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

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const projectRoot = path.resolve(__dirname, "..");
const storePath = path.join(projectRoot, "store.json");

/**
 * מוודאת שיש API key לפני שמתחילים לשאול שאלות.
 */
function requireApiKey(): string {
  const apiKey = process.env.OPENAI_API_KEY;

  if (!apiKey) {
    throw new Error("חסר OPENAI_API_KEY. העתיקו .env.example אל .env ומלאו מפתח API.");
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
    throw new Error("store.json לא נמצא. הריצו קודם npm run ingest.");
  }

  const parsed = JSON.parse(rawStore) as StoreItem[];

  if (!Array.isArray(parsed) || parsed.length === 0) {
    throw new Error("store.json ריק או לא תקין. הריצו מחדש npm run ingest.");
  }

  return parsed;
}

/**
 * מוצאת את ה-chunks הכי דומים לשאלה לפי cosine similarity.
 * זו ליבת ה-retrieval: קודם מחפשים הקשר רלוונטי, ורק אחר כך שולחים אותו למודל.
 */
function findMostSimilarChunks(questionEmbedding: number[], store: StoreItem[]): RankedChunk[] {
  return store
    .map((item) => ({
      ...item,
      score: cosineSimilarity(questionEmbedding, item.embedding),
    }))
    .sort((a, b) => b.score - a.score)
    .slice(0, TOP_K);
}

/**
 * בונה טקסט הקשר עם סימון מקור לכל chunk.
 * אחר כך נבקש מהמודל לצטט את המקורות האלה בתשובה.
 */
function buildContext(chunks: RankedChunk[]): string {
  return chunks
    .map(
      (chunk, index) =>
        `[מקור ${index + 1}: ${chunk.source}, chunk ${chunk.chunkIndex}, similarity ${chunk.score.toFixed(3)}]\n${chunk.text}`,
    )
    .join("\n\n---\n\n");
}

async function answerQuestion(openai: OpenAI, question: string, store: StoreItem[]): Promise<string> {
  const embeddingResponse = await openai.embeddings.create({
    model: EMBEDDING_MODEL,
    input: question,
  });

  const questionEmbedding = embeddingResponse.data[0]?.embedding;

  if (!questionEmbedding) {
    throw new Error("לא התקבל embedding עבור השאלה.");
  }

  const relevantChunks = findMostSimilarChunks(questionEmbedding, store);
  const context = buildContext(relevantChunks);

  console.log(
    `🔎 נמצאו ${relevantChunks.length} מקורות רלוונטיים: ${relevantChunks
      .map((chunk) => `${chunk.source}#${chunk.chunkIndex}`)
      .join(", ")}`,
  );

  const chatResponse = await openai.chat.completions.create({
    model: CHAT_MODEL,
    temperature: 0.2,
    messages: [
      {
        role: "system",
        content:
          "אתה עוזר RAG למסמכי שוק הון. ענה רק על סמך ההקשר שסופק. אם התשובה לא מופיעה בהקשר, אמור שאין מספיק מידע במסמכים. בכל תשובה ציין מקור לפי שם הקובץ ומספר ה-chunk.",
      },
      {
        role: "user",
        content: `הקשר:\n${context}\n\nשאלה:\n${question}`,
      },
    ],
  });

  return chatResponse.choices[0]?.message.content?.trim() ?? "לא התקבלה תשובה מהמודל.";
}

async function main(): Promise<void> {
  const apiKey = requireApiKey();
  const openai = new OpenAI({ apiKey });
  const store = await loadStore();

  console.log(`📚 נטענו ${store.length} chunks מתוך store.json`);
  console.log("💬 כתבו שאלה ולחצו Enter. ליציאה כתבו exit או quit.");

  const rl = readline.createInterface({ input, output });

  try {
    while (true) {
      const question = (await rl.question("\nשאלה> ")).trim();

      if (!question) {
        continue;
      }

      if (["exit", "quit"].includes(question.toLowerCase())) {
        console.log("👋 להתראות");
        break;
      }

      try {
        console.log("🧠 מחפש במסמכים ומנסח תשובה ...");
        const answer = await answerQuestion(openai, question, store);
        console.log(`\n${answer}`);
      } catch (error: unknown) {
        const message = error instanceof Error ? error.message : String(error);
        console.error(`❌ השאלה נכשלה: ${message}`);
      }
    }
  } finally {
    rl.close();
  }
}

main().catch((error: unknown) => {
  const message = error instanceof Error ? error.message : String(error);
  console.error(`❌ ask נכשל: ${message}`);
  process.exitCode = 1;
});
