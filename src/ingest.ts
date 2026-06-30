import "dotenv/config";

import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import OpenAI from "openai";

import { chunkText } from "./chunk.js";

const EMBEDDING_MODEL = "text-embedding-3-small";
const EMBEDDING_BATCH_SIZE = 50;

interface StoreItem {
  id: string;
  source: string;
  chunkIndex: number;
  text: string;
  embedding: number[];
}

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const projectRoot = path.resolve(__dirname, "..");
const dataDir = path.join(projectRoot, "data");
const storePath = path.join(projectRoot, "store.json");

/**
 * מוודאת שיש API key לפני שפונים ל-OpenAI.
 * בלי המפתח אין טעם להמשיך כי שלב ה-embedding ייכשל.
 */
function requireApiKey(): string {
  const apiKey = process.env.OPENAI_API_KEY;

  if (!apiKey) {
    throw new Error("חסר OPENAI_API_KEY. העתיקו .env.example אל .env ומלאו מפתח API.");
  }

  return apiKey;
}

/**
 * קוראת את כל קבצי הטקסט מתיקיית data.
 * אם אין תיקייה או אין קבצי txt, מחזירה שגיאה ברורה למשתמש.
 */
async function readTextFiles(): Promise<Array<{ fileName: string; text: string }>> {
  let entries: string[];

  try {
    entries = await fs.readdir(dataDir);
  } catch {
    throw new Error("תיקיית data לא קיימת. צרו תיקייה בשם data והכניסו אליה קבצי .txt.");
  }

  const txtFiles = entries.filter((entry) => entry.toLowerCase().endsWith(".txt"));

  if (txtFiles.length === 0) {
    throw new Error("תיקיית data ריקה מקבצי .txt. הוסיפו לפחות מסמך טקסט אחד.");
  }

  return Promise.all(
    txtFiles.map(async (fileName) => {
      const fullPath = path.join(dataDir, fileName);
      const text = await fs.readFile(fullPath, "utf8");

      return { fileName, text };
    }),
  );
}

/**
 * מחלקת מערך לקבוצות קטנות.
 * כאן זה שומר שכל בקשת embeddings תכיל עד 50 chunks.
 */
function splitIntoBatches<T>(items: T[], batchSize: number): T[][] {
  const batches: T[][] = [];

  for (let i = 0; i < items.length; i += batchSize) {
    batches.push(items.slice(i, i + batchSize));
  }

  return batches;
}

async function main(): Promise<void> {
  const apiKey = requireApiKey();
  const openai = new OpenAI({ apiKey });

  console.log("📄 קורא מסמכים מתוך data/ ...");
  const documents = await readTextFiles();
  console.log(`✅ נמצאו ${documents.length} קבצי טקסט`);

  const chunks = documents.flatMap((document) =>
    chunkText(document.text).map((chunk) => ({
      source: document.fileName,
      chunkIndex: chunk.index,
      text: chunk.text,
    })),
  );

  if (chunks.length === 0) {
    throw new Error("לא נוצרו chunks. בדקו שקבצי הטקסט אינם ריקים.");
  }

  console.log(`✂️ נוצרו ${chunks.length} chunks`);
  console.log(`🧠 יוצר embeddings במנות של עד ${EMBEDDING_BATCH_SIZE} ...`);

  const store: StoreItem[] = [];
  const batches = splitIntoBatches(chunks, EMBEDDING_BATCH_SIZE);

  for (let batchIndex = 0; batchIndex < batches.length; batchIndex += 1) {
    const batch = batches[batchIndex];
    const response = await openai.embeddings.create({
      model: EMBEDDING_MODEL,
      input: batch.map((item) => item.text),
    });

    for (let i = 0; i < batch.length; i += 1) {
      const item = batch[i];
      const embedding = response.data[i]?.embedding;

      if (!embedding) {
        throw new Error(`לא התקבל embedding עבור chunk ${item.source}#${item.chunkIndex}`);
      }

      store.push({
        id: `${item.source}#${item.chunkIndex}`,
        source: item.source,
        chunkIndex: item.chunkIndex,
        text: item.text,
        embedding,
      });
    }

    console.log(`✅ הושלמה מנה ${batchIndex + 1}/${batches.length} (${store.length}/${chunks.length} embeddings)`);
  }

  await fs.writeFile(storePath, JSON.stringify(store, null, 2), "utf8");
  console.log(`💾 נשמר store.json עם ${store.length} chunks`);
}

main().catch((error: unknown) => {
  const message = error instanceof Error ? error.message : String(error);
  console.error(`❌ ingest נכשל: ${message}`);
  process.exitCode = 1;
});
