export interface TextChunk {
  text: string;
  index: number;
}

/**
 * מחלקת טקסט ארוך לחתיכות בגודל קבוע יחסית, עם חפיפה בין חתיכות.
 * החפיפה עוזרת לשמור הקשר כאשר רעיון חשוב נמצא בדיוק בגבול בין שני chunks.
 */
export function chunkText(
  text: string,
  chunkSize = 800,
  overlap = 150,
): TextChunk[] {
  const normalizedText = text.replace(/\r\n/g, "\n").trim();

  if (!normalizedText) {
    return [];
  }

  if (overlap >= chunkSize) {
    throw new Error("overlap חייב להיות קטן מ-chunkSize");
  }

  const chunks: TextChunk[] = [];
  let start = 0;
  let index = 0;

  while (start < normalizedText.length) {
    const end = Math.min(start + chunkSize, normalizedText.length);
    const chunk = normalizedText.slice(start, end).trim();

    if (chunk) {
      chunks.push({ text: chunk, index });
      index += 1;
    }

    if (end === normalizedText.length) {
      break;
    }

    start = end - overlap;
  }

  return chunks;
}
