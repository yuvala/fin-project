# Capital Market RAG CLI

פרויקט לימודי קטן שמדגים RAG ב-TypeScript בלי LangChain: קוראים מסמכי טקסט, מחלקים ל-chunks, יוצרים embeddings, מחפשים דמיון קוסינוס, ושולחים ל-LLM רק את ההקשר הרלוונטי.

## התקנה

```bash
npm install
```

צרו קובץ `.env` מתוך הדוגמה:

```bash
cp .env.example .env
```

ב-Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

מלאו בקובץ `.env` את:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

## זרימה

1. הכניסו קבצי `.txt` לתיקיית `data/`.
2. הריצו ingest כדי לבנות את המאגר המקומי:

```bash
npm run ingest
```

הסקריפט יקרא את המסמכים, יחלק אותם ל-chunks של בערך 800 תווים עם overlap של 150 תווים, ייצור embeddings עם `text-embedding-3-small`, וישמור את הכל בקובץ `store.json`.

3. הריצו את ממשק השאלות:

```bash
npm run ask
```

כתבו שאלה בעברית או באנגלית. הסקריפט ייצור embedding לשאלה, ימצא את 4 ה-chunks הכי דומים, וישלח אותם ל-`gpt-4o-mini` עם הנחיה לענות רק לפי ההקשר ולציין מקור.

ליציאה מה-CLI כתבו:

```text
exit
```

או:

```text
quit
```

## קבצים מרכזיים

- `src/chunk.ts` - חלוקת טקסט ל-chunks עם overlap.
- `src/similarity.ts` - חישוב cosine similarity.
- `src/ingest.ts` - בניית `store.json` מתוך קבצי `data/*.txt`.
- `src/ask.ts` - לולאת שאלות אינטראקטיבית עם retrieval ותשובה מבוססת מקור.

## הערה חשובה

הפרויקט לא שומר את `store.json` ב-git כי הוא נבנה מחדש מהמסמכים ומכיל embeddings. אם משנים את קבצי `data/`, כדאי להריץ שוב:

```bash
npm run ingest
```
