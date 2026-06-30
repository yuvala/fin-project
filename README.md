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

כתבו שאלה באנגלית או בעברית. קבצי הדוגמה ב-`data/` כתובים באנגלית כדי להימנע מבעיות כיוון טקסט ב-CLI. הסקריפט ייצור embedding לשאלה, ימצא את 4 ה-chunks הכי דומים, וישלח אותם ל-`gpt-4o-mini` עם הנחיה לענות רק לפי ההקשר ולציין מקור.

אפשר גם לשאול שאלה חד-פעמית ישירות מהפקודה:

```bash
npm run ask -- "What was Alpha Technologies revenue?"
```

כדי ללמוד איך ה-retrieval עובד, אפשר להפעיל מצב debug ולהקטין את מספר ה-chunks שנכנסים להקשר:

```bash
npm run ask -- --debug --top-k=1 "What was Alpha Technologies revenue?"
```

אפשר גם להוסיף סף מינימלי ל-similarity כדי לא לשלוח למודל מקורות חלשים מדי:

```bash
npm run ask -- --debug --top-k=3 --min-score=0.60 "Who is the CEO of Alpha Technologies?"
```

כדי להוסיף בדיקה שמוודאת שהמקורות שנשלפו באמת עונים על השאלה, ולא רק קשורים אליה, אפשר להפעיל answerability check:

```bash
npm run ask -- --debug --top-k=5 --min-score=0.55 --check-answerable "Who is the CEO of Alpha Technologies?"
```

הבדיקה הזו מוסיפה קריאת LLM נוספת, אבל היא עוזרת למנוע מצב שבו chunk קשור לחברה מוחזר כמקור למרות שאין בו את התשובה.

בדיקה לדוגמה שביצענו:

```bash
npm run search -- --top-k=5 --min-score=0.55 "Who is the CEO of Alpha Technologies?"
```

החיפוש החזיר את `alpha-tech-guidance.txt#0` עם similarity בערך `0.575`, כי המסמך קשור ל-Alpha Technologies ול-management. אבל הוא לא מכיל CEO. לכן, עם:

```bash
npm run ask -- --debug --top-k=5 --min-score=0.55 --check-answerable "Who is the CEO of Alpha Technologies?"
```

המערכת עוצרת לפני יצירת תשובה ואומרת שהמסמכים קשורים אבל לא מכילים מספיק מידע. זו נקודה חשובה ב-RAG: similarity מודד קשר סמנטי, לא ודאות שיש תשובה.

במצב אינטראקטיבי אפשר להקליד דגלים בתחילת שורת השאלה:

```text
question> --debug --top-k=3 --min-score=0.60 --check-answerable Who is the CEO of Alpha Technologies?
```

כאשר יש רק שני מסמכי דוגמה ו-`top-k` הוא 4, המערכת שולפת בפועל את כל המסמכים לכל שאלה. לכן `--top-k=1` שימושי יותר ללמידה ראשונית.

אחרי הוספת מסמכים חדשים ל-`data/`, הריצו שוב:

```bash
npm run ingest
```

שאלות בדיקה שימושיות:

```bash
npm run ask -- --debug --top-k=3 "What was Alpha Technologies Q1 revenue?"
npm run ask -- --debug --top-k=3 "Did Example Bank announce a dividend?"
npm run ask -- --debug --top-k=3 "Why did government bond yields move higher?"
```

אפשר גם ליצור דוח HTML מרוכז לכל שאלות הבדיקה:

```bash
npm run report -- --top-k=3
```

או עם סף similarity:

```bash
npm run report -- --top-k=3 --min-score=0.60
```

הדוח נשמר ב:

```text
answers/report.html
```

שימו לב: `report` מריץ כמה שאלות, ולכן מבצע כמה קריאות API.

כדי לבדוק את איכות ה-retrieval עצמו בלי להריץ תשובות chat, השתמשו ב-eval:

```bash
npm run eval -- --top-k=3
```

או עם סף similarity:

```bash
npm run eval -- --top-k=3 --min-score=0.60
```

הדוח נשמר ב:

```text
answers/eval.html
```

כדי לבחור `min-score` בצורה יותר מסודרת, אפשר להריץ tuning על כמה ספים באותה בדיקה:

```bash
npm run tune -- --top-k=3
```

אפשר גם להגדיר ידנית אילו ספים לבדוק:

```bash
npm run tune -- --top-k=3 --thresholds=none,0.50,0.55,0.60,0.65
```

הדוח נשמר ב:

```text
answers/tune.html
```

`tune` יוצר embeddings לשאלות הבדיקה פעם אחת, ואז בודק כמה ערכי `min-score` בלי לנחש ידנית. ההמלצה שלו שמרנית: קודם הוא מעדיף סף שעובר שאלות מסוג "אין מקור", ורק אחר כך ממקסם את מספר ההצלחות הכללי.

`eval` בודק האם המקור הצפוי נמצא ב-top-k. זה כלי טוב יותר מ-`report` כשמנסים להבין האם החיפוש הסמנטי עובד.

כדי לראות רק את שלב ה-retrieval בלי תשובת LLM, השתמשו ב-search:

```bash
npm run search -- --top-k=5 --min-score=0.55 "What was Alpha Technologies Q1 revenue?"
```

הדוח נשמר ב:

```text
answers/search.html
```

זה הכלי הכי נוח כדי להבין האם הבעיה היא בחיפוש המקורות או בניסוח התשובה של המודל.

סדר עבודה מומלץ בזמן פיתוח:

```text
ingest -> search -> ask --check-answerable -> eval -> tune
```

- `search` מראה מה נכנס לקונטקסט.
- `ask --check-answerable` בודק אם באמת אפשר לענות מהקונטקסט.
- `eval` ו-`tune` בודקים את איכות ה-retrieval בצורה שיטתית.

בטרמינלים מסוימים, במיוחד ב-Windows, עברית יכולה להופיע בכיוון לא נכון. לכן `npm run ask` שומר כל תשובה גם לקובץ:

```text
answers/last-answer.html
```

פתחו אותו בדפדפן כדי לראות תשובות בעברית עם כיוון RTL תקין.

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
- `src/search.ts` - חיפוש retrieval בלבד בלי תשובת LLM.
- `src/report.ts` - דוח HTML עם תשובות, מקורות ו-scores.
- `src/eval.ts` - בדיקת retrieval מול מקורות צפויים.
- `src/tune.ts` - השוואת כמה ערכי `min-score` ובחירת סף מומלץ.

## הערה חשובה

הפרויקט לא שומר את `store.json` ב-git כי הוא נבנה מחדש מהמסמכים ומכיל embeddings. אם משנים את קבצי `data/`, כדאי להריץ שוב:

```bash
npm run ingest
```
