# Capital Market RAG CLI

A small educational project demonstrating RAG (Retrieval Augmented Generation) in TypeScript without LangChain: read text documents, split them into chunks, generate embeddings, search using cosine similarity, and send only the relevant context to the LLM.

## Installation

```bash
npm install
```

Create a `.env` file from the example:

```bash
cp .env.example .env
```

On Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Fill in the `.env` file with:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

## Workflow

1. Place `.txt` files in the `data/` folder.
2. Run ingest to build the local store:

```bash
npm run ingest
```

The script will read the documents, split them into chunks of approximately 800 characters with 150 character overlap, generate embeddings using `text-embedding-3-small`, and save everything to `store.json`.

3. Run the interactive question interface:

```bash
npm run ask
```

Type a question. The example files in `data/` are in English to avoid text direction issues in the CLI. The script will generate an embedding for the question, find the 4 most similar chunks, and send them to `gpt-4o-mini` with instructions to answer only based on the context and cite sources.

You can also ask a one-off question directly from the command:

```bash
npm run ask -- "What was Alpha Technologies revenue?"
```

To learn how retrieval works, you can enable debug mode and reduce the number of chunks in the context:

```bash
npm run ask -- --debug --top-k=1 "What was Alpha Technologies revenue?"
```

You can also add a minimum similarity threshold to avoid sending weak sources to the model:

```bash
npm run ask -- --debug --top-k=3 --min-score=0.60 "Who is the CEO of Alpha Technologies?"
```

To add a check that verifies whether the retrieved sources actually answer the question (not just related to it), you can enable answerability check:

```bash
npm run ask -- --debug --top-k=5 --min-score=0.55 --check-answerable "Who is the CEO of Alpha Technologies?"
```

This check adds an extra LLM call, but it helps prevent cases where a related chunk is returned as a source even though it doesn't contain the answer.

You can also add reranking between retrieval and answer generation:

```bash
npm run ask -- --debug --candidate-k=8 --top-k=3 --rerank --check-answerable "What was Alpha Technologies Q1 revenue?"
```

In this mode:

- `candidate-k` is the number of initial chunks retrieved by cosine similarity.
- `rerank` asks the model to rank the candidates by how helpful they are to the question.
- `top-k` is the final number of chunks that go into the answer context.

Reranking also adds an extra LLM call. It's useful when multiple documents are very similar, for example Q1, Q2, and guidance for the same company.

Example search we performed:

```bash
npm run search -- --top-k=5 --min-score=0.55 "Who is the CEO of Alpha Technologies?"
```

The search returned `alpha-tech-guidance.txt#0` with similarity around `0.575`, because the document is related to Alpha Technologies and management. But it doesn't contain the CEO. Therefore, with:

```bash
npm run ask -- --debug --top-k=5 --min-score=0.55 --check-answerable "Who is the CEO of Alpha Technologies?"
```

The system stops before generating an answer and says the documents are related but don't contain enough information. This is an important point in RAG: similarity measures semantic relation, not certainty that an answer exists.

In interactive mode you can type flags at the beginning of the question line:

```text
question> --debug --top-k=3 --min-score=0.60 --check-answerable Who is the CEO of Alpha Technologies?
```

With only two example documents and `top-k` of 4, the system actually retrieves all documents for every question. So `--top-k=1` is more useful for initial learning.

After adding new documents to `data/`, run ingest again:

```bash
npm run ingest
```

Useful test questions:

```bash
npm run ask -- --debug --top-k=3 "What was Alpha Technologies Q1 revenue?"
npm run ask -- --debug --top-k=3 "Did Example Bank announce a dividend?"
npm run ask -- --debug --top-k=3 "Why did government bond yields move higher?"
```

You can also create a consolidated HTML report for all test questions:

```bash
npm run report -- --top-k=3
```

Or with a similarity threshold:

```bash
npm run report -- --top-k=3 --min-score=0.60
```

The report is saved to:

```text
answers/report.html
```

Note: `report` runs multiple questions, so it makes multiple API calls.

To check retrieval quality without running chat answers, use eval:

```bash
npm run eval -- --top-k=3
```

Or with a similarity threshold:

```bash
npm run eval -- --top-k=3 --min-score=0.60
```

The report is saved to:

```text
answers/eval.html
```

To choose `min-score` more systematically, you can run tuning on multiple thresholds in one test:

```bash
npm run tune -- --top-k=3
```

You can also manually set which thresholds to test:

```bash
npm run tune -- --top-k=3 --thresholds=none,0.50,0.55,0.60,0.65
```

The report is saved to:

```text
answers/tune.html
```

`tune` creates embeddings for the test questions once, then tests multiple `min-score` values without manual guessing. Its recommendation is conservative: it first prefers a threshold that passes "no source" questions, then maximizes overall success count.

`eval` checks whether the expected source document is found in top-k. It's a better tool than `report` when trying to understand if semantic search is working.

To see only the retrieval stage without LLM answer, use search:

```bash
npm run search -- --top-k=5 --min-score=0.55 "What was Alpha Technologies Q1 revenue?"
```

The report is saved to:

```text
answers/search.html
```

This is the most convenient tool to understand whether the problem is in source retrieval or in the model's answer phrasing.

Recommended workflow during development:

```text
ingest -> search -> ask --rerank --check-answerable -> eval -> tune
```

- `search` shows what goes into the context.
- `rerank` reorders similar candidates before they enter the context.
- `ask --check-answerable` checks whether an answer can actually be generated from the context.
- `eval` and `tune` check retrieval quality systematically.

On some terminals, especially Windows, text might display in the wrong direction. Therefore `npm run ask` saves every answer to a file:

```text
answers/last-answer.html
```

Open it in a browser to see answers with proper RTL (right-to-left) text direction.

To exit the CLI, type:

```text
exit
```

or:

```text
quit
```

## Key Files

- `src/chunk.ts` - text splitting into chunks with overlap.
- `src/similarity.ts` - cosine similarity calculation.
- `src/ingest.ts` - build `store.json` from `data/*.txt` files.
- `src/ask.ts` - interactive question loop with retrieval and source-based answers.
- `src/search.ts` - retrieval only, without LLM answer generation.
- `src/report.ts` - HTML report with answers, sources, and scores.
- `src/eval.ts` - test retrieval against expected sources.
- `src/tune.ts` - compare multiple `min-score` values and select a recommended threshold.

## Important Note

The project doesn't save `store.json` to git because it's built from documents and contains embeddings. If you modify files in `data/`, run ingest again:

```bash
npm run ingest
```
