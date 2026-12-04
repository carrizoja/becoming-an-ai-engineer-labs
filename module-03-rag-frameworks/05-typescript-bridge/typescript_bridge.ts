// TypeScript bridge: Module 2's 79 chunks in pgvector through LangChain.js, scored like the Python run.
//
// Start pgvector:  docker compose -f module-02-rag-vector-databases/docker-compose.yml up -d --wait pgvector
// Run:             node module-03-rag-frameworks/05-typescript-bridge/typescript_bridge.ts
// Other port:      PG_PORT=5434 node module-03-rag-frameworks/05-typescript-bridge/typescript_bridge.ts
//
// Needs `ollama pull nomic-embed-text`. With your own key, swap OllamaEmbeddings for another provider
// package (for example @langchain/openai); the numbers below are the Ollama ones.
//
// The chunks and questions are Module 2's JSON files, read as-is. Only retrieval is ported: the job is to
// show that LangChain.js on pgvector returns the same chunks as LangChain in Python (exercise 02).
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import type { Document } from '@langchain/core/documents';
import { OllamaEmbeddings } from '@langchain/ollama';
import { PGVectorStore } from '@langchain/pgvector';
import pg from 'pg';

interface Chunk {
  id: string;
  lesson: string;
  lessonTitle: string;
  heading: string;
  text: string;
}

interface Question {
  question: string;
  expectedChunkIds: string[];
}

const EMBED_MODEL = 'nomic-embed-text';
const K = 5;
const K_SHOWN = 4; // the top 4 that Module 2 puts in the prompt
const TABLE = 'module_03_langchainjs';
const DEFAULT_QUESTION = 'Which temperature should I use when extracting data from text?';

// Exercise 02's Python LangChain run on the same chunks, questions, model, and k: its totals and the
// answerable questions it missed. Retrieval is deterministic given the embeddings, so these must match.
const PYTHON_LANGCHAIN = {
  recall: 0.75,
  hits: 14,
  total: 18,
  missed: [
    'Why does asking the same thing twice give me different answers?',
    'How do I keep user-provided text from being read as instructions?',
    'How should I pick the examples I put in a prompt?',
    'Is asking the model to reply in JSON enough to get valid JSON?',
  ],
};

const module2 = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'module-02-rag-vector-databases', 'rag');
const connection = {
  host: '127.0.0.1',
  port: Number(process.env.PG_PORT ?? '5433'),
  user: 'rag',
  password: 'rag',
  database: 'rag',
};

/** PGVectorStore's id column is a Postgres `uuid`, so each chunk id maps to a stable UUID-shaped digest. */
function chunkUuid(chunkId: string): string {
  const hex = createHash('sha256').update(chunkId).digest('hex').slice(0, 32).split('');
  hex[12] = '5'; // version nibble
  hex[16] = ((Number.parseInt(hex[16], 16) & 0x3) | 0x8).toString(16); // variant bits
  const h = hex.join('');
  return `${h.slice(0, 8)}-${h.slice(8, 12)}-${h.slice(12, 16)}-${h.slice(16, 20)}-${h.slice(20)}`;
}

/** Module 2's recall@k and hit@k (rag/evaluation.py), ported line for line: answerable questions only. */
function scoreRetrieval(rows: Array<[Question, string[]]>, k: number) {
  const answerable = rows.filter(([question]) => question.expectedChunkIds.length > 0);
  let recall = 0;
  const missed: string[] = [];
  for (const [question, retrieved] of answerable) {
    const top = new Set(retrieved.slice(0, k));
    const found = question.expectedChunkIds.filter((id) => top.has(id)).length;
    recall += found / question.expectedChunkIds.length;
    if (found === 0) missed.push(question.question);
  }
  return { recall: recall / answerable.length, hits: answerable.length - missed.length, total: answerable.length, missed };
}

const chunks: Chunk[] = JSON.parse(await readFile(join(module2, 'corpus.json'), 'utf8'));
const questions: Question[] = JSON.parse(await readFile(join(module2, 'questions.json'), 'utf8'));
const admin = new pg.Pool(connection);
let store: PGVectorStore | undefined;

try {
  // 1. Index: a fresh table, cosine distance, and the chunk text as the only embedded content.
  const started = performance.now();
  await admin.query(`DROP TABLE IF EXISTS ${TABLE}`);
  store = await PGVectorStore.initialize(
    new OllamaEmbeddings({ model: EMBED_MODEL, baseUrl: process.env.OLLAMA_URL ?? 'http://localhost:11434' }),
    {
      postgresConnectionOptions: connection,
      tableName: TABLE,
      columns: { idColumnName: 'id', vectorColumnName: 'embedding', contentColumnName: 'text', metadataColumnName: 'metadata' },
      distanceStrategy: 'cosine',
      dimensions: 768,
    },
  );
  const documents: Document[] = chunks.map((chunk) => ({
    pageContent: chunk.text,
    metadata: { chunkId: chunk.id, lessonTitle: chunk.lessonTitle, heading: chunk.heading },
  }));
  await store.addDocuments(documents, { ids: chunks.map((chunk) => chunkUuid(chunk.id)) });
  const seconds = ((performance.now() - started) / 1000).toFixed(1);
  console.log(`1. Indexed ${chunks.length} Documents with ${EMBED_MODEL} in pgvector table ${TABLE} (cosine) in ${seconds}s`);
  console.log(`   Ids are UUIDs, e.g. ${chunks[0].id} -> ${chunkUuid(chunks[0].id)}; the chunk id stays in metadata.`);

  // 2. Raw scores: pgvector's cosine distance, as in Python LangChain on Chroma. Lower is closer.
  console.log(`\n2. Question: ${DEFAULT_QUESTION}\n   Top ${K_SHOWN}: pgvector's score = cosine distance, then cosine similarity = 1 - distance`);
  const top = await store.similaritySearchWithScore(DEFAULT_QUESTION, K_SHOWN);
  top.forEach(([document, distance], n) => {
    console.log(`   [${n + 1}] distance ${distance.toFixed(3)}  similarity ${(1 - distance).toFixed(3)}  ` +
      `${document.metadata.lessonTitle} > ${document.metadata.heading}`);
  });

  // 3. Retrieval quality over Module 2's labelled questions.
  const rows: Array<[Question, string[]]> = [];
  for (const question of questions) {
    const results = await store.similaritySearch(question.question, K);
    rows.push([question, results.map((document) => String(document.metadata.chunkId))]);
  }
  const score = scoreRetrieval(rows, K);
  console.log(`\n3. Retrieval over ${questions.length} questions: recall@${K} ${score.recall.toFixed(2)}, hit@${K} ${score.hits}/${score.total}`);

  // 4. The comparison this exercise exists for.
  console.log('\n4. LangChain.js + pgvector next to Python LangChain + Chroma (exercise 02)\n');
  console.log(`   ${'metric'.padEnd(10)} ${'Python'.padStart(8)} ${'TypeScript'.padStart(11)}`);
  console.log(`   ${'recall@5'.padEnd(10)} ${PYTHON_LANGCHAIN.recall.toFixed(2).padStart(8)} ${score.recall.toFixed(2).padStart(11)}`);
  console.log(`   ${'hit@5'.padEnd(10)} ${`${PYTHON_LANGCHAIN.hits}/${PYTHON_LANGCHAIN.total}`.padStart(8)} ${`${score.hits}/${score.total}`.padStart(11)}`);
  const mismatch = questions.find((q) => q.expectedChunkIds.length > 0 &&
    PYTHON_LANGCHAIN.missed.includes(q.question) !== score.missed.includes(q.question));
  const same = mismatch === undefined && score.recall.toFixed(2) === PYTHON_LANGCHAIN.recall.toFixed(2);
  if (same) {
    console.log('\n   Same scores and the same missed questions: the port retrieves what the Python pipeline retrieves.');
  } else {
    console.log(`\n   The runs differ${mismatch ? `. First mismatching question: ${mismatch.question}` : ' in recall only.'}`);
    console.log('   Check that only the chunk text is embedded (no metadata, same whitespace), then that both');
    console.log('   stores search exactly: an approximate HNSW index can return a different fifth chunk.');
    process.exitCode = 1;
  }
} catch (error) {
  // Shown as-is on purpose: reading provider and database errors is part of the lesson.
  console.error(`Request failed (${EMBED_MODEL}, pgvector on port ${connection.port}):`, error);
  console.error('Is pgvector running? docker compose -f module-02-rag-vector-databases/docker-compose.yml up -d --wait pgvector');
  process.exitCode = 1;
} finally {
  await store?.end();
  await admin.end();
}
