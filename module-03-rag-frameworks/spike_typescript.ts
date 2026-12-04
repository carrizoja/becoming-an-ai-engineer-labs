/** Measure the LangChain.js pgvector bridge against Module 2's labelled questions.
 *
 * Start pgvector first, then run from the repository root:
 *   node module-03-rag-frameworks/spike_typescript.ts
 */

import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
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

const K = 5;
const here = dirname(fileURLToPath(import.meta.url));
const module2 = join(here, '..', 'module-02-rag-vector-databases', 'rag');
const connection = {
  host: '127.0.0.1',
  port: Number(process.env.PG_PORT ?? '5433'),
  user: 'rag',
  password: 'rag',
  database: 'rag',
};

function deterministicUuid(value: string): string {
  const hex = createHash('sha256').update(value).digest('hex').slice(0, 32).split('');
  hex[12] = '5';
  hex[16] = ((Number.parseInt(hex[16], 16) & 0x3) | 0x8).toString(16);
  return `${hex.slice(0, 8).join('')}-${hex.slice(8, 12).join('')}-${hex.slice(12, 16).join('')}-${hex.slice(16, 20).join('')}-${hex.slice(20).join('')}`;
}

function score(results: Array<[Question, string[]]>) {
  const answerable = results.filter(([question]) => question.expectedChunkIds.length > 0);
  let recall = 0;
  let hits = 0;
  for (const [question, retrieved] of answerable) {
    const top = new Set(retrieved.slice(0, K));
    const found = question.expectedChunkIds.filter((id) => top.has(id)).length;
    recall += found / question.expectedChunkIds.length;
    hits += found > 0 ? 1 : 0;
  }
  return { recall_at_5: recall / answerable.length, hits, total: answerable.length };
}

async function main() {
  const chunks: Chunk[] = JSON.parse(await readFile(join(module2, 'corpus.json'), 'utf8'));
  const questions: Question[] = JSON.parse(await readFile(join(module2, 'questions.json'), 'utf8'));
  const admin = new pg.Pool(connection);
  let store: PGVectorStore | undefined;
  try {
    await admin.query('DROP TABLE IF EXISTS module_03_langchainjs_spike');

    const embeddings = new OllamaEmbeddings({
      model: 'nomic-embed-text',
      baseUrl: process.env.OLLAMA_URL ?? 'http://localhost:11434',
    });
    store = await PGVectorStore.initialize(embeddings, {
      postgresConnectionOptions: connection,
      tableName: 'module_03_langchainjs_spike',
      columns: {
        idColumnName: 'id',
        vectorColumnName: 'embedding',
        contentColumnName: 'text',
        metadataColumnName: 'metadata',
      },
      distanceStrategy: 'cosine',
      scoreNormalization: 'distance',
      dimensions: 768,
    });

    const documents: Document[] = chunks.map((chunk) => ({
      pageContent: chunk.text,
      metadata: {
        chunkId: chunk.id,
        lesson: chunk.lesson,
        lessonTitle: chunk.lessonTitle,
        heading: chunk.heading,
      },
    }));
    const ids = chunks.map((chunk) => deterministicUuid(chunk.id));
    await store.addDocuments(documents, { ids });

    const rows: Array<[Question, string[]]> = [];
    let rawScore: number | undefined;
    for (const question of questions) {
      const results = await store.similaritySearchWithScore(question.question, K);
      rawScore ??= results[0]?.[1];
      rows.push([question, results.map(([document]) => String(document.metadata.chunkId))]);
    }

    const idType = await admin.query<{ data_type: string; udt_name: string }>(
      `SELECT data_type, udt_name
         FROM information_schema.columns
        WHERE table_name = 'module_03_langchainjs_spike' AND column_name = 'id'`,
    );

    console.log(JSON.stringify({
      corpus_chunks: chunks.length,
      questions: questions.length,
      retrieval: score(rows),
      id_type: idType.rows[0],
      id_strategy: 'deterministic UUIDv5-shaped SHA-256 digest; original chunk id remains in metadata',
      raw_score_example: rawScore,
      raw_score_meaning: 'cosine distance; lower is closer',
    }, null, 2));
  } finally {
    try {
      await store?.end();
    } finally {
      await admin.end();
    }
  }
}

main().catch((error: unknown) => {
  console.error(error);
  process.exitCode = 1;
});
