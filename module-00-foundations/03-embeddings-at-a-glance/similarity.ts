// Embed a few sentences and rank them by meaning, not by shared words.
//
// Run (Ollama, free):     node module-00-foundations/03-embeddings-at-a-glance/similarity.ts
// Run (hosted, own key):  EMBEDDING_MODEL=openai:text-embedding-3-small node --env-file=.env module-00-foundations/03-embeddings-at-a-glance/similarity.ts
import { createGoogleGenerativeAI } from '@ai-sdk/google';
import { createOpenAI } from '@ai-sdk/openai';
import { createOpenAICompatible } from '@ai-sdk/openai-compatible';
import { cosineSimilarity, embedMany, type EmbeddingModel } from 'ai';

// Embedding models are separate from chat models. nomic-embed-text runs on Ollama for free.
// Anthropic does not offer an embedding model, so it is not listed here.
const [provider, ...rest] = (process.env.EMBEDDING_MODEL ?? 'ollama:nomic-embed-text').split(':');
const modelId = rest.join(':');
const ollamaUrl = process.env.OLLAMA_URL ?? 'http://localhost:11434';
const query = process.env.QUERY ?? 'How do I get my money back?';
const documents = [
  'Refunds are issued to the original payment method within 5 business days.',
  'You can return an item for a full reimbursement if it arrives damaged.',
  'Our office is closed on public holidays.',
  "Money can't buy happiness, but it can buy coffee.",
  'Reset your password from the account settings page.',
];

function pickEmbeddingModel(): EmbeddingModel {
  switch (provider) {
    case 'ollama':
      return createOpenAICompatible({ name: 'ollama', baseURL: `${ollamaUrl}/v1` }).embeddingModel(modelId);
    case 'openai':
      return createOpenAI().embeddingModel(modelId); // reads OPENAI_API_KEY
    case 'google':
      return createGoogleGenerativeAI({ apiKey: process.env.GEMINI_API_KEY }).embeddingModel(modelId);
    default:
      throw new Error(`Unknown provider "${provider}". Use ollama, openai, or google.`);
  }
}

let embeddings: number[][];
try {
  ({ embeddings } = await embedMany({ model: pickEmbeddingModel(), values: [query, ...documents], maxRetries: 0 }));
} catch (error) {
  // Shown as-is on purpose: reading provider errors is part of the lesson.
  console.error(`Request to ${provider}:${modelId} failed:`, error);
  process.exit(1);
}

const [queryVector, ...documentVectors] = embeddings;
console.log(`Model: ${provider}:${modelId}  (${queryVector.length} dimensions per vector)`);
console.log(`First values of the query vector: [${queryVector.slice(0, 5).map((v) => v.toFixed(3)).join(', ')}]\n`);
console.log(`Query: ${query}\n`);

const ranked = documents
  .map((text, i) => ({ text, score: cosineSimilarity(queryVector, documentVectors[i]) }))
  .sort((a, b) => b.score - a.score);
for (const { score, text } of ranked) console.log(`  ${score.toFixed(3)}  ${text}`);
