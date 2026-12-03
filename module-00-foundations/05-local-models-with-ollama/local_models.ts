// List the models installed in Ollama, then time the same prompt cold and warm.
//
// Run (Ollama only):  node module-00-foundations/05-local-models-with-ollama/local_models.ts
// Compare models:     MODELS=llama3.2,qwen2.5 node module-00-foundations/05-local-models-with-ollama/local_models.ts
import { createOpenAICompatible } from '@ai-sdk/openai-compatible';
import { streamText } from 'ai';

const ollamaUrl = process.env.OLLAMA_URL ?? 'http://localhost:11434';
const models = (process.env.MODELS ?? 'llama3.2')
  .split(',')
  .map((name) => name.trim())
  .filter(Boolean);
const prompt = process.env.PROMPT ?? 'Explain in two sentences why a cache speeds up a web app.';

type InstalledModel = {
  name: string;
  size: number;
  details?: { parameter_size?: string; quantization_level?: string };
};

// Call Ollama's native REST API (not the OpenAI-compatible one).
async function ollamaApi<T>(path: string, body?: unknown): Promise<T> {
  const response = await fetch(`${ollamaUrl}${path}`, {
    method: body === undefined ? 'GET' : 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) throw new Error(`${path} returned HTTP ${response.status}: ${await response.text()}`);
  return (await response.json()) as T;
}

const ollama = createOpenAICompatible({ name: 'ollama', baseURL: `${ollamaUrl}/v1`, includeUsage: true });

// Return seconds to first token, total seconds, and output tokens for one streamed answer.
async function timedRun(model: string) {
  const start = performance.now();
  let firstTokenAt: number | undefined;
  const result = streamText({ model: ollama(model), prompt, maxRetries: 0 });
  for await (const part of result.fullStream) {
    if (part.type === 'text-delta' && firstTokenAt === undefined) firstTokenAt = performance.now();
    if (part.type === 'error') throw part.error;
  }
  const end = performance.now();
  const usage = await result.usage;
  return { first: ((firstTokenAt ?? end) - start) / 1000, total: (end - start) / 1000, tokens: usage.outputTokens ?? 0 };
}

let installed: InstalledModel[];
try {
  ({ models: installed } = await ollamaApi<{ models: InstalledModel[] }>('/api/tags'));
} catch (error) {
  console.error(`Cannot reach Ollama at ${ollamaUrl}:`, error, '\nStart it with: ollama serve');
  process.exit(1);
}

console.log(`Installed in Ollama at ${ollamaUrl}:`);
for (const item of installed) {
  const sizeGb = (item.size / 1e9).toFixed(1).padStart(5);
  const params = (item.details?.parameter_size ?? '?').padStart(6);
  console.log(`  ${item.name.padEnd(28)} ${sizeGb} GB  ${params}  ${item.details?.quantization_level ?? ''}`);
}

const installedNames = new Set(installed.flatMap((item) => [item.name, item.name.replace(/:latest$/, '')]));
console.log(`\nPrompt: ${prompt}\n`);
for (const model of models) {
  if (!installedNames.has(model)) {
    console.log(`  ${model}: not installed. Run: ollama pull ${model}`);
    continue;
  }
  try {
    // keep_alive: 0 unloads the model, so the first run below includes loading it into memory.
    await ollamaApi('/api/generate', { model, keep_alive: 0 });
    for (const label of ['cold', 'warm']) {
      const { first, total, tokens } = await timedRun(model);
      const rate = total ? tokens / total : 0;
      console.log(
        `  ${model} ${label}: first token ${first.toFixed(2).padStart(5)}s, total ${total.toFixed(2).padStart(5)}s, ${tokens} tokens (${rate.toFixed(0)} tok/s overall)`,
      );
    }
  } catch (error) {
    // Shown as-is on purpose: reading provider errors is part of the lesson.
    console.error(`  ${model} failed:`, error);
    process.exit(1);
  }
}
