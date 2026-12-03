// Count tokens the way the provider bills them, then compute a context budget.
//
// Run (Ollama, free):     node module-00-foundations/02-tokens-and-context-windows/tokens.ts
// Run (hosted, own key):  MODEL=openai:gpt-4.1-mini CONTEXT_LIMIT=1047576 node --env-file=.env module-00-foundations/02-tokens-and-context-windows/tokens.ts
import { createAnthropic } from '@ai-sdk/anthropic';
import { createGoogleGenerativeAI } from '@ai-sdk/google';
import { createOpenAI } from '@ai-sdk/openai';
import { createOpenAICompatible } from '@ai-sdk/openai-compatible';
import { generateText, type LanguageModel } from 'ai';

const [provider, ...rest] = (process.env.MODEL ?? 'ollama:llama3.2').split(':');
const modelId = rest.join(':');
const ollamaUrl = process.env.OLLAMA_URL ?? 'http://localhost:11434';
// The window your request actually gets. Ollama defaults to a few thousand tokens
// unless you raise num_ctx, even when the model itself supports far more.
const contextLimit = Number(process.env.CONTEXT_LIMIT ?? '4096');
const maxOutputTokens = Number(process.env.MAX_OUTPUT_TOKENS ?? '512');

// Roughly the same length in characters, very different in tokens.
const samples: Record<string, string> = {
  'English prose': 'The quick brown fox jumps over the lazy dog near the river bank.',
  'Spanish prose': 'El veloz zorro marrón salta sobre el perro perezoso junto al río.',
  Code: 'const x=await fetch(`${API}/v2/users?id=${uid}&sort=desc`);x.ok&&go();',
  UUIDs: '3f2b9c1e-7d4a-4e8b-9a1f-2c6d8e0b5a7f 9e1d2c3b-4a5f-6e7d-8c9b-0a1f2e3d4c5b',
};
const paragraph =
  'Every request shares one context window across instructions, history, documents, and the reply. ';

function pickModel(): LanguageModel {
  switch (provider) {
    case 'ollama':
      return createOpenAICompatible({ name: 'ollama', baseURL: `${ollamaUrl}/v1` })(modelId);
    case 'openai':
      return createOpenAI()(modelId); // reads OPENAI_API_KEY
    case 'anthropic':
      return createAnthropic()(modelId); // reads ANTHROPIC_API_KEY
    case 'google':
      return createGoogleGenerativeAI({ apiKey: process.env.GEMINI_API_KEY })(modelId);
    default:
      throw new Error(`Unknown provider "${provider}". Use ollama, openai, anthropic, or google.`);
  }
}

const model = pickModel();

// Send the text and read back the provider's own count of input tokens.
async function countInputTokens(text: string): Promise<number> {
  const { usage } = await generateText({ model, prompt: text, maxOutputTokens: 1, maxRetries: 0 });
  return usage.inputTokens ?? Number.NaN;
}

console.log(`Model: ${provider}:${modelId}\n`);
try {
  console.log('Same length, different token cost (includes chat-template overhead):');
  for (const [label, text] of Object.entries(samples)) {
    const tokens = await countInputTokens(text);
    console.log(`  ${label.padEnd(14)} ${String(text.length).padStart(3)} chars -> ${String(tokens).padStart(3)} tokens`);
  }

  console.log(`\nGrowing prompt vs. a ${contextLimit}-token window, reserving ${maxOutputTokens} for the reply:`);
  for (const copies of [1, 50, 250]) {
    const tokens = await countInputTokens(paragraph.repeat(copies));
    const remaining = contextLimit - tokens - maxOutputTokens;
    const status = remaining >= 0 ? 'fits' : 'DOES NOT FIT';
    console.log(
      `  ${String(copies).padStart(3)} paragraphs -> ${String(tokens).padStart(5)} tokens, ${String(remaining).padStart(6)} left  (${status})`,
    );
    if (tokens >= contextLimit) {
      console.log('      ^ the count hit the window: the server truncated the prompt without raising an error');
    }
  }
} catch (error) {
  // Shown as-is on purpose: reading provider errors is part of the lesson.
  console.error(`Request to ${provider}:${modelId} failed:`, error);
  process.exit(1);
}
