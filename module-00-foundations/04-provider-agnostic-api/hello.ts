// Hello, model: stream one answer from an LLM with the AI SDK.
//
// Run (Ollama, free):     node module-00-foundations/04-provider-agnostic-api/hello.ts
// Run (hosted, own key):  MODEL=openai:gpt-4.1-mini node --env-file=.env module-00-foundations/04-provider-agnostic-api/hello.ts
import { createAnthropic } from '@ai-sdk/anthropic';
import { createGoogleGenerativeAI } from '@ai-sdk/google';
import { createOpenAI } from '@ai-sdk/openai';
import { createOpenAICompatible } from '@ai-sdk/openai-compatible';
import { streamText, type LanguageModel } from 'ai';

// Model names are "<provider>:<model>". Ollama is the free default.
const [provider, ...rest] = (process.env.MODEL ?? 'ollama:llama3.2').split(':');
const modelId = rest.join(':');
const ollamaUrl = process.env.OLLAMA_URL ?? 'http://localhost:11434';
const prompt = process.env.PROMPT ?? 'In one sentence, what is a token in a language model?';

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

const result = streamText({ model: pickModel(), prompt, maxRetries: 0 });
for await (const part of result.fullStream) {
  if (part.type === 'text-delta') process.stdout.write(part.text);
  if (part.type === 'error') {
    console.error(`\nRequest to ${provider}:${modelId} failed:`, part.error);
    process.exit(1);
  }
}
process.stdout.write('\n');
