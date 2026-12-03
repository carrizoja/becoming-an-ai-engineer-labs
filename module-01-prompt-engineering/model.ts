// Shared model picker for the Module 1 TypeScript exercises.
//
// Model names are "<provider>:<model>". Ollama is the free default.
// Examples: ollama:llama3.2, openai:gpt-4.1-mini, anthropic:claude-haiku-5-5, google:gemini-2.5-flash
import { createAnthropic } from '@ai-sdk/anthropic';
import { createGoogleGenerativeAI } from '@ai-sdk/google';
import { createOpenAI } from '@ai-sdk/openai';
import { createOpenAICompatible } from '@ai-sdk/openai-compatible';
import type { LanguageModel } from 'ai';

export const modelName = process.env.MODEL ?? 'ollama:llama3.2';

export function pickModel(): LanguageModel {
  const [provider, ...rest] = modelName.split(':');
  const modelId = rest.join(':');
  const ollamaUrl = process.env.OLLAMA_URL ?? 'http://localhost:11434';
  switch (provider) {
    case 'ollama':
      // supportsStructuredOutputs: send the full JSON Schema to Ollama, not just "reply in JSON".
      return createOpenAICompatible({
        name: 'ollama',
        baseURL: `${ollamaUrl}/v1`,
        supportsStructuredOutputs: true,
      })(modelId);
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
