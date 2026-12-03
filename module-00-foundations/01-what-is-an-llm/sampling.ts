// Same prompt, different answers: sample one prompt several times at two temperatures.
//
// Run (Ollama, free):     node module-00-foundations/01-what-is-an-llm/sampling.ts
// Run (hosted, own key):  MODEL=openai:gpt-4.1-mini node --env-file=.env module-00-foundations/01-what-is-an-llm/sampling.ts
import { createAnthropic } from '@ai-sdk/anthropic';
import { createGoogleGenerativeAI } from '@ai-sdk/google';
import { createOpenAI } from '@ai-sdk/openai';
import { createOpenAICompatible } from '@ai-sdk/openai-compatible';
import { generateText, type LanguageModel } from 'ai';

// Model names are "<provider>:<model>". Ollama is the free default.
const [provider, ...rest] = (process.env.MODEL ?? 'ollama:llama3.2').split(':');
const modelId = rest.join(':');
const ollamaUrl = process.env.OLLAMA_URL ?? 'http://localhost:11434';
const prompt =
  process.env.PROMPT ?? 'Invent a name for a coffee shop run by robots. Reply with the name only.';
const samples = Number(process.env.SAMPLES ?? '4');
const temperatures = [0, 1];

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
console.log(`Model:  ${provider}:${modelId}\nPrompt: ${prompt}\n`);

try {
  for (const temperature of temperatures) {
    const answers: string[] = [];
    for (let i = 0; i < samples; i++) {
      const { text } = await generateText({ model, prompt, temperature, maxOutputTokens: 30, maxRetries: 0 });
      answers.push(text.trim());
    }
    console.log(`temperature=${temperature}  (${new Set(answers).size} distinct of ${samples})`);
    for (const answer of answers) console.log(`  - ${answer}`);
    console.log();
  }
} catch (error) {
  // Shown as-is on purpose: reading provider errors is part of the lesson.
  console.error(`Request to ${provider}:${modelId} failed:`, error);
  process.exit(1);
}
