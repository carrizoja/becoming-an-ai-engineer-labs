// Tool calling basics: let the model call a weather function, then answer.
//
// Run (Ollama, free):     node module-01-prompt-engineering/04-tool-calling-basics/tools.ts
// Run (hosted, own key):  MODEL=openai:gpt-4.1-mini node --env-file=.env module-01-prompt-engineering/04-tool-calling-basics/tools.ts
import { generateText, isStepCount, tool } from 'ai';
import { z } from 'zod';
import { modelName, pickModel } from '../model.ts';

const question = process.env.PROMPT ?? 'Should I bring an umbrella in Lisbon today?';

// Your code, not the model, runs the tool. This stub stands in for a real weather API.
const forecasts: Record<string, { condition: string; temperatureC: number; chanceOfRain: number }> = {
  lisbon: { condition: 'rain', temperatureC: 16, chanceOfRain: 0.8 },
  madrid: { condition: 'sunny', temperatureC: 24, chanceOfRain: 0.05 },
};

const getWeather = tool({
  description: "Get today's weather forecast for a city.",
  inputSchema: z.object({ city: z.string().describe('City name, e.g. Lisbon') }),
  execute: async ({ city }) => ({ city, ...(forecasts[city.toLowerCase()] ?? { condition: 'unknown' }) }),
});

try {
  // stopWhen runs the loop for you: call tools, send results back, stop at a text answer or 3 steps.
  const result = await generateText({
    model: pickModel(),
    instructions: 'You are a concise travel assistant. Use tools for facts you do not know.',
    prompt: question,
    tools: { getWeather },
    stopWhen: isStepCount(3),
    temperature: 0,
    maxRetries: 0,
  });

  for (const step of result.steps) {
    for (const call of step.toolCalls) {
      const output = step.toolResults.find((r) => r.toolCallId === call.toolCallId)?.output;
      console.log(`Tool call: ${call.toolName}(${JSON.stringify(call.input)}) -> ${JSON.stringify(output)}`);
    }
  }
  console.log(`Answer: ${result.text.trim()}`);
} catch (error) {
  console.error(`Request to ${modelName} failed:`, error);
  process.exit(1);
}
