// Structured output: extract a typed object from an email and validate it.
//
// Run (Ollama, free):     node module-01-prompt-engineering/03-structured-output/structured.ts
// Run (hosted, own key):  MODEL=openai:gpt-4.1-mini node --env-file=.env module-01-prompt-engineering/03-structured-output/structured.ts
import { generateText, NoObjectGeneratedError, Output } from 'ai';
import { z } from 'zod';
import { modelName, pickModel } from '../model.ts';

// The schema is the output contract. The AI SDK sends it to the model as JSON Schema
// and validates the answer against it before you see `output`.
const supportRequest = z.object({
  customerName: z.string(),
  company: z.string().nullable().describe('Company name, or null if not mentioned'),
  product: z.string(),
  urgency: z.enum(['low', 'medium', 'high']),
  issues: z.array(z.string()).describe('Each distinct problem, in a few words'),
  wantsRefund: z.boolean(),
});

const email = `Hi team,
This is Dana Ortiz from Brightline Logistics. Since Monday our Route Planner
dashboard takes over a minute to load, and yesterday two drivers lost their
saved routes. We have a fleet going out at 6 a.m. tomorrow, so we need this
fixed today. We are not asking for money back, just a working product.
Thanks, Dana`;

try {
  const { output } = await generateText({
    model: pickModel(),
    output: Output.object({ schema: supportRequest }),
    instructions: 'Extract the support request from the email. Use only facts in the email.',
    prompt: `<email>\n${email}\n</email>`,
    temperature: 0,
    maxRetries: 0,
  });

  // `output` is typed from the schema: output.urgency is 'low' | 'medium' | 'high'.
  console.log('Validated object:');
  console.log(`  customer:     ${output.customerName} (${output.company ?? 'no company'})`);
  console.log(`  product:      ${output.product}`);
  console.log(`  urgency:      ${output.urgency}`);
  console.log(`  wants refund: ${output.wantsRefund}`);
  for (const issue of output.issues) console.log(`  issue:        ${issue}`);
} catch (error) {
  if (NoObjectGeneratedError.isInstance(error)) {
    // The model answered, but the answer did not parse or did not match the schema.
    console.error('The output did not match the schema. Raw text:\n', error.text);
    console.error('Reason:', error.cause instanceof Error ? error.cause.message : error.cause);
  } else {
    console.error(`Request to ${modelName} failed:`, error);
  }
  process.exit(1);
}
