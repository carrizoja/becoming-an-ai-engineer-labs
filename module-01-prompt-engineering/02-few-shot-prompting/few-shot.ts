// Few-shot prompting: classify support tickets zero-shot, then with examples.
//
// Run (Ollama, free):     node module-01-prompt-engineering/02-few-shot-prompting/few-shot.ts
// Run (hosted, own key):  MODEL=openai:gpt-4.1-mini node --env-file=.env module-01-prompt-engineering/02-few-shot-prompting/few-shot.ts
import { generateText, type ModelMessage } from 'ai';
import { modelName, pickModel } from '../model.ts';

const labels = ['billing', 'bug', 'feature_request', 'other'];

// The prose names the categories, but leaves the exact spelling and the edge cases open.
const instructions = 'Classify the support ticket as billing, bug, feature request, or other.';

// Examples cover each label, one ambiguous case, and the exact output format: a bare label.
const examples: Array<[string, string]> = [
  ['I was charged twice for my March invoice.', 'billing'],
  ['The export button does nothing when I click it.', 'bug'],
  ['Could you add a dark mode to the dashboard?', 'feature_request'],
  ['The app crashes when I try to update my credit card.', 'bug'],
  ['Do you offer discounts for nonprofits?', 'other'],
];

const tickets: Array<[string, string]> = [
  ['My subscription renewed even though I cancelled it last week.', 'billing'],
  ['Search results never load on the mobile app.', 'bug'],
  ['Please let us schedule reports to be sent every Monday.', 'feature_request'],
  ['Do you have a partner program for agencies?', 'other'],
  ['After the last update, the invoice PDF shows the wrong total.', 'bug'],
  ['It would be great to export charts as SVG.', 'feature_request'],
];

const zeroShot = (ticket: string): ModelMessage[] => [{ role: 'user', content: ticket }];

// Each example becomes a user turn followed by the assistant turn we want to see.
const fewShot = (ticket: string): ModelMessage[] => [
  ...examples.flatMap(([example, label]): ModelMessage[] => [
    { role: 'user', content: example },
    { role: 'assistant', content: label },
  ]),
  { role: 'user', content: ticket },
];

async function run(name: string, build: (ticket: string) => ModelMessage[]) {
  const model = pickModel();
  let correct = 0;
  let wellFormed = 0;
  console.log(`--- ${name} ---`);
  for (const [ticket, expected] of tickets) {
    const { text } = await generateText({
      model,
      instructions,
      messages: build(ticket),
      temperature: 0,
      maxRetries: 0,
    });
    const answer = text.trim();
    if (answer === expected) correct++;
    if (labels.includes(answer)) wellFormed++;
    const mark = answer === expected ? 'ok ' : 'BAD';
    console.log(`${mark} expected=${expected.padEnd(16)} got=${JSON.stringify(answer.slice(0, 40))}`);
  }
  console.log(`exact label: ${correct}/${tickets.length}   valid format: ${wellFormed}/${tickets.length}\n`);
}

try {
  await run('Zero-shot', zeroShot);
  await run('Few-shot', fewShot);
} catch (error) {
  console.error(`Request to ${modelName} failed:`, error);
  process.exit(1);
}
