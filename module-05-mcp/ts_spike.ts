// Spike: list and call the course server's tool from TypeScript over Streamable HTTP.
import { createMCPClient } from '@ai-sdk/mcp';

const url = process.env.MCP_URL ?? 'http://127.0.0.1:8765/mcp';
const client = await createMCPClient({ transport: { type: 'http', url } });
try {
  const tools = await client.tools();
  console.log('tools', Object.keys(tools));
  const result = await tools.search_course.execute!({ query: 'what is a token' }, { toolCallId: 'spike', messages: [] });
  console.log(JSON.stringify(result).slice(0, 160));
} finally {
  await client.close();
}
