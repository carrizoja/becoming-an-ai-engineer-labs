"""Use every primitive the course server offers: a tool, resources, and a prompt.

The server is `module-05-mcp/course_server.py`. Each primitive has a different owner:
- the tool `search_course` is called by the model, when it decides to;
- the resources `lesson://index` and `lesson://{slug}` are read by the application;
- the prompt `cite_sources` is picked by the user, as a ready-made instruction.

The script starts the server over stdio, lists each primitive, uses it once, and passes the
tool's result into the prompt. It ends by printing how to open the same server in MCP Inspector.

Run from the repository root (needs Ollama for the server's embeddings, about 10 s to start):
    uv run module-05-mcp/02-building-a-server/building_a_server.py

Other inputs:
    QUERY="what is few-shot prompting" LESSON=few-shot-prompting uv run module-05-mcp/02-building-a-server/building_a_server.py
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

QUERY = os.getenv("QUERY", "what is a token")
LESSON = os.getenv("LESSON", "tokens-and-context-windows")
SERVER = Path(__file__).resolve().parents[1] / "course_server.py"
INSPECTOR = "npx -y @modelcontextprotocol/inspector@2.18.0"
PREVIEW = 400
# A numbered source header, "[2] (Lesson > Heading)"; chunk text can start a line with "[" too.
SOURCE_HEADER = re.compile(r"^\[\d+\] \(.*$", re.MULTILINE)


def indent(text: str, prefix: str = "   ") -> str:
    return prefix + text.replace("\n", "\n" + prefix)


def shorten(text: str) -> str:
    return text if len(text) <= PREVIEW else text[:PREVIEW] + f"... ({len(text)} characters)"


async def walkthrough(session: ClientSession, query: str = QUERY, lesson: str = LESSON) -> None:
    print("1. Tools: the model calls them")
    for tool in (await session.list_tools()).tools:
        print(f"   {tool.name}: {tool.description}")
        print(f"   input schema: {json.dumps(tool.inputSchema)}")
        print(f"   output schema: {json.dumps(tool.outputSchema)}")
    result = await session.call_tool("search_course", {"query": query})
    sources = result.content[0].text
    headers = SOURCE_HEADER.findall(sources)
    print(f'   search_course("{query}") returned {len(headers)} sources:')
    print(indent("\n".join(headers), "     "))
    print()

    print("2. Resources: the application reads them")
    for resource in (await session.list_resources()).resources:
        print(f"   resource: {resource.uri} ({resource.mimeType}) {resource.description}")
    for template in (await session.list_resource_templates()).resourceTemplates:
        print(f"   template: {template.uriTemplate} ({template.mimeType}) {template.description}")
    index = (await session.read_resource("lesson://index")).contents[0].text
    print(f"   lesson://index lists {len(index.splitlines())} lessons:")
    print(indent(index, "     "))
    text = (await session.read_resource(f"lesson://{lesson}")).contents[0].text
    print(f"   lesson://{lesson} ({len(text)} characters):")
    print(indent(shorten(text), "     "))
    print()

    print("3. Prompts: the user picks them")
    for prompt in (await session.list_prompts()).prompts:
        arguments = ", ".join(f"{a.name}{'' if a.required else '?'}" for a in prompt.arguments or [])
        print(f"   {prompt.name}({arguments}): {prompt.description}")
    prompt = await session.get_prompt("cite_sources", {"question": query, "sources": sources})
    for message in prompt.messages:
        print(f"   cite_sources with the tool's result -> one {message.role} message ({len(message.content.text)} characters), ending:")
        print(indent(message.content.text[-260:], "     "))
    print()


async def main() -> int:
    # The server logs each request at INFO on stderr; keep warnings and errors only.
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER)],
        env={**os.environ, "LOG_LEVEL": "WARNING"},
    )
    started = time.perf_counter()
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            print(f"Server started and initialized in {time.perf_counter() - started:.1f} s\n")
            await walkthrough(session)

    print("4. Open the same server in MCP Inspector (from the repository root)")
    print(f"   browser UI: {INSPECTOR} -e LOG_LEVEL=WARNING uv run module-05-mcp/course_server.py")
    print(f"   terminal:   {INSPECTOR} --cli -e LOG_LEVEL=WARNING uv run module-05-mcp/course_server.py --method tools/list")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
