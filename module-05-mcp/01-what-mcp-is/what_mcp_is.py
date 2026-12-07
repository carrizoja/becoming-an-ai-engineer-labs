"""Talk to an MCP server with the protocol's own client, and read the messages it exchanges.

The script starts the course server as a subprocess over stdio, then:
1. runs the handshake and prints the negotiated protocol version and the server's capabilities;
2. lists the server's tools with the JSON Schema a model would see;
3. calls `search_course` once and prints the result;
4. prints the JSON-RPC request and response for that call, exactly as they crossed the pipe.

Run from the repository root (needs Ollama for the server's embeddings, about 10 s to start):
    uv run module-05-mcp/01-what-mcp-is/what_mcp_is.py

Ask something else:
    QUERY="what is few-shot prompting" uv run module-05-mcp/01-what-mcp-is/what_mcp_is.py
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anyio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.message import SessionMessage

QUERY = os.getenv("QUERY", "what is a token")
SERVER = Path(__file__).resolve().parents[1] / "course_server.py"
PREVIEW = 300
SOURCE_HEADER = re.compile(r"^\[\d+\] \(", re.MULTILINE)


@dataclass
class MessageLog:
    """Every JSON-RPC message seen while `recording` is on, with its direction."""

    recording: bool = False
    messages: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    def record(self, direction: str, message: SessionMessage) -> None:
        if self.recording:
            self.messages.append((direction, message.message.model_dump(by_alias=True, mode="json", exclude_none=True)))


@asynccontextmanager
async def tapped(read_stream, write_stream, log: MessageLog):
    """Sit between the session and the transport and copy each message into the log."""
    to_session, session_reads = anyio.create_memory_object_stream[SessionMessage | Exception](0)
    session_writes, from_session = anyio.create_memory_object_stream[SessionMessage](0)

    async def client_to_server():
        async for message in from_session:
            log.record("client -> server", message)
            await write_stream.send(message)

    async def server_to_client():
        async with to_session:
            async for message in read_stream:
                if isinstance(message, SessionMessage):
                    log.record("server -> client", message)
                await to_session.send(message)

    async with anyio.create_task_group() as group:
        group.start_soon(client_to_server)
        group.start_soon(server_to_client)
        yield session_reads, session_writes
        group.cancel_scope.cancel()


def preview(message: dict[str, Any]) -> str:
    """Shorten long text fields so the message structure stays readable."""
    def shorten(value):
        if isinstance(value, dict):
            return {key: shorten(item) for key, item in value.items()}
        if isinstance(value, list):
            return [shorten(item) for item in value]
        if isinstance(value, str) and len(value) > PREVIEW:
            return value[:PREVIEW] + f"... ({len(value)} characters)"
        return value

    return json.dumps(shorten(message), indent=2, ensure_ascii=False)


async def main() -> int:
    # The server logs each request at INFO on stderr; keep warnings and errors only.
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER)],
        env={**os.environ, "LOG_LEVEL": "WARNING"},
    )
    log = MessageLog()
    started = time.perf_counter()
    async with stdio_client(params) as (read_stream, write_stream):
        async with tapped(read_stream, write_stream, log) as (session_reads, session_writes):
            async with ClientSession(session_reads, session_writes) as session:
                init = await session.initialize()
                print(f"Server started and initialized in {time.perf_counter() - started:.1f} s\n")

                print("1. Handshake")
                print(f"   protocol version: {init.protocolVersion}")
                print(f"   server: {init.serverInfo.name} {init.serverInfo.version}")
                capabilities = init.capabilities.model_dump(exclude_none=True)
                print(f"   capabilities: {json.dumps(capabilities)}\n")

                print("2. Tools (what a model is shown)")
                for tool in (await session.list_tools()).tools:
                    print(f"   name: {tool.name}")
                    print(f"   description: {tool.description}")
                    print("   input schema:")
                    print("   " + json.dumps(tool.inputSchema, indent=2).replace("\n", "\n   "))
                print()

                log.recording = True
                result = await session.call_tool("search_course", {"query": QUERY})
                log.recording = False

                print(f'3. call_tool("search_course", {{"query": "{QUERY}"}})')
                print(f"   isError: {result.isError}")
                print(f"   content blocks: {[block.type for block in result.content]}")
                text = result.content[0].text
                first_source = text.split("\n\n[2]")[0]
                print(f"   sources returned: {len(SOURCE_HEADER.findall(text))}")
                print("   first source:")
                print("   " + first_source.replace("\n", "\n   ") + "\n")

    print(f"4. JSON-RPC messages for that call ({len(log.messages)})")
    for direction, message in log.messages:
        print(f"--- {direction}")
        print(preview(message))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
