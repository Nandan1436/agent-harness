import sys
sys.stdout.reconfigure(encoding="utf-8")

from openai import OpenAI, APIConnectionError, APIStatusError
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pathlib import Path
import asyncio
import json

SERVER = Path(__file__).parent / "mcp_server.py"
MODEL = "qwen3:1.7b"
CONTEXT_LIMIT = 4096
MAX_MESSAGES = 11
MAX_STEPS = 10

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
messages = [
    {"role": "system", "content": "You are a helpful assistant. Keep answers short."}
]


def to_openai_schema(tool) -> dict:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.input_schema,
        },
    }


def trim(messages):
    system, rest = messages[:1], messages[1:]
    rest = rest[-MAX_MESSAGES:]
    while rest and rest[0]["role"] != "user":
        rest = rest[1:]
    return system + rest


async def chat(user_message: str, session: ClientSession, schemas: list):
    messages.append({"role": "user", "content": user_message})

    for step in range(MAX_STEPS):
        response = client.chat.completions.create(
            model=MODEL,
            messages=trim(messages),
            tools=schemas,
            reasoning_effort="none",
        )

        reply = response.choices[0].message
        if not reply.tool_calls:
            messages.append({"role": "assistant", "content": reply.content})
            return reply.content, response.usage

        messages.append(reply.model_dump(exclude_none=True))
        for call in reply.tool_calls:
            args = json.loads(call.function.arguments or "{}")
            print(f" [tool] {call.function.name}({args})")
            result = await session.call_tool(call.function.name, args)
            text = "\n".join(c.text for c in result.content if c.type == "text")
            if result.is_error:
                text = f"error: {text}"
            messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": text}
            )

    answer = "I stopped because this took too many steps."
    messages.append({"role": "assistant", "content": answer})
    return answer, response.usage


async def main():
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER)])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            schemas = [to_openai_schema(t) for t in tools]
            print("MCP tools:", ", ".join(t.name for t in tools))

            print("Type a message, or press Ctrl+c to quit")
            while True:
                try:
                    question = input("\nYou: ").strip()
                except (KeyboardInterrupt, EOFError):
                    print("\nBye!")
                    return
                if not question:
                    continue
                try:
                    reply, usage = await chat(question, session, schemas)
                except APIConnectionError:
                    print("Can't reach Ollama. Is it running?")
                    continue
                except APIStatusError as error:
                    print("Ollama returned an error:", error)
                    continue

                print("\nAI:", reply)
                if usage:
                    print(f"[{usage.total_tokens} of {CONTEXT_LIMIT} tokens used]")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, EOFError):
        print("\nBye!")
