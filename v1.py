import sys
sys.stdout.reconfigure(encoding="utf-8")

from openai import OpenAI,APIConnectionError,APIStatusError
from pathlib import Path
import json

WORKSPACE = Path(__file__).parent / "workspace"
MODEL = "qwen3:1.7b"
CONTEXT_LIMIT = 4096
MAX_MESSAGES = 11

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
messages = [
    {"role": "system", "content": "You are a helpful assistant. Keep answers short."}
]


def list_files() -> str:
    return "\n".join(p.name for p in WORKSPACE.iterdir()) or "(empty)"


def read_file(filename: str) -> str:
    path = WORKSPACE / filename
    if not path.is_file():
        return f"error: no file named {filename}"
    return path.read_text(encoding="utf-8")

TOOLS = {"list_files": list_files, "read_file": read_file}


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function":{
            "name": "list_files",
            "description": "List the files in the user's workspace folder.",
            "parameters": {"type": "object", "properties":{}}
        },
    },
    {
        "type": "function",
        "function":{
            "name": "read_file",
            "description": "Read one file from the user's workspace folder.",
            "parameters": {
                "type": "object",
                "properties": {"filename": {"type": "string"}},
                "required": ["filename"]
            },
        },
    },
]


def trim(messages):
    system, rest = messages[:1], messages[1:]
    rest = rest[-MAX_MESSAGES:]
    while rest and rest[0]["role"] != "user":
        rest = rest[1:]
    return system + rest


def chat(user_message: str):
    messages.append({"role": "user", "content": user_message})

    try: 
        response = client.chat.completions.create(
            model = MODEL,
            messages = trim(messages),
            tools= TOOL_SCHEMAS,
            reasoning_effort = "none"
        )
    except Exception:
        messages.pop()
        raise

    reply = response.choices[0].message
    if not reply.tool_calls:
        messages.append({"role": "assistant", "content": reply.content})
        return reply.content, response.usage

    messages.append(reply.model_dump(exclude_none=True))
    for call in reply.tool_calls:
        args = json.loads(call.function.arguments or "{}")
        print(f" [tool] {call.function.name}({args})")
        result = TOOLS[call.function.name](**args)
        messages.append(
            {"role": "tool", "tool_call_id": call.id, "content": result}
        )    

    final = client.chat.completions.create(
        model= MODEL,
        messages= trim(messages),
        reasoning_effort = "none"
    )

    answer = final.choices[0].message.content
    messages.append({"role": "assistant", "content": answer})
    return answer, final.usage



def main():

    print("Type a message, or press Ctrl+c to quit")

    while True:
        question = input("\nYou: ").strip()
        if not question:
            continue
        try:
            reply, usage = chat(question)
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
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nBye!")