import sys
sys.stdout.reconfigure(encoding="utf-8")

from openai import OpenAI,APIConnectionError,APIStatusError

MODEL = "qwen3:1.7b"
CONTEXT_LIMIT = 4096
MAX_MESSAGES = 11

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
messages = [
    {"role": "system", "content": "You are a helpful assistant. Keep answers short."}
]


def trim(messages):
    system, rest = messages[:1], messages[1:]
    return system + rest[-MAX_MESSAGES:]


def chat(user_message: str):
    messages.append({"role": "user", "content": user_message})

    try: 
        response = client.chat.completions.create(
            model = MODEL,
            messages = trim(messages),
            reasoning_effort = "none"
        )
    except Exception:
        messages.pop()
        raise

    reply = response.choices[0].message.content or ""
    messages.append({"role": "assistant", "content": reply})
    return reply, response.usage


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