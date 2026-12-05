import asyncio

from dotenv import load_dotenv

load_dotenv()

from agent.graph import MCPAgent

from config.limits import (
    GRAPH_RECURSION_LIMIT,
    MAX_HISTORY_ASSISTANT_CHARS,
    MAX_HISTORY_MESSAGES,
)

from prompt.orchestrator import get_request_date_context


def extract_assistant_text(message) -> str:
    """
    Extract only user-visible text from an AIMessage.

    Responses API messages may contain:
    - reasoning blocks
    - text blocks
    - other structured content

    Never display encrypted reasoning content.
    """

    content = getattr(message, "content", None)

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):

        text_parts = []

        for block in content:

            if isinstance(block, str):
                text_parts.append(block)
                continue

            if not isinstance(block, dict):
                continue

            if block.get("type") == "text":

                text = block.get("text")

                if isinstance(text, str) and text.strip():
                    text_parts.append(text)

        return "\n".join(text_parts).strip()

    return ""


def compact_conversation(messages: list) -> list[dict[str, str]]:
    """
    Keep recent user and assistant text.

    Exclude:
    - Tool messages
    - Reasoning blocks
    - Tool calls
    - Non-text assistant content
    """

    history = []

    for message in messages:

        if isinstance(message, dict):

            role = message.get("role")
            content = message.get("content")
            tool_calls = message.get("tool_calls", [])

        else:

            role = {
                "human": "user",
                "ai": "assistant",
            }.get(getattr(message, "type", None))

            content = extract_assistant_text(message)

            tool_calls = getattr(message, "tool_calls", [])

        if role not in {"user", "assistant"}:
            continue

        if not content or tool_calls:
            continue

        if not isinstance(content, str):
            continue

        if role == "assistant":

            if len(content) > MAX_HISTORY_ASSISTANT_CHARS:

                suffix = "\n[Earlier reply shortened.]"

                content = content[: MAX_HISTORY_ASSISTANT_CHARS - len(suffix)] + suffix

        history.append(
            {
                "role": role,
                "content": content,
            }
        )

    return history[-MAX_HISTORY_MESSAGES:]


async def main():

    agent = MCPAgent()

    graph = await agent.build()

    print("\n" + "=" * 50)
    print("           MCP CLIENT STARTED")
    print("=" * 50)

    conversation = []

    while True:

        try:

            user_input = input("\nYou: ").strip()

            if user_input.lower() in {"exit", "quit"}:

                print("\nExiting MCP Client...")
                break

            if not user_input:
                continue

            previous_conversation = conversation.copy()

            conversation.append(
                {
                    "role": "user",
                    "content": user_input,
                }
            )

            initial_state = {
                "messages": conversation,
                "request_date_context": (get_request_date_context()),
                "tool_calls_used": 0,
                "reasoning_cycles": 0,
                "limit_reached": False,
            }

            try:

                result = await graph.ainvoke(
                    initial_state,
                    config={
                        "recursion_limit": GRAPH_RECURSION_LIMIT,
                    },
                )

                messages = result.get("messages", [])

                if not messages:
                    raise RuntimeError("Agent returned no messages.")

                response = messages[-1]

                conversation = compact_conversation(messages)

                answer = extract_assistant_text(response)

                print("\nAssistant:")

                if answer:
                    print(answer)

                else:
                    print("I couldn't generate a user-visible response.")

                if result.get("limit_reached", False):

                    print("\n[Execution stopped at the configured limit.]")

            except Exception as error:

                conversation = previous_conversation

                print(f"\nExecution Error: {error}")

        except KeyboardInterrupt:

            print("\n\nExiting MCP Client...")
            break

        except EOFError:

            print("\n\nInput closed. Exiting MCP Client...")
            break


if __name__ == "__main__":

    try:
        asyncio.run(main())

    except KeyboardInterrupt:
        print("\nMCP Client stopped.")
