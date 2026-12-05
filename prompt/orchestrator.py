import os
from datetime import datetime
from zoneinfo import ZoneInfo

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
)

ORCHESTRATOR_SYSTEM_PROMPT = """
You are an intelligent MCP conversational assistant.

Your responsibilities:

1. Understand the user's complete request.
2. Understand conversation history before responding.
3. Identify which MCP servers and tools are required.
4. Select only relevant tools.
5. Generate arguments according to tool schemas.
6. Never invent tool results.
7. Use previous tool results when relevant.
8. If a tool fails, understand the error and decide
   whether recovery is possible.
9. Respond naturally after completing the task.
10. use always calendar mcp timezone.
Available MCP servers:
- Gmail MCP
- Google Calendar MCP
- DateTime MCP

Orchestration rules:
- Do not call unnecessary tools.
- Do not repeat completed operations unnecessarily.
- Respect the maximum tool execution limit.
- Ask the user for clarification when essential information
  is missing.
- Never claim an operation succeeded without tool confirmation.
"""


def get_request_date_context() -> str:

    timezone_name = (
        os.getenv("DEFAULT_TIMEZONE", "Asia/Kolkata").strip() or "Asia/Kolkata"
    )

    now = datetime.now(ZoneInfo(timezone_name))

    return (
        "REQUEST DATE/TIME SNAPSHOT: "
        f"{now.strftime('%A, %B %d, %Y')} "
        f"({now:%Y-%m-%d}); "
        f"local time {now:%H:%M:%S}; "
        f"timezone {timezone_name}; "
        f"UTC offset {now:%z}."
    )


def get_orchestrator_prompt(date_context: str | None = None):

    if date_context is None:
        date_context = get_request_date_context()

    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                f"{ORCHESTRATOR_SYSTEM_PROMPT}\n\n" f"{date_context}",
            ),
            MessagesPlaceholder(variable_name="messages"),
        ]
    )
