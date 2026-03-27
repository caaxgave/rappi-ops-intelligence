"""LLM orchestration and tool definitions for the Rappi Ops Intelligence bot."""

from __future__ import annotations

import os
import json
from typing import Any

from openai import OpenAI

from src.bot.memory import ConversationMemory
from src.bot.prompts import SYSTEM_PROMPT
from src.insights.analyzer import compute_metrics, detect_anomalies
from src.insights.reporter import generate_executive_report
from src.utils.data_loader import load_all_raw_csvs, preprocess_dataframe


# ---------------------------------------------------------------------------
# Tool definitions (OpenAI function-calling schema)
# ---------------------------------------------------------------------------

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "load_data",
            "description": (
                "Load all CSV datasets from data/raw/ and return a summary of "
                "available tables and their columns."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_metrics",
            "description": (
                "Compute KPIs and detect anomalies for a specific dataset. "
                "Returns a JSON summary of metrics and flagged anomalies."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "dataset_name": {
                        "type": "string",
                        "description": "Name of the dataset (CSV file stem) to analyse.",
                    },
                    "metric_columns": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of numeric column names to compute metrics for.",
                    },
                },
                "required": ["dataset_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_report",
            "description": (
                "Generate a markdown executive report for a specific dataset, "
                "including KPIs, anomalies and recommendations."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "dataset_name": {
                        "type": "string",
                        "description": "Name of the dataset to include in the report.",
                    },
                },
                "required": ["dataset_name"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Tool execution
# ---------------------------------------------------------------------------

def _execute_tool(name: str, arguments: dict[str, Any]) -> str:
    """Dispatch a tool call and return its result as a JSON string.

    Args:
        name: Tool name as declared in ``TOOLS``.
        arguments: Parsed JSON arguments from the LLM.

    Returns:
        JSON-serialisable string with the tool result.
    """
    datasets = load_all_raw_csvs()
    datasets = {k: preprocess_dataframe(v) for k, v in datasets.items()}

    if name == "load_data":
        summary = {
            k: {"rows": len(df), "columns": list(df.columns)}
            for k, df in datasets.items()
        }
        return json.dumps(summary, ensure_ascii=False)

    if name == "analyze_metrics":
        dataset_name: str = arguments["dataset_name"]
        metric_columns: list[str] | None = arguments.get("metric_columns")
        if dataset_name not in datasets:
            return json.dumps({"error": f"Dataset '{dataset_name}' not found."})
        df = datasets[dataset_name]
        metrics = compute_metrics(df, columns=metric_columns)
        anomalies = detect_anomalies(df, columns=metric_columns)
        return json.dumps(
            {"metrics": metrics, "anomalies": anomalies}, ensure_ascii=False, default=str
        )

    if name == "generate_report":
        dataset_name = arguments["dataset_name"]
        if dataset_name not in datasets:
            return json.dumps({"error": f"Dataset '{dataset_name}' not found."})
        df = datasets[dataset_name]
        report = generate_executive_report(df, dataset_name=dataset_name)
        return json.dumps({"report": report}, ensure_ascii=False)

    return json.dumps({"error": f"Unknown tool: {name}"})


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class OpsAgent:
    """Orchestrates the LLM conversation with tool-use capabilities.

    The agent maintains a flat list of message dicts so that both plain
    assistant messages and tool-call/tool-result messages can be stored in a
    format that is directly compatible with the OpenAI Chat Completions API.

    Args:
        api_key: OpenAI API key. Defaults to the ``OPENAI_API_KEY`` env var.
        model: OpenAI model identifier (default ``"gpt-4o-mini"``).
        max_messages: Maximum total messages to retain in the raw history.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4o-mini",
        max_messages: int = 50,
    ) -> None:
        self.client = OpenAI(api_key=api_key or os.environ["OPENAI_API_KEY"])
        self.model = model
        self.max_messages = max_messages
        # Raw list of dicts passed directly to the API
        self._history: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]
        # High-level memory object (used for external inspection / display)
        self.memory = ConversationMemory(max_messages=max_messages)
        self.memory.add_message("system", SYSTEM_PROMPT)

    def _trim_history(self) -> None:
        """Keep history within ``max_messages``, always preserving the system prompt."""
        if self.max_messages > 0 and len(self._history) > self.max_messages:
            system = self._history[0]
            self._history = [system] + self._history[-(self.max_messages - 1):]

    def chat(self, user_input: str) -> str:
        """Send a user message and return the assistant's reply.

        Handles multi-turn tool calls automatically.

        Args:
            user_input: The user's message.

        Returns:
            The assistant's final text response.
        """
        self._history.append({"role": "user", "content": user_input})
        self.memory.add_user_message(user_input)
        self._trim_history()

        while True:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=self._history,  # type: ignore[arg-type]
                tools=TOOLS,
                tool_choice="auto",
            )

            message = response.choices[0].message

            if message.tool_calls:
                # Record the assistant's tool-call turn in history
                assistant_entry: dict[str, Any] = {
                    "role": "assistant",
                    "content": message.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in message.tool_calls
                    ],
                }
                self._history.append(assistant_entry)

                # Execute each tool and record results
                for tool_call in message.tool_calls:
                    args = json.loads(tool_call.function.arguments)
                    result = _execute_tool(tool_call.function.name, args)
                    self._history.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": result,
                        }
                    )

                self._trim_history()
                continue

            reply = message.content or ""
            self._history.append({"role": "assistant", "content": reply})
            self.memory.add_assistant_message(reply)
            self._trim_history()
            return reply

    def reset(self) -> None:
        """Clear conversation history (keeping the system prompt)."""
        self._history = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.memory.clear()
        self.memory.add_message("system", SYSTEM_PROMPT)
