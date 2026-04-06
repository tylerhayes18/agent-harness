from __future__ import annotations

import asyncio
import json
from typing import Any

from app.agents.base import AgentResult, BaseAgent
from app.core.common.logging import get_logger
from app.core.llm.models import ChatMessage, TokenUsage, ToolCall, ToolSchema

log = get_logger(__name__)


class SupervisorAgent(BaseAgent):
    """
    Multi-agent supervisor that delegates tasks to worker agents.

    The supervisor LLM decides which worker(s) to call via a special
    'delegate' tool. Workers run in parallel when multiple are selected.
    The supervisor then synthesizes worker results into a final answer.
    """

    max_rounds: int = 5
    workers: dict[str, BaseAgent] = {}

    def __init__(self, workers: dict[str, BaseAgent] | None = None, **kwargs):
        super().__init__(**kwargs)
        if workers:
            self.workers = workers

    def _build_delegate_schema(self) -> ToolSchema:
        worker_descriptions = "\n".join(
            f"- {wid}: {w.description}" for wid, w in self.workers.items()
        )
        return ToolSchema(
            name="delegate",
            description=(
                f"Delegate a task to a worker agent. Available workers:\n{worker_descriptions}"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "worker_id": {
                        "type": "string",
                        "description": "ID of the worker to delegate to",
                        "enum": list(self.workers.keys()),
                    },
                    "task": {
                        "type": "string",
                        "description": "The task/question to send to the worker",
                    },
                },
                "required": ["worker_id", "task"],
            },
        )

    async def _run_worker(self, worker_id: str, task: str) -> str:
        worker = self.workers.get(worker_id)
        if not worker:
            return f"Error: Unknown worker '{worker_id}'"
        try:
            result = await worker.run(input=task)
            return result.output
        except Exception as e:
            log.error("worker_error", worker=worker_id, error=str(e))
            return f"Worker '{worker_id}' failed: {e}"

    async def run(
        self,
        input: str,
        session_id: str = "",
        messages: list[ChatMessage] | None = None,
        config: dict[str, Any] | None = None,
    ) -> AgentResult:
        config = config or {}
        model = config.get("model", self.default_model)
        total_usage = TokenUsage()
        tool_call_records: list[dict[str, Any]] = []

        delegate_schema = self._build_delegate_schema()
        all_tool_schemas = [delegate_schema] + self.tool_registry.get_schemas()

        msgs = self._build_initial_messages(input, history=messages)
        round_num = 0

        while round_num < self.max_rounds:
            round_num += 1
            log.info("supervisor_round", agent=self.agent_id, round=round_num)

            response = await self.llm.complete(
                messages=msgs,
                model=model,
                tools=all_tool_schemas or None,
            )
            total_usage.prompt_tokens += response.usage.prompt_tokens
            total_usage.completion_tokens += response.usage.completion_tokens
            total_usage.total_tokens += response.usage.total_tokens

            if not response.has_tool_calls:
                return AgentResult(
                    output=response.content or "",
                    session_id=session_id,
                    steps=round_num,
                    tool_calls=tool_call_records,
                    usage=total_usage,
                )

            msgs.append(ChatMessage.assistant(
                content=response.content,
                tool_calls=response.tool_calls,
            ))

            # Collect delegation tasks and regular tool calls
            delegations: list[tuple[ToolCall, str, str]] = []  # (tc, worker_id, task)
            regular_calls: list[ToolCall] = []

            for tc in response.tool_calls:
                if tc.name == "delegate":
                    worker_id = tc.arguments.get("worker_id", "")
                    task = tc.arguments.get("task", "")
                    delegations.append((tc, worker_id, task))
                else:
                    regular_calls.append(tc)

            # Run delegations in parallel
            if delegations:
                tasks = [self._run_worker(wid, task) for _, wid, task in delegations]
                results = await asyncio.gather(*tasks)
                for (tc, wid, task), result in zip(delegations, results):
                    tool_call_records.append({
                        "round": round_num,
                        "tool": "delegate",
                        "worker": wid,
                        "task": task,
                        "output": result[:500],
                    })
                    msgs.append(ChatMessage.tool_result(
                        tool_call_id=tc.id,
                        content=result,
                        name="delegate",
                    ))

            # Run regular tool calls
            for tc in regular_calls:
                tool = self.tool_registry.get(tc.name)
                result = await self.tool_executor.execute(tool, tc.arguments)
                content = result.error if result.error else result.output
                msgs.append(ChatMessage.tool_result(
                    tool_call_id=tc.id,
                    content=content,
                    name=tc.name,
                ))

        return AgentResult(
            output="Supervisor reached maximum rounds without final answer.",
            session_id=session_id,
            steps=round_num,
            tool_calls=tool_call_records,
            usage=total_usage,
            error=f"Max rounds ({self.max_rounds}) reached",
        )
