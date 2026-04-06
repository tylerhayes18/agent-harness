from __future__ import annotations

from typing import Any

from app.agents.base import AgentResult, BaseAgent
from app.core.common.errors import AgentMaxStepsError
from app.core.common.logging import get_logger
from app.core.llm.models import ChatMessage, TokenUsage

log = get_logger(__name__)


class ReActAgent(BaseAgent):
    """
    ReAct (Reasoning + Acting) agent.

    Implements a think-act-observe loop:
    1. Send messages + tool schemas to LLM
    2. If LLM returns tool calls, execute them
    3. Append tool results to messages
    4. Repeat until LLM returns text-only response or max steps reached
    """

    max_steps: int = 10

    async def run(
        self,
        input: str,
        session_id: str = "",
        messages: list[ChatMessage] | None = None,
        config: dict[str, Any] | None = None,
    ) -> AgentResult:
        config = config or {}
        model = config.get("model", self.default_model)
        temperature = config.get("temperature", 0.7)
        max_steps = config.get("max_steps", self.max_steps)

        messages = self._build_initial_messages(input, history=messages)
        tool_schemas = self.tool_registry.get_schemas() or None
        total_usage = TokenUsage()
        tool_call_records: list[dict[str, Any]] = []
        step = 0

        while step < max_steps:
            step += 1
            log.info("react_step", agent=self.agent_id, step=step)

            response = await self.llm.complete(
                messages=messages,
                model=model,
                tools=tool_schemas,
                temperature=temperature,
            )

            # Accumulate token usage
            total_usage.prompt_tokens += response.usage.prompt_tokens
            total_usage.completion_tokens += response.usage.completion_tokens
            total_usage.total_tokens += response.usage.total_tokens

            if not response.has_tool_calls:
                # LLM returned a final text response
                return AgentResult(
                    output=response.content or "",
                    session_id=session_id,
                    steps=step,
                    tool_calls=tool_call_records,
                    usage=total_usage,
                )

            # Add assistant message with tool calls
            messages.append(
                ChatMessage.assistant(
                    content=response.content,
                    tool_calls=response.tool_calls,
                )
            )

            # Execute each tool call
            for tc in response.tool_calls:
                log.info("tool_call", agent=self.agent_id, tool=tc.name, step=step)
                tool = self.tool_registry.get(tc.name)
                result = await self.tool_executor.execute(tool, tc.arguments)

                tool_call_records.append({
                    "step": step,
                    "tool": tc.name,
                    "arguments": tc.arguments,
                    "output": result.output[:500] if result.output else None,
                    "error": result.error,
                    "duration_ms": round(result.duration_ms, 1),
                })

                # Add tool result to messages
                content = result.error if result.error else result.output
                messages.append(
                    ChatMessage.tool_result(
                        tool_call_id=tc.id,
                        content=content,
                        name=tc.name,
                    )
                )

        # Hit max steps — return last available content
        log.warning("react_max_steps", agent=self.agent_id, max_steps=max_steps)
        return AgentResult(
            output=response.content or "I reached the maximum number of reasoning steps.",
            session_id=session_id,
            steps=step,
            tool_calls=tool_call_records,
            usage=total_usage,
            error=f"Max steps ({max_steps}) reached",
        )
