from __future__ import annotations

from typing import Any, Callable, Awaitable

from app.agents.base import AgentResult, AgentState, BaseAgent
from app.core.common.errors import AgentError
from app.core.common.logging import get_logger
from app.core.llm.models import ChatMessage, TokenUsage

log = get_logger(__name__)

# Node function: takes state, returns updated state
NodeFn = Callable[[AgentState, "GraphAgent"], Awaitable[AgentState]]

# Router function: takes state, returns next node name
RouterFn = Callable[[AgentState], str]

END = "__end__"


class GraphAgent(BaseAgent):
    """
    Agent with explicit node/edge workflow graph.
    Lightweight alternative to LangGraph's StateGraph.

    Usage:
        agent = GraphAgent(llm=llm)
        agent.add_node("greet", greet_fn)
        agent.add_node("process", process_fn)
        agent.add_edge("greet", "process")
        agent.add_edge("process", END)
        agent.set_entry("greet")
    """

    max_steps: int = 20

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._nodes: dict[str, NodeFn] = {}
        self._edges: dict[str, str] = {}
        self._conditional_edges: dict[str, RouterFn] = {}
        self._entry: str = ""

    def add_node(self, name: str, fn: NodeFn) -> None:
        self._nodes[name] = fn

    def add_edge(self, from_node: str, to_node: str) -> None:
        self._edges[from_node] = to_node

    def add_conditional_edge(self, from_node: str, router: RouterFn) -> None:
        self._conditional_edges[from_node] = router

    def set_entry(self, node: str) -> None:
        self._entry = node

    async def run(
        self,
        input: str,
        session_id: str = "",
        messages: list[ChatMessage] | None = None,
        config: dict[str, Any] | None = None,
    ) -> AgentResult:
        if not self._entry:
            raise AgentError("No entry node set")

        state = AgentState(
            messages=self._build_initial_messages(input, history=messages),
            metadata={"config": config or {}, "session_id": session_id},
        )

        current = self._entry
        steps = 0

        while current != END and steps < self.max_steps:
            steps += 1
            if current not in self._nodes:
                raise AgentError(f"Unknown node: {current}")

            log.info("graph_step", agent=self.agent_id, node=current, step=steps)
            state = await self._nodes[current](state, self)
            state.step_count = steps

            # Determine next node
            if current in self._conditional_edges:
                current = self._conditional_edges[current](state)
            elif current in self._edges:
                current = self._edges[current]
            else:
                break  # No outgoing edge — done

        # Extract final output from last assistant message
        output = ""
        for msg in reversed(state.messages):
            if msg.role == "assistant" and msg.content:
                output = msg.content
                break

        return AgentResult(
            output=output,
            session_id=session_id,
            steps=steps,
        )
