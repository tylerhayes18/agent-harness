"""CLI for local testing of agents."""
from __future__ import annotations

import asyncio

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

app = typer.Typer(name="agent-harness", help="AI Agent Harness CLI")
console = Console()


def _get_deps():
    """Lazy-load dependencies to avoid import overhead for --help."""
    from app.config import settings
    from app.core.llm.litellm_provider import LiteLLMProvider
    from app.core.tools.registry import ToolRegistry
    from app.core.tools.executor import ToolExecutor
    from app.core.tools.builtin.web_search import web_search
    from app.agents.registry import AgentRegistry

    # Trigger agent auto-registration
    import app.agents.examples  # noqa: F401

    llm = LiteLLMProvider(
        default_model=settings.default_model,
        api_base=settings.local_api_base if "ollama" in settings.default_model else None,
    )
    tool_registry = ToolRegistry()
    tool_registry.register(web_search)
    tool_executor = ToolExecutor()

    return llm, tool_registry, tool_executor, AgentRegistry.get_instance()


@app.command()
def run(
    agent_id: str = typer.Argument("chatbot", help="Agent ID to run"),
    input: str = typer.Argument(..., help="Input message for the agent"),
    model: str = typer.Option("", help="Override model (e.g. 'anthropic/claude-sonnet-4-20250514')"),
):
    """Run an agent with a single input."""
    llm, tool_registry, tool_executor, registry = _get_deps()

    if not registry.has(agent_id):
        console.print(f"[red]Agent '{agent_id}' not found[/red]")
        raise typer.Exit(1)

    agent_cls = registry.get(agent_id)
    agent = agent_cls(llm=llm, tool_registry=tool_registry, tool_executor=tool_executor)

    config = {}
    if model:
        config["model"] = model

    result = asyncio.run(agent.run(input=input, config=config))

    console.print(Panel(result.output, title=f"[bold]{agent_id}[/bold]", border_style="green"))
    console.print(f"[dim]Steps: {result.steps} | Tokens: {result.usage.total_tokens}[/dim]")

    if result.tool_calls:
        table = Table(title="Tool Calls", show_lines=True)
        table.add_column("Tool", style="cyan")
        table.add_column("Duration", style="yellow")
        for tc in result.tool_calls:
            table.add_row(tc.get("tool", "?"), f"{tc.get('duration_ms', 0):.0f}ms")
        console.print(table)


@app.command()
def chat(
    agent_id: str = typer.Argument("chatbot", help="Agent ID to chat with"),
    model: str = typer.Option("", help="Override model"),
):
    """Start an interactive chat session with an agent."""
    llm, tool_registry, tool_executor, registry = _get_deps()

    if not registry.has(agent_id):
        console.print(f"[red]Agent '{agent_id}' not found[/red]")
        raise typer.Exit(1)

    agent_cls = registry.get(agent_id)
    agent = agent_cls(llm=llm, tool_registry=tool_registry, tool_executor=tool_executor)

    config = {}
    if model:
        config["model"] = model

    console.print(f"[bold green]Chat with {agent_id}[/bold green] (type 'quit' to exit)\n")
    history = []

    while True:
        try:
            user_input = console.input("[bold blue]You:[/bold blue] ")
        except (EOFError, KeyboardInterrupt):
            break

        if user_input.strip().lower() in ("quit", "exit", "q"):
            break

        result = asyncio.run(agent.run(input=user_input, messages=history, config=config))
        console.print(f"\n[bold green]{agent_id}:[/bold green] {result.output}\n")

        from app.core.llm.models import ChatMessage
        history.append(ChatMessage.user(user_input))
        history.append(ChatMessage.assistant(result.output))


@app.command()
def agents():
    """List all registered agents."""
    _, _, _, registry = _get_deps()

    table = Table(title="Registered Agents")
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Description", style="white")
    table.add_column("Model", style="yellow")

    for info in registry.list_agents():
        table.add_row(info.agent_id, info.description, info.default_model or "(default)")

    console.print(table)


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", help="Host to bind to"),
    port: int = typer.Option(8000, help="Port to listen on"),
    reload: bool = typer.Option(False, help="Enable auto-reload"),
):
    """Start the FastAPI server."""
    import uvicorn
    uvicorn.run("app.main:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    app()
