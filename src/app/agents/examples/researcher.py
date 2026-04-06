from app.agents.react import ReActAgent
from app.agents.registry import register_agent
from app.agents.supervisor import SupervisorAgent


class SearchResearcher(ReActAgent):
    """Worker agent that searches the web for information."""
    agent_id = "search-researcher"
    description = "Searches the web and extracts relevant information"
    system_prompt = (
        "You are a research assistant. Use the web_search tool to find information. "
        "Be thorough — search multiple queries if needed. "
        "Summarize your findings clearly with sources."
    )
    max_steps = 8


class AnalysisResearcher(ReActAgent):
    """Worker agent that analyzes and synthesizes information."""
    agent_id = "analysis-researcher"
    description = "Analyzes information and provides structured insights"
    system_prompt = (
        "You are an analysis assistant. When given information or a task, "
        "provide structured analysis with clear sections, key findings, "
        "and actionable conclusions."
    )
    max_steps = 5


@register_agent
class ResearchSupervisor(SupervisorAgent):
    """Multi-agent research system with supervisor orchestrating search + analysis workers."""
    agent_id = "researcher"
    description = "Multi-agent research system that searches, analyzes, and synthesizes findings"
    system_prompt = (
        "You are a research supervisor coordinating a team of research workers. "
        "You have access to:\n"
        "- search-researcher: Can search the web for current information\n"
        "- analysis-researcher: Can analyze and synthesize information\n\n"
        "For complex research tasks:\n"
        "1. Delegate search tasks to search-researcher\n"
        "2. Delegate analysis to analysis-researcher\n"
        "3. Synthesize all findings into a comprehensive final report\n\n"
        "You can delegate to multiple workers in parallel for efficiency."
    )
    max_rounds = 5
