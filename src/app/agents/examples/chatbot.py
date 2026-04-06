from app.agents.react import ReActAgent
from app.agents.registry import register_agent


@register_agent
class ChatbotAgent(ReActAgent):
    agent_id = "chatbot"
    description = "General-purpose conversational assistant with tool access"
    system_prompt = (
        "You are a helpful, concise assistant. "
        "Use the tools available to you when needed to answer questions accurately. "
        "If you don't have a relevant tool, answer from your knowledge."
    )
    max_steps = 10
