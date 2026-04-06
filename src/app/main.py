from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.core.common.logging import setup_logging


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging(debug=settings.debug)

    # Import example agents to trigger auto-registration
    import app.agents.examples  # noqa: F401

    from app.core.common.logging import get_logger
    from app.agents.registry import AgentRegistry

    log = get_logger("startup")
    registry = AgentRegistry.get_instance()
    agents = registry.list_agents()
    log.info("agents_registered", count=len(agents), ids=[a.agent_id for a in agents])

    yield


def create_app() -> FastAPI:
    application = FastAPI(
        title="Agent Harness",
        version="0.1.0",
        description="Production-ready AI agent harness with multi-provider LLM support",
        lifespan=lifespan,
    )

    # CORS
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Custom middleware
    from app.api.v1.middleware import add_middleware
    add_middleware(application)

    # Routes
    from app.api.v1.router import v1_router
    application.include_router(v1_router)

    return application


app = create_app()
