from fastapi import APIRouter

from app.api.v1 import agents, health, sessions

v1_router = APIRouter(prefix="/api/v1")
v1_router.include_router(health.router)
v1_router.include_router(agents.router)
v1_router.include_router(sessions.router)
