"""Register cyber_memory through Code Puppy's supported plugin hooks."""

import importlib.util
import logging
from pathlib import Path
from typing import Any

from code_puppy.callbacks import register_callback

logger = logging.getLogger(__name__)
_ENGINE_PATH = (
    Path.home()
    / ".code_puppy"
    / "plugins"
    / "universal_constructor"
    / "cyber_memory.py"
)


def _load_engine():
    """Load the memory engine without making a missing engine fatal at startup."""
    if not _ENGINE_PATH.is_file():
        logger.warning("cyber_memory engine not found at %s", _ENGINE_PATH)
        return None

    try:
        spec = importlib.util.spec_from_file_location("_cyber_memory_engine", _ENGINE_PATH)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not create import spec for {_ENGINE_PATH}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        engine = getattr(module, "cyber_memory", None)
        if not callable(engine):
            raise ImportError("Engine does not expose a callable cyber_memory")
        return engine
    except Exception:
        logger.exception("Failed to load cyber_memory engine from %s", _ENGINE_PATH)
        return None


_ENGINE = _load_engine()


def _register_cyber_memory(agent):
    """Add cyber_memory to an agent using the supported pydantic-ai API."""
    if _ENGINE is None:
        logger.warning("Skipping cyber_memory registration: engine is unavailable")
        return

    engine = _ENGINE

    @agent.tool
    def cyber_memory(
        action: str,
        summary: str = "",
        content: str = "",
        abstract: str = "",
        top_k: int = 5,
        importance: int = 5,
        tags: list[str] | None = None,
        memory_id: str | None = None,
        filter_tags: list[str] | None = None,
        source_id: str | None = None,
        target_id: str | None = None,
        label: str = "",
        hops: int = 1,
        session_id: str = "",
        session_name: str = "",
        force: bool = False,
        append: bool = False,
        part_a: dict[str, Any] | None = None,
        part_b: dict[str, Any] | None = None,
        keeper_id: str | None = None,
        absorb_id: str | None = None,
        content_limit: int = 0,
        content_offset: int = 0,
    ) -> dict[str, Any]:
        """Search, save, and manage persistent graph memories."""
        return engine(
            action=action,
            summary=summary,
            content=content,
            abstract=abstract,
            top_k=top_k,
            importance=importance,
            tags=tags,
            memory_id=memory_id,
            filter_tags=filter_tags,
            source_id=source_id,
            target_id=target_id,
            label=label,
            hops=hops,
            session_id=session_id,
            session_name=session_name,
            force=force,
            append=append,
            part_a=part_a,
            part_b=part_b,
            keeper_id=keeper_id,
            absorb_id=absorb_id,
            content_limit=content_limit,
            content_offset=content_offset,
        )


def _provide_tool():
    """Define the tool in Code Puppy's registry via its plugin contract."""
    if _ENGINE is None:
        return None
    return {"name": "cyber_memory", "register_func": _register_cyber_memory}


def _advertise_tool(agent_name: str | None = None) -> list[str]:
    """Expose the tool to every agent without monkey-patching agent classes."""
    del agent_name
    return ["cyber_memory"] if _ENGINE is not None else []


register_callback("register_tools", _provide_tool)
register_callback("register_agent_tools", _advertise_tool)
