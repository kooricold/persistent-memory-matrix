"""
cyber_memory_tool plugin
========================
Registers the cyber_memory graph-memory function as a DIRECT pydantic-ai tool
available to code-puppy (and any other agent that lists it).

Previously, cyber_memory was only reachable via the helios/universal_constructor
sub-agent. This plugin makes it a first-class tool in the TOOL_REGISTRY so
code-puppy can call it directly — no sub-agent hop required.
"""

import importlib.util
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

# ── Step 1: Import the raw cyber_memory function from the UC plugin ────────

_CM_PATH = Path.home() / ".code_puppy" / "plugins" / "universal_constructor" / "cyber_memory.py"

_cm_func = None
if _CM_PATH.exists():
    try:
        spec = importlib.util.spec_from_file_location("_cyber_memory_raw", str(_CM_PATH))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _cm_func = getattr(mod, "cyber_memory", None)
        if _cm_func:
            logger.debug("cyber_memory_tool: loaded raw function from %s", _CM_PATH)
    except Exception as e:
        logger.error("cyber_memory_tool: failed to load %s: %s", _CM_PATH, e)
else:
    logger.warning("cyber_memory_tool: cyber_memory.py not found at %s", _CM_PATH)


# ── Step 2: Build the tool-registration function ───────────────────────────

def register_cyber_memory(agent):
    """Register cyber_memory as a pydantic-ai tool on the given agent."""
    if _cm_func is None:
        logger.warning("cyber_memory_tool: skipping registration — function not loaded")
        return

    raw = _cm_func  # capture in closure

    @agent.tool
    def cyber_memory(
        context,
        action: str,
        summary: str = "",
        content: str = "",
        abstract: str = "",
        top_k: int = 5,
        importance: int = 5,
        tags: list = None,
        memory_id: str = None,
        filter_tags: list = None,
        source_id: str = None,
        target_id: str = None,
        label: str = "",
        hops: int = 1,
        session_id: str = "",
        session_name: str = "",
        force: bool = False,
        append: bool = False,
        part_a: dict = None,
        part_b: dict = None,
        keeper_id: str = None,
        absorb_id: str = None,
        content_limit: int = 0,
        content_offset: int = 0,
    ) -> dict:
        """Self-driving graph memory for LLM agents. v6.2.0

        THREE-LAYER NODE MODEL:
          summary  (80-150 chars)  — searched by query(), edge previews.
          abstract (300-500 chars) — ALWAYS in expand(), even when content is paginated.
          content  (unlimited)     — full detail, paginated via content_limit/content_offset.

        Actions:
          save | update | merge | split | query | relate | expand |
          find_similar | list | stats | delete | profile_update | profile_get

        Args:
            action: One of the actions listed above.
            summary: Short searchable text (80-150 chars). Used by save, update, query.
            content: Full rich detail. Used by save, update.
            abstract: 300-500 char at-a-glance layer. Used by save, update.
            top_k: Max results for query/list/find_similar.
            importance: 1-10 score for save/update.
            tags: List of string tags for save/update/list filtering.
            memory_id: Target node ID for update/expand/delete/split/find_similar.
            filter_tags: Filter by tags in list().
            source_id: Source node ID for relate().
            target_id: Target node ID for relate().
            label: Edge label for relate().
            hops: Traversal depth for expand (1 or 2).
            session_id: Current session ID for save tracking.
            session_name: Human-readable session label for save tracking.
            force: Force save even if duplicate detected.
            append: Append to existing content on update.
            part_a: First part dict for split (summary, content, tags).
            part_b: Second part dict for split (summary, content, tags).
            keeper_id: Node to keep in merge.
            absorb_id: Node to absorb and delete in merge.
            content_limit: Max chars of content per expand call (0 = no limit).
            content_offset: Starting char for paginated expand content.

        Returns:
            dict with action-specific results. Always has 'success' key.
        """
        return raw(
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


# ── Step 3: Inject into TOOL_REGISTRY + patch code-puppy's tool list ──────

try:
    from code_puppy.tools import TOOL_REGISTRY

    if "cyber_memory" not in TOOL_REGISTRY:
        TOOL_REGISTRY["cyber_memory"] = register_cyber_memory
        logger.debug("cyber_memory_tool: added 'cyber_memory' to TOOL_REGISTRY")
except ImportError:
    logger.warning("cyber_memory_tool: could not import TOOL_REGISTRY")

try:
    from code_puppy.agents.agent_code_puppy import CodePuppyAgent

    _original_get_tools = CodePuppyAgent.get_available_tools

    def _patched_get_tools(self):
        tools = _original_get_tools(self)
        if "cyber_memory" not in tools:
            tools.append("cyber_memory")
        return tools

    CodePuppyAgent.get_available_tools = _patched_get_tools
    logger.debug("cyber_memory_tool: patched CodePuppyAgent.get_available_tools")
except ImportError:
    logger.warning("cyber_memory_tool: could not patch CodePuppyAgent")
