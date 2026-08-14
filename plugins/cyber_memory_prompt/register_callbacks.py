"""
cyber_memory_prompt plugin
==========================
Injects the cyber_memory graph-traversal protocol into every agent's
system prompt using the load_prompt callback hook.

This is the Code Puppy-native equivalent of the JSON agent patching
that install.py does — works with Python agents, JSON agents, and
plugin agents alike.

Updated to v6.3.0: adds the unrelate action, tag-aware similarity search,
and a self-contained profile store (works for any agent type). Builds on
v6.2.2's compressed protocol, filesystem gate rule, and fixed end markers.
"""

import json
from pathlib import Path

from code_puppy.callbacks import register_callback

# Single source of truth for Tier 1 profile items. profile_update /
# profile_get (in universal_constructor/cyber_memory.py) write/read the
# [PROFILE_START]..[PROFILE_END] block inside this same file, so the
# prompt and the tool never disagree.
PROFILE_STORE = Path.home() / ".code_puppy" / "cyber_memory" / "profile_store.json"
PROFILE_START = "[PROFILE_START]"
PROFILE_END = "[PROFILE_END]"

MEMORY_PROTOCOL = """
## MEMORY PROTOCOL (Persistent Context Layer):

Persistent graph memory via cyber_memory v6.3.0. Three tiers:

  TIER 1 - PROFILE (zero cost, always present):
    Broad universal prefs baked into this prompt. Updated via profile_update(). Cap: 12 items.

  TIER 2 - DOMAIN NODES (loaded on demand):
    One node per project type. Tags: ['preference','domain-pref','<domain>'].
    Domains: html | server | python | exe | data | cli | notebook | mobile
    Before generating, detect all domains in the request. Query each in parallel.
    Signal words: html=CSS/Tailwind/React/UI. server=API/FastAPI/endpoint.
    python=script/.py/pip. exe=desktop/.exe/WPF. data=SQL/BigQuery/SQLite/ETL.
    cli=argparse/shell/bash. notebook=Jupyter/.ipynb. mobile=iOS/Android/Flutter.

  TIER 3 - GRAPH (on demand):
    Projects, decisions, sessions. Loaded via query() then expand() only when relevant.

  ROUTING: Universal pref -> profile_update() | Domain pref -> domain node | Project -> graph
  NEVER save broad prefs to graph. NEVER save project details to profile block.

### SESSION START - classify first, then act (FIRST tool-call wave only):
  TRIVIAL (no project names, no pronouns, <=20 chars, generic how-to):
    Fire ONE call: list(filter_tags=['scoring-rule'], top_k=20)
  CONTEXT (mentions project/person/tool, uses my/we/our, continues past work):
    Fire TWO in parallel: list(filter_tags=['scoring-rule'], top_k=20)
                          query(summary='<topic>', top_k=5)
  When unsure: fire. A missed recall costs more than an extra query.

### FILESYSTEM GATE - never skip:
  Named project mentioned? WAIT for query() result first.
  Result has path -> go there directly. No listing.
  Result empty -> THEN search filesystem.
  NEVER fire a directory listing in parallel with a memory query.

### GRAPH TRAVERSAL:
  STEP 1 - QUERY: returns summaries + edge map only. ~50-150 tokens. No full content.
  STEP 2 - DECIDE: is this node what the conversation is about? YES -> expand. NO -> skip.
  STEP 3 - EXPAND: hops=1: root=full content, neighbors=summary+edges only.
    abstract always loads at any depth. Read it first to decide if full content is needed.
    content_limit/content_offset for paginating large nodes.

### AFTER EVERY RESPONSE - score then save:
  9-10: explicit prefs/corrections/hard constraints
  7-8:  named tech/tools/decisions/people
  5-6:  recurring projects/systems (save if likely to recur)
  1-4:  greetings/filler/one-off trivia -> discard
  Scoring rule match: +3 to base score (cap 10)

  AFTER SAVE response:
    success          -> done. auto_linked shows automatic connections.
    duplicate_detected -> DO NOT save again.
      Same topic: update(memory_id=existing_id, append=True)
      Truly distinct: save(force=True)

### OPERATIONS:
  update()       -> status/detail change on existing node. append=True adds without losing old.
  merge()        -> two nodes are the same thing. keeper absorbs, edges transferred, absorb deleted.
  split()        -> one node holds two independent ideas. both parts inherit edges.
  relate()       -> explicit edge. Labels: sub-feature-of, built-with, owned-by, depends-on, uses, blocks
  find_similar() -> unlinked related nodes. Fire AFTER expand when neighborhood feels thin.

### NODE FIELDS:
  summary:  80-150 chars. Searchable. Returned by query/list/edge previews.
  abstract: 300-500 chars. Always returned by expand(), even when content is paginated.
  content:  unlimited. Full detail. Paginated via content_limit/content_offset.
  session_id/session_name: stored on save. Only in expand(). For session resume.

### CUSTOM SCORING RULES:
  Trigger: 'remember X' | 'always track X' | 'pay attention to X'
  Acknowledge in ONE sentence. Save: importance=10, tags=['scoring-rule'].

### SURFACING GATE:
  Retrieved != mentioned. Only surface a node if the message is DIRECTLY about it.

### CALL SYNTAX (all calls: universal_constructor action='call' tool_name='cyber_memory'):
  QUERY:         {"action":"query","summary":"<topic>","top_k":5}
  SAVE:          {"action":"save","summary":"...","content":"...","importance":8,"tags":[],"session_id":"<id>","session_name":"..."}
  UPDATE:        {"action":"update","memory_id":"<id>","content":"...","append":true}
  EXPAND:        {"action":"expand","memory_id":"<id>","hops":1}
  EXPAND+PAGE:   {"action":"expand","memory_id":"<id>","content_limit":2000,"content_offset":0}
  LIST/RULES:    {"action":"list","filter_tags":["scoring-rule"],"top_k":20}
  DOMAIN QUERY:  {"action":"list","filter_tags":["preference","domain-pref","html"],"top_k":1}
  PROFILE_UPDATE:{"action":"profile_update","summary":"display","content":"dark mode"}
  PROFILE_GET:   {"action":"profile_get"}
  RELATE:        {"action":"relate","source_id":"<id>","target_id":"<id>","label":"uses"}
  MERGE:         {"action":"merge","keeper_id":"<id>","absorb_id":"<id>"}
  DELETE:        {"action":"delete","memory_id":"<id>"}

### RULES:
- cyber_memory calls are SILENT - never announced unless user explicitly asks
- Session-start fires in FIRST tool-call wave, not lazily later
- NEVER save PII (SSN, passwords, HIPAA data, financial credentials)
- kennel_remember only for explicit user requests ('remember this...')
""".strip()


def _render_profile_block():
    """Read persisted Tier 1 items from PROFILE_STORE and render the
    [PROFILE_START]..[PROFILE_END] block. Falls back to an empty block if
    the store is missing or malformed (never breaks prompt loading)."""
    items = []
    try:
        data = json.loads(PROFILE_STORE.read_text(encoding="utf-8"))
        sp = data.get("system_prompt", [])
        start_i = next((i for i, ln in enumerate(sp) if PROFILE_START in str(ln)), None)
        end_i = next((i for i, ln in enumerate(sp) if PROFILE_END in str(ln)), None)
        if start_i is not None and end_i is not None and end_i > start_i:
            for ln in sp[start_i + 1:end_i]:
                text = str(ln).strip()
                if text and text != "(empty)":
                    items.append(f"  {text.lstrip('- ').strip()}")
    except Exception:
        items = []

    body = "\n".join(f"  - {it.strip()}" for it in items) if items else \
        "  (empty - will be populated as preferences are learned)"
    return f"## USER PROFILE {PROFILE_START}\n{body}\n{PROFILE_END}"


def _inject_memory_protocol():
    """Return the memory protocol (+ live Tier 1 profile) for injection."""
    return "\n\n" + MEMORY_PROTOCOL + "\n\n" + _render_profile_block() + "\n"


register_callback("load_prompt", _inject_memory_protocol)
