"""Regression tests for cyber_memory: unrelate action + self-contained profile.

Runs against the repo's own cyber_memory.py (not any installed copy) inside a
temp HOME sandbox, so it never touches a real graph. No test framework needed:

    python test_unrelate.py
"""
import importlib.util
import os
import tempfile
from pathlib import Path

REPO_ENGINE = Path(__file__).parent / "cyber_memory.py"


def load_fresh():
    spec = importlib.util.spec_from_file_location("cm_test", REPO_ENGINE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_unrelate(f):
    a = f(action="save", summary="Node A about design tokens and palette usage", content="A", importance=6, force=True)
    b = f(action="save", summary="Node B about Android bookshelf UI screens", content="B", importance=6, force=True)
    aid, bid = a["id"], b["id"]

    rel = f(action="relate", source_id=aid, target_id=bid, label="uses")
    assert rel["success"] and rel["src_edges"] == 1 and rel["tgt_edges"] == 1, "relate failed"

    ghost = f(action="unrelate", source_id=aid, target_id="deadbeef")
    assert ghost["success"] is False, "unrelate should fail on missing node"

    un = f(action="unrelate", source_id=aid, target_id=bid)
    assert un["success"] and un["edges_removed"] == 2, "unrelate did not remove both directions"
    assert un["src_edges"] == 0 and un["tgt_edges"] == 0, "edges not cleared"

    assert "error" not in f(action="expand", memory_id=aid), "node A vanished after unrelate!"
    assert "error" not in f(action="expand", memory_id=bid), "node B vanished after unrelate!"

    again = f(action="unrelate", source_id=aid, target_id=bid)
    assert again["success"] is False, "second unrelate should report no edge"
    print("  [ok] unrelate: bidirectional removal, both nodes survive, idempotent")


def test_profile_self_contained(f):
    # Fresh sandbox: no agent JSON exists, so the profile tier must stand alone.
    empty = f(action="profile_get")
    assert empty["success"] and empty["item_count"] == 0, "empty profile_get should succeed with 0 items"

    up = f(action="profile_update", summary="display", content="dark mode, high contrast")
    assert up["success"] and up["action"] == "added", "profile_update failed to auto-create store"
    assert up["agent_file"].endswith("profile_store.json"), "profile did not land in the dedicated store"

    got = f(action="profile_get")
    assert got["success"] and got["profile"].get("display") == "dark mode, high contrast", "profile_get mismatch"
    print("  [ok] profile: self-contained store auto-created, update+get round-trip")


def main():
    tmp = tempfile.mkdtemp(prefix="cm_test_")
    os.environ["USERPROFILE"] = tmp
    os.environ["HOME"] = tmp

    cm = load_fresh()
    cm.MEMORY_DIR = Path(tmp) / ".code_puppy" / "cyber_memory"
    cm.MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    f = cm.cyber_memory

    test_unrelate(f)
    test_profile_self_contained(f)
    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    main()
