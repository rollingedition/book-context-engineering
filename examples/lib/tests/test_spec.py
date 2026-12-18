import pytest

from lib import cache, context, spec


def test_file_loads_and_matches_lib():
    s = spec.load()
    assert s["version"] == "spec-1"
    assert spec.check(s) is s


def test_check_refuses_a_file_that_drifts(tmp_path):
    text = spec.SPEC_FILE.read_text(encoding="utf-8").replace("top_k = 5", "top_k = 3")
    path = tmp_path / "drift.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(spec.SpecMismatch, match="top_k"):
        spec.check(spec.load(path))


def test_ceiling_and_target_are_the_chapter_values():
    s = spec.load()
    assert spec.prompt_ceiling(s) == 4096
    assert s["budget"]["prompt_target"] == 2048
    assert s["models"]["floor"] == 0.3


def test_policy_call_uses_stable_first_and_no_tools():
    s = spec.load()
    item = cache.policy_pool()[0]
    msgs = spec.messages(s, item)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[1]["content"] == context.question_of(item)
    assert "Tools:" not in msgs[0]["content"]
    assert "Tariff clauses:" in msgs[0]["content"]


def test_tool_request_carries_its_tool_rule_and_tool_list():
    s = spec.load()
    from lib import tools
    item = tools.items()[0]
    msgs = spec.messages(s, item, tool_request=True)
    system = msgs[0]["content"]
    assert system.startswith(cache.TOOL_RULE)
    allowed = tools.allowed_names(item, tools.tool_names(24))
    assert len(allowed) == tools.ALLOWED_EXTRA + 1
    assert all(name in system for name in allowed)
    assert "Tariff clauses:" not in system


def test_layout_switch_changes_order_not_content():
    s = spec.load()
    item = cache.policy_pool()[0]
    stable = spec.messages(s, item, layout="stable-first")
    changing = spec.messages(s, item, layout="changing-first")
    assert stable[0]["content"].startswith(cache.PROSE)
    assert changing[0]["content"].startswith("Question: ")
    assert stable[1]["content"] == context.question_of(item)
    assert changing[1]["content"] == cache.CLOSING


def test_describe_lists_every_part():
    text = spec.describe(spec.load())
    for name in ("instruction", "examples", "directory", "tools", "passages", "state"):
        assert f"{name}:" in text
    assert text.splitlines()[0].startswith("spec spec-1: layout stable-first, ceiling 4,096 tokens")
