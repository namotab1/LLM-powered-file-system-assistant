import json

import pytest

import fs_tools
import llm_file_assistant as lfa
from llm_file_assistant import AssistantMessage, FileAssistant, LLMProvider, LLMProviderError, ToolCall


class ScriptedProvider(LLMProvider):
    """A fake LLM that returns pre-written replies and records what it was sent."""

    name, model = "scripted", "fake-model"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def generate(self, system_prompt, messages, tools):
        self.calls.append([dict(m) for m in messages])  # snapshot of the history at this step
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def calls(*items):
    return AssistantMessage(tool_calls=[ToolCall(id=f"call_{i}", name=n, arguments=a) for i, (n, a) in enumerate(items, 1)])


def make_assistant(replies, **kwargs):
    lines = []
    provider = ScriptedProvider(replies)
    assistant = FileAssistant(provider, output=lines.append, **kwargs)
    return assistant, provider, lines


@pytest.fixture()
def resumes(workspace):
    folder = workspace / "resumes"
    folder.mkdir()
    (folder / "ann.txt").write_text("Ann: five years of Python in data engineering.")
    (folder / "bob.txt").write_text("Bob: Java developer. Currently learning python.")
    return folder


def test_full_tool_loop_list_then_search_then_answer(resumes):
    assistant, provider, lines = make_assistant([
        calls(("list_files", {"directory": "resumes", "extension": "txt"})),
        calls(("search_in_file", {"filepath": "resumes/ann.txt", "keyword": "python"}),
              ("search_in_file", {"filepath": "resumes/bob.txt", "keyword": "python"})),
        AssistantMessage(text="Ann has real Python experience; Bob is only learning it."),
    ])

    answer = assistant.chat("Find resumes mentioning Python experience")

    assert answer == "Ann has real Python experience; Bob is only learning it."
    assert [m["role"] for m in assistant.messages] == ["user", "assistant", "tool", "assistant", "tool", "tool", "assistant"]
    # the LLM really was shown the tool output
    listing = json.loads(assistant.messages[2]["content"])
    assert [f["name"] for f in listing["files"]] == ["ann.txt", "bob.txt"]
    ann = json.loads(assistant.messages[4]["content"])
    assert ann["total_matches"] == 1 and "five years of Python" in ann["matches"][0]["context"]
    # each tool result is matched to its call id, in order
    assert [m["tool_call_id"] for m in assistant.messages if m["role"] == "tool"] == ["call_1", "call_1", "call_2"]
    # the console trace shows each call and what it returned
    assert "  [tool]  list_files(directory='resumes', extension='txt')" in lines
    assert "          -> OK - 2 file(s)" in lines
    assert "          -> OK - 1 match(es) in resumes/ann.txt" in lines


def test_the_llm_is_sent_the_full_history_on_every_step(resumes):
    assistant, provider, _ = make_assistant([
        calls(("list_files", {"directory": "resumes"})),
        AssistantMessage(text="done"),
    ])

    assistant.chat("hi")

    assert [len(c) for c in provider.calls] == [1, 3]  # user | user, assistant, tool


def test_tool_errors_are_sent_back_so_the_llm_can_recover(resumes):
    assistant, provider, lines = make_assistant([
        calls(("read_file", {"filepath": "resumes/missing.pdf"})),
        calls(("list_files", {"directory": "resumes"})),
        AssistantMessage(text="That file does not exist; here are the real ones."),
    ])

    answer = assistant.chat("read missing.pdf")

    error = json.loads(assistant.messages[2]["content"])
    assert error["success"] is False and error["error_type"] == "FileNotFound"
    assert assistant.messages[2]["is_error"] is True
    assert assistant.messages[4]["is_error"] is False
    assert "ERROR (FileNotFound)" in " ".join(lines)
    assert answer.startswith("That file does not exist")


def test_list_files_failure_becomes_a_normal_error_result(workspace):
    assistant, _, _ = make_assistant([calls(("list_files", {"directory": "nope"})), AssistantMessage(text="ok")])

    assistant.chat("list nope")

    result = json.loads(assistant.messages[2]["content"])
    assert result == {"success": False, "error": "Directory not found: 'nope'.", "error_type": "DirectoryNotFound"}


def test_path_escape_attempts_reach_the_llm_as_errors(workspace):
    assistant, _, _ = make_assistant([calls(("read_file", {"filepath": "../.env"})), AssistantMessage(text="denied")])

    assistant.chat("read ../.env")

    assert json.loads(assistant.messages[2]["content"])["error_type"] == "PathOutsideWorkspace"


def test_unknown_tool_and_bad_arguments_do_not_crash(workspace):
    assistant, _, _ = make_assistant([
        calls(("delete_everything", {}), ("read_file", {}), ("read_file", {"filepath": "a.txt", "bogus": 1})),
        AssistantMessage(text="ok"),
    ])

    assistant.chat("do something odd")

    results = [json.loads(m["content"]) for m in assistant.messages if m["role"] == "tool"]
    assert [r["error_type"] for r in results] == ["UnknownTool", "InvalidArguments", "InvalidArguments"]
    assert "Available tools" in results[0]["error"]


def test_arguments_that_were_not_valid_json_are_reported(workspace):
    bad = AssistantMessage(tool_calls=[ToolCall(id="c1", name="read_file", parse_error="Expecting value")])
    assistant, _, _ = make_assistant([bad, AssistantMessage(text="ok")])

    assistant.chat("x")

    assert json.loads(assistant.messages[2]["content"])["error_type"] == "InvalidArguments"


def test_a_crashing_tool_is_contained(workspace, monkeypatch):
    monkeypatch.setitem(lfa.TOOL_FUNCTIONS, "read_file", lambda filepath: 1 / 0)
    assistant, _, _ = make_assistant([calls(("read_file", {"filepath": "a.txt"})), AssistantMessage(text="sorry")])

    assert assistant.chat("x") == "sorry"
    assert json.loads(assistant.messages[2]["content"])["error_type"] == "UnexpectedError"


def test_write_file_through_the_assistant_creates_the_file_and_respects_overwrite(workspace):
    first = {"filepath": "summaries/ann_summary.md", "content": "# Ann"}
    assistant, _, lines = make_assistant([
        calls(("write_file", first)),
        calls(("write_file", {**first, "content": "# changed"})),
        AssistantMessage(text="done"),
    ])

    assistant.chat("summarise ann")

    assert (workspace / "summaries/ann_summary.md").read_text() == "# Ann"  # second write was refused
    second = json.loads(assistant.messages[4]["content"])
    assert second["error_type"] == "FileExists"
    assert "created summaries/ann_summary.md" in " ".join(lines)


def test_step_limit_stops_a_runaway_loop_and_keeps_history_valid(workspace):
    forever = [calls(("list_files", {"directory": "."})) for _ in range(10)]
    assistant, provider, _ = make_assistant(forever, max_steps=3)

    answer = assistant.chat("loop")

    assert "stopped after 3 steps" in answer
    assert len(provider.calls) == 3
    assert assistant.messages[-1] == {"role": "assistant", "content": answer, "tool_calls": []}


def test_conversation_memory_across_turns_and_reset(workspace):
    assistant, provider, _ = make_assistant([AssistantMessage(text="first"), AssistantMessage(text="second"), AssistantMessage(text="third")])

    assistant.chat("one")
    assistant.chat("two")
    assert [m["content"] for m in provider.calls[1]] == ["one", "first", "two"]

    assistant.reset()
    assistant.chat("three")
    assert [m["content"] for m in provider.calls[2]] == ["three"]


def test_failed_request_rolls_the_history_back(workspace):
    assistant, _, _ = make_assistant([
        AssistantMessage(text="ok"),
        calls(("list_files", {"directory": "."})),
        LLMProviderError("rate limited"),
        AssistantMessage(text="recovered"),
    ])
    assistant.chat("first")
    before = list(assistant.messages)

    with pytest.raises(LLMProviderError):
        assistant.chat("second")

    assert assistant.messages == before  # nothing from the failed request is left behind
    assert assistant.chat("second again") == "recovered"


def test_empty_model_reply_gets_a_placeholder(workspace):
    assistant, _, _ = make_assistant([AssistantMessage(text="   ")])

    assert "empty response" in assistant.chat("hi")


def test_quiet_mode_prints_nothing(resumes):
    assistant, _, lines = make_assistant([calls(("list_files", {"directory": "resumes"})), AssistantMessage(text="ok")], verbose=False)

    assistant.chat("x")

    assert lines == []


def test_very_large_file_content_is_truncated_for_the_llm(workspace):
    (workspace / "huge.txt").write_text("word " * 20_000)
    assistant, _, _ = make_assistant([calls(("read_file", {"filepath": "huge.txt"})), AssistantMessage(text="ok")])

    assistant.chat("read it")

    payload = assistant.messages[2]["content"]
    assert len(payload) <= lfa.MAX_TOOL_RESULT_CHARS
    parsed = json.loads(payload)
    assert parsed["truncated"] is True and parsed["success"] is True
    assert parsed["metadata"]["char_count"] == 100_000  # metadata still tells the truth


# ------------------------------------------------------------------ CLI
def test_cli_single_query_prints_trace_and_answer(resumes, monkeypatch, capsys):
    provider = ScriptedProvider([calls(("list_files", {"directory": "resumes"})), AssistantMessage(text="There are 2 resumes.")])
    monkeypatch.setattr(lfa, "build_provider", lambda *a, **k: provider)

    code = lfa.main(["How many resumes are there?"])

    out = capsys.readouterr().out
    assert code == 0
    assert "[tool]  list_files(directory='resumes')" in out
    assert "There are 2 resumes." in out


def test_cli_reports_missing_configuration(monkeypatch, capsys):
    for var in ("LLM_PROVIDER", "LLM_MODEL", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)

    code = lfa.main(["hello"])

    assert code == 2
    assert "OPENAI_API_KEY is not set" in capsys.readouterr().err


def test_cli_shows_provider_errors_without_crashing(workspace, monkeypatch, capsys):
    provider = ScriptedProvider([LLMProviderError("openai request failed: invalid api key")])
    monkeypatch.setattr(lfa, "build_provider", lambda *a, **k: provider)

    assert lfa.main(["hi"]) == 0
    assert "invalid api key" in capsys.readouterr().err


def test_cli_interactive_mode(workspace, monkeypatch, capsys):
    provider = ScriptedProvider([AssistantMessage(text="hello there")])
    monkeypatch.setattr(lfa, "build_provider", lambda *a, **k: provider)
    inputs = iter(["hi", "/reset", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

    assert lfa.main([]) == 0
    out = capsys.readouterr().out
    assert "File assistant ready" in out and "hello there" in out and "Conversation cleared" in out
