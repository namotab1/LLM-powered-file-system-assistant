"""Provider adapters tested against the REAL openai / anthropic SDKs.

httpx.MockTransport stands in for the network, so these tests check two things without an API
key: the exact request body we send, and that the SDK parses a realistic API response.
"""
import json

try:  # openai >= 3 and anthropic >= 2 use httpx2; older SDK versions use httpx
    import httpx2 as httpx
except ImportError:  # pragma: no cover
    import httpx
import pytest

import llm_file_assistant as lfa
from llm_file_assistant import (
    AnthropicProvider, AssistantMessage, LLMProviderError, OpenAICompatibleProvider, ToolCall,
    to_anthropic_messages, to_openai_messages,
)

HISTORY = [
    {"role": "user", "content": "Find Python resumes"},
    {"role": "assistant", "content": "Let me look.", "tool_calls": [
        ToolCall("call_1", "list_files", {"directory": "resumes"}),
        ToolCall("call_2", "search_in_file", {"filepath": "resumes/a.txt", "keyword": "python"}),
    ]},
    {"role": "tool", "tool_call_id": "call_1", "name": "list_files", "content": '{"success": true}', "is_error": False},
    {"role": "tool", "tool_call_id": "call_2", "name": "search_in_file", "content": '{"success": false}', "is_error": True},
]


# ------------------------------------------------------------------ message conversion
def test_openai_message_conversion():
    out = to_openai_messages("SYS", HISTORY)

    assert out[0] == {"role": "system", "content": "SYS"}
    assert out[1] == {"role": "user", "content": "Find Python resumes"}
    assistant = out[2]
    assert assistant["content"] == "Let me look."
    assert assistant["tool_calls"][0] == {
        "id": "call_1", "type": "function",
        "function": {"name": "list_files", "arguments": '{"directory": "resumes"}'},
    }
    assert out[3] == {"role": "tool", "tool_call_id": "call_1", "content": '{"success": true}'}
    assert out[4]["tool_call_id"] == "call_2"


def test_anthropic_message_conversion_groups_tool_results_in_one_user_message():
    out = to_anthropic_messages(HISTORY)

    assert [m["role"] for m in out] == ["user", "assistant", "user"]
    assert out[1]["content"] == [
        {"type": "text", "text": "Let me look."},
        {"type": "tool_use", "id": "call_1", "name": "list_files", "input": {"directory": "resumes"}},
        {"type": "tool_use", "id": "call_2", "name": "search_in_file",
         "input": {"filepath": "resumes/a.txt", "keyword": "python"}},
    ]
    results = out[2]["content"]
    assert results[0] == {"type": "tool_result", "tool_use_id": "call_1", "content": '{"success": true}'}
    assert results[1] == {"type": "tool_result", "tool_use_id": "call_2", "content": '{"success": false}', "is_error": True}


def test_anthropic_assistant_without_text_has_no_empty_text_block():
    out = to_anthropic_messages([{"role": "assistant", "content": "", "tool_calls": [ToolCall("c", "list_files", {})]}])

    assert out[0]["content"] == [{"type": "tool_use", "id": "c", "name": "list_files", "input": {}}]


def test_empty_assistant_messages_get_a_placeholder():
    empty = [{"role": "assistant", "content": "", "tool_calls": []}]

    assert to_openai_messages("S", empty)[1]["content"] == "(no response)"
    assert to_anthropic_messages(empty)[0]["content"] == [{"type": "text", "text": "(no response)"}]


# ------------------------------------------------------------------ OpenAI SDK + mocked HTTP
def openai_provider(handler):
    from openai import OpenAI

    client = OpenAI(api_key="test-key", base_url="https://mock.test/v1",
                    http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    return OpenAICompatibleProvider(model="test-model", client=client)


def openai_response(message, finish="stop"):
    return httpx.Response(200, json={
        "id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": "test-model",
        "choices": [{"index": 0, "message": {"role": "assistant", **message}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
    })


def test_openai_sends_tools_and_parses_tool_calls():
    seen = {}

    def handler(request):
        seen["url"], seen["auth"], seen["body"] = str(request.url), request.headers["authorization"], json.loads(request.content)
        return openai_response({"content": None, "tool_calls": [
            {"id": "call_a", "type": "function", "function": {"name": "list_files", "arguments": '{"directory": "resumes"}'}},
            {"id": "call_b", "type": "function", "function": {"name": "read_file", "arguments": '{"filepath": "resumes/a.txt"}'}},
        ]}, "tool_calls")

    reply = openai_provider(handler).generate("SYS", HISTORY[:1], lfa.TOOL_DEFINITIONS)

    assert seen["url"] == "https://mock.test/v1/chat/completions"
    assert seen["auth"] == "Bearer test-key"
    body = seen["body"]
    assert body["model"] == "test-model" and body["tool_choice"] == "auto"
    assert body["messages"][0] == {"role": "system", "content": "SYS"}
    assert [t["function"]["name"] for t in body["tools"]] == ["read_file", "list_files", "write_file", "search_in_file"]
    assert body["tools"][0]["type"] == "function"
    assert body["tools"][0]["function"]["parameters"]["required"] == ["filepath"]
    assert reply == AssistantMessage(text="", tool_calls=[
        ToolCall("call_a", "list_files", {"directory": "resumes"}),
        ToolCall("call_b", "read_file", {"filepath": "resumes/a.txt"}),
    ])


def test_openai_parses_a_plain_text_answer():
    reply = openai_provider(lambda r: openai_response({"content": "Two resumes."})).generate("S", HISTORY[:1], [])

    assert reply == AssistantMessage(text="Two resumes.", tool_calls=[])


def test_openai_flags_malformed_tool_arguments_instead_of_crashing():
    def handler(request):
        return openai_response({"content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{not json"}}]}, "tool_calls")

    call = openai_provider(handler).generate("S", HISTORY[:1], []).tool_calls[0]

    assert call.arguments == {} and "Expecting" in call.parse_error


def test_openai_api_errors_become_provider_errors():
    handler = lambda r: httpx.Response(401, json={"error": {"message": "Incorrect API key provided", "type": "invalid_request_error"}})

    with pytest.raises(LLMProviderError, match="Incorrect API key"):
        openai_provider(handler).generate("S", HISTORY[:1], [])


# ------------------------------------------------------------------ Anthropic SDK + mocked HTTP
def anthropic_provider(handler):
    import anthropic

    client = anthropic.Anthropic(api_key="test-key", base_url="https://mock.test",
                                 http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    return AnthropicProvider(model="claude-haiku-5-5", client=client)


def anthropic_response(blocks, stop="end_turn"):
    return httpx.Response(200, json={
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
        "content": blocks, "stop_reason": stop, "stop_sequence": None,
        "usage": {"input_tokens": 5, "output_tokens": 5},
    })


def test_anthropic_sends_tools_and_parses_tool_use_blocks():
    seen = {}

    def handler(request):
        # older SDKs send the key as "x-api-key", newer ones as "Authorization: Bearer ..."
        sent_key = request.headers.get("x-api-key") or request.headers.get("authorization", "")
        seen["url"], seen["key"], seen["body"] = str(request.url), sent_key, json.loads(request.content)
        return anthropic_response([
            {"type": "text", "text": "Checking the folder."},
            {"type": "tool_use", "id": "toolu_1", "name": "list_files", "input": {"directory": "resumes"}},
        ], "tool_use")

    reply = anthropic_provider(handler).generate("SYS", HISTORY, lfa.TOOL_DEFINITIONS)

    assert seen["url"] == "https://mock.test/v1/messages" and "test-key" in seen["key"]
    body = seen["body"]
    assert body["model"] == "claude-haiku-5-5" and body["system"] == "SYS" and body["max_tokens"] == 4096
    assert body["tools"][0]["name"] == "read_file"
    assert body["tools"][0]["input_schema"]["required"] == ["filepath"]
    assert "parameters" not in body["tools"][0]
    assert [m["role"] for m in body["messages"]] == ["user", "assistant", "user"]
    assert body["messages"][2]["content"][1]["is_error"] is True
    assert reply == AssistantMessage(text="Checking the folder.",
                                     tool_calls=[ToolCall("toolu_1", "list_files", {"directory": "resumes"})])


def test_anthropic_parses_a_plain_text_answer():
    reply = anthropic_provider(lambda r: anthropic_response([{"type": "text", "text": "All done."}])).generate("S", HISTORY[:1], [])

    assert reply == AssistantMessage(text="All done.", tool_calls=[])


def test_anthropic_api_errors_become_provider_errors():
    handler = lambda r: httpx.Response(401, json={"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}})

    with pytest.raises(LLMProviderError, match="invalid x-api-key"):
        anthropic_provider(handler).generate("S", HISTORY[:1], [])


# ------------------------------------------------------------------ the whole loop over real SDK parsing
def test_end_to_end_loop_with_a_mocked_openai_endpoint(workspace):
    (workspace / "resumes").mkdir()
    (workspace / "resumes" / "ann.txt").write_text("Ann has 5 years of Python experience.")
    replies = iter([
        openai_response({"content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {
            "name": "search_in_file", "arguments": '{"filepath": "resumes/ann.txt", "keyword": "python"}'}}]}, "tool_calls"),
        openai_response({"content": "Ann has real Python experience."}),
    ])
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return next(replies)

    answer = lfa.FileAssistant(openai_provider(handler), output=lambda s: None).chat("who knows Python?")

    assert answer == "Ann has real Python experience."
    second = bodies[1]["messages"]  # what the LLM was shown on its second call
    assert second[-1]["role"] == "tool" and second[-1]["tool_call_id"] == "c1"
    assert "5 years of Python" in second[-1]["content"]


# ------------------------------------------------------------------ provider selection
@pytest.fixture()
def clean_env(monkeypatch):
    for var in ("LLM_PROVIDER", "LLM_MODEL", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


def test_provider_is_inferred_from_the_api_key(clean_env):
    clean_env.setenv("ANTHROPIC_API_KEY", "k")
    provider = lfa.build_provider()
    assert (provider.name, provider.model) == ("anthropic", lfa.DEFAULT_ANTHROPIC_MODEL)

    clean_env.delenv("ANTHROPIC_API_KEY")
    clean_env.setenv("OPENAI_API_KEY", "k")
    provider = lfa.build_provider()
    assert (provider.name, provider.model) == ("openai", lfa.DEFAULT_OPENAI_MODEL)


def test_explicit_provider_and_model_win(clean_env):
    clean_env.setenv("OPENAI_API_KEY", "k")
    clean_env.setenv("ANTHROPIC_API_KEY", "k")
    clean_env.setenv("LLM_PROVIDER", "anthropic")
    clean_env.setenv("LLM_MODEL", "my-model")

    provider = lfa.build_provider()

    assert (provider.name, provider.model) == ("anthropic", "my-model")
    assert lfa.build_provider("openai", "other").model == "other"


def test_custom_base_url_requires_a_model_but_not_a_key(clean_env):
    clean_env.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    with pytest.raises(lfa.ConfigError, match="LLM_MODEL"):
        lfa.build_provider()

    clean_env.setenv("LLM_MODEL", "llama3")
    provider = lfa.build_provider()  # Ollama needs no real key
    assert (provider.name, provider.model) == ("openai-compatible", "llama3")


def test_missing_keys_and_unknown_provider(clean_env):
    with pytest.raises(lfa.ConfigError, match="OPENAI_API_KEY"):
        lfa.build_provider()
    with pytest.raises(lfa.ConfigError, match="ANTHROPIC_API_KEY"):
        lfa.build_provider("anthropic")
    with pytest.raises(lfa.ConfigError, match="Unknown provider"):
        lfa.build_provider("gemini-native")
