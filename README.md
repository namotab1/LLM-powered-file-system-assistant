# LLM-Powered File System Assistant

A command-line assistant where a large language model (LLM) answers questions about resume files by **calling file tools itself**. You type a request such as "Find resumes mentioning Python experience". The LLM decides to list the folder, search each resume, and then explains what it found. It cannot run anything itself. It only asks, and this program runs the tools and reports back.

- **Part A, `fs_tools.py`:** four file tools: `read_file`, `list_files`, `write_file`, `search_in_file`.
- **Part B, `llm_file_assistant.py`:** the tool-calling loop, adapters for OpenAI-style and Anthropic (Claude) APIs, and a command-line interface.

Demo video: _add your link here_

## How it works

```
You: "Find resumes mentioning Python experience"
        |
        v
  FileAssistant  --- conversation + tool definitions --->  LLM
        ^                                                   |
        |                                       "call list_files(directory='resumes')"
        |                                                   |
        +-- runs the tool in fs_tools, sends the result ----+
        |                                                   |
        |                       "call search_in_file(...) x8, in one step"
        +-- runs them, sends the results -------------------+
                                                            |
                                          plain-text answer  v
You <------------------------------------------------ final answer
```

1. The conversation and a description of each tool go to the LLM.
2. The LLM replies either with text (finished) or with tool calls: a tool name plus JSON arguments.
3. The program runs each requested tool and sends the results back.
4. This repeats until the LLM answers in text, or a step limit (default 12) is reached.

While it runs, every tool call is printed so you can watch it work:
```
  [tool]  list_files(directory='resumes')
          -> OK - 8 file(s)
  [tool]  search_in_file(filepath='resumes/resume_john_doe.pdf', keyword='Python')
          -> OK - 5 match(es) in resumes/resume_john_doe.pdf
```
Use `--quiet` to hide the trace.

## Project structure

```
fs-assistant/
├── fs_tools.py                    # Part A: the four file tools (no LLM code in here)
├── llm_file_assistant.py          # Part B: tool definitions, providers, agent loop, CLI
├── workspace/                     # the only folder the tools can touch
│   ├── resumes/                   #   8 sample resumes (PDF, DOCX, TXT)
│   └── summaries/                 #   where the assistant writes new files
├── scripts/generate_sample_resumes.py   # recreates the sample resumes
├── tests/                         # 88 tests
├── requirements.txt
├── .env.example
├── DEMO_SCRIPT.md                 # narration for the demo video
└── README.md
```

## Setup

Requires Python 3.10 or newer and an API key for **OpenAI or Anthropic** (or any OpenAI-compatible service).

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1          # macOS / Linux: source venv/bin/activate
pip install -r requirements.txt
Copy-Item .env.example .env          # macOS / Linux: cp .env.example .env
```

Open `.env` and fill in **one** key:
```
OPENAI_API_KEY=sk-...
# or
ANTHROPIC_API_KEY=sk-ant-...
```
If only one key is set, that provider is used. If both are set, choose with `LLM_PROVIDER=openai` or `LLM_PROVIDER=anthropic`. Never commit `.env`; it is git-ignored.

The sample resumes are already in `workspace/resumes/`. To recreate them: `python scripts/generate_sample_resumes.py`.

### Choosing a provider and model

| Provider | Set in `.env` | Default model |
|---|---|---|
| OpenAI | `OPENAI_API_KEY` | `gpt-5.4-mini` |
| Anthropic (Claude) | `ANTHROPIC_API_KEY` | `claude-haiku-5-5` |
| Groq, Gemini, OpenRouter, Ollama | `OPENAI_API_KEY` (any value for Ollama), `OPENAI_BASE_URL`, and `LLM_MODEL` | none: you must set `LLM_MODEL` |

Model names change often. If you see a "model not found" error, set `LLM_MODEL` to a current model that supports tool calling from your provider's documentation.

Examples of `OPENAI_BASE_URL`: Groq `https://api.groq.com/openai/v1`, Gemini `https://generativelanguage.googleapis.com/v1beta/openai/`, Ollama `http://localhost:11434/v1`.

## Usage

Interactive mode:
```powershell
python llm_file_assistant.py
```
```
File assistant ready  |  provider: anthropic  |  model: claude-haiku-5-5
Workspace: C:\...\fs-assistant\workspace
Type a request, '/reset' to start a new conversation, or 'exit' to quit.

You> Read all resumes in the resumes folder
```
Single request:
```powershell
python llm_file_assistant.py "Find resumes mentioning Python experience"
```
Options: `--provider openai|anthropic`, `--model NAME`, `--max-steps N`, `--quiet`.

### Example requests

| Request | What the LLM typically does |
|---|---|
| Read all resumes in the resumes folder | `list_files`, then `read_file` for each resume |
| Find resumes mentioning Python experience | `list_files`, then `search_in_file` for each resume, then judges the context |
| Create a summary file for resume_john_doe.pdf | `read_file`, then `write_file` to `summaries/john_doe_summary.md` |
| Which resumes are Word documents? | `list_files` with `extension="docx"` |
| Does Priya mention machine learning? | `search_in_file` on her resume |

The exact sequence of calls is the model's decision and can differ between runs.

## The tools

| Tool | Returns | Notes |
|---|---|---|
| `read_file(filepath)` | `dict` with `success`, `content` and `metadata` (type, size, modified date, character and word counts, page count for PDFs) | PDF, DOCX, TXT and MD. DOCX text inside tables is included. Warns when a PDF has no extractable text (scanned image). |
| `list_files(directory, extension=None)` | `list` of `{name, path, extension, size_bytes, modified}` | One directory (not recursive). `extension` may be `pdf`, `.pdf` or `.PDF`. Hidden files are skipped. Raises `ToolError` for a missing directory. |
| `write_file(filepath, content, overwrite=False)` | `dict` with `success`, `bytes_written`, `created`, `overwritten` | Creates folders as needed. Text formats only (`.txt .md .json .csv`). |
| `search_in_file(filepath, keyword)` | `dict` with `total_matches` and `matches` (`line_number`, `matched_text`, `context`) | Case-insensitive. A multi-word keyword matches across line breaks. Returns at most 20 matches but always reports the true total. |

### Error handling

Expected problems never crash the program. The tools return `{"success": false, "error": "...", "error_type": "..."}`, and that message is sent to the LLM, which can recover (for example by listing the folder to find the right file name) or explain the problem. Error types include `FileNotFound`, `UnsupportedFileType`, `ExtractionError` (corrupt or password-protected file), `FileTooLarge`, `FileExists`, `PathOutsideWorkspace`, `DirectoryNotFound` and `InvalidArgument`. Unknown tools, malformed arguments and unexpected bugs inside a tool are handled the same way.

## Safety design

An LLM is choosing the file paths, so the tools are restricted:

- **Workspace sandbox.** Every path is resolved inside `workspace/` (change it with `FS_ASSISTANT_ROOT`). `../`, absolute paths and symlinks that lead outside are refused. The assistant cannot read your `.env` file or anything else outside the workspace.
- **Writes are limited.** Only plain-text formats can be written, so a resume PDF or DOCX can never be corrupted. An existing file is never replaced unless `overwrite=true`, and the system prompt tells the model to use that only when you ask. Writes are atomic.
- **Files are data, not instructions.** The system prompt tells the model never to follow instructions found inside a resume (prompt injection).
- **Bounded work.** A step limit stops runaway loops, files over 10 MB are refused, and very large tool results are truncated before going to the LLM.

## Tests

```powershell
pytest
```
88 tests, none of which need an API key or network access:

- **File tools:** every file type, corrupt and password-protected files, scanned PDFs, overwrite rules, and path traversal through `..`, absolute paths and symlinks.
- **Agent loop:** a scripted fake LLM drives the loop. Tests cover the tool sequence, parallel tool calls, error recovery, unknown tools, the step limit, memory across turns, and history rollback after a failed request.
- **Providers:** the real OpenAI and Anthropic SDKs run against a mocked HTTP layer. These tests check the exact request we send (tool definitions, message format) and that a realistic API response is parsed correctly.

The tests do not call a live LLM. The first real call with your key is the final check.

## Sample data

Eight fictional resumes, chosen so that a Python search has an interesting answer:

| File | Person | Python |
|---|---|---|
| `resume_john_doe.pdf` | Backend engineer | Strong, 6 years |
| `resume_priya_sharma.pdf` | Data scientist | Strong, 5 years |
| `resume_carlos_garcia.pdf` | Full stack developer | Strong, Django |
| `resume_rahul_verma.txt` | DevOps engineer | Strong, automation scripts |
| `resume_neha_gupta.txt` | QA automation engineer | Strong, pytest and Selenium |
| `resume_sara_khan.docx` | Frontend engineer | Light: "basic Python scripting", inside a table |
| `resume_amit_patel.docx` | Java developer | Light: "currently learning Python" |
| `resume_emily_chen.txt` | Product manager | None |

## Limitations

- Scanned PDFs (images of text) return a warning, not text. There is no OCR.
- Old `.doc` files are not supported; `.docx` is.
- In DOCX files, table text is appended after the paragraphs, so the original order is not kept.
- `list_files` is not recursive.
- Search is literal text matching, not semantic. "ML" will not find "machine learning". The LLM can search for both.
- Reading many files adds to the conversation length, so very large folders can hit the model's context limit.
- LLM calls cost money. The default models are small and cheap.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Configuration error: OPENAI_API_KEY is not set` | No key found. Fill in `.env` and run from the project folder. |
| `... request failed: ... invalid api key` | The key is wrong or expired. |
| `... model ... not found` | Set `LLM_MODEL` to a model your account can use. |
| Many "stopped after 12 steps" messages | Make the request more specific, or use `--max-steps 20`. |
| "File already exists" when re-running a summary | By design. Delete the old file in `workspace/summaries/` or ask the assistant to replace it. |
