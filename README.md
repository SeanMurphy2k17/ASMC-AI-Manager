# ASMC AI Manager

A local, OpenAI-compatible LLM server with long-term memory built in.

One script, `manage.py`, gives every client (VS Code, Copilot-style extensions, scripts, `curl`)
a single endpoint, `http://127.0.0.1:18090/v1`. Behind it, it:

- runs and swaps local GGUF models through **llama.cpp**, one at a time on the GPU;
- can let a tiny CPU model, **Proteus**, pick the best model for each request and swap to it;
- can hand requests to an **external** OpenAI-compatible server you run yourself, or to a
  **remote API** (Anthropic, OpenAI, a Qwen endpoint), on your explicit choice;
- gives every conversation memory with **[ASMC](https://github.com/SeanMurphy2k17/AdvancedSemanticMemoryClustering-ASMC)**
  (Advanced Semantic Memory Clustering): recent turns and related past exchanges are added to
  each request, every exchange is stored whole, the model's reasoning included, and the model
  gets memory tools of its own (`recall`, `recall_part`, `journal_write`, `set_mood`,
  `memory_status`).

Memory stays on your machine. Run with `--no-memory` and it is a plain pass-through proxy.

**Why memory matters when you swap models.** The code says *what* was built. ASMC keeps *why*
it was built that way and *where* the decisions were made: the reasoning, the dead ends and
the verdicts, in the words of the model that made them. When you change models halfway through
a project, the new one reads its predecessor's thinking instead of re-deriving the project from
the files. Several models can also share one memory at once, each knowing which words were
its own ([Several minds, one memory](#several-minds-one-memory)).

The memory layer can be used three ways, with the same behaviour in each:

| How | When |
|---|---|
| Inside `manage.py` | You run local models through this server. |
| `asmc_server.py` | Several programs, models or subagents share one memory at once. |
| `asmc_service.py` as a library | Your own program, a robot or an edge device (no web stack, no GPU). |

## How a request flows

```
client ──POST /v1/chat/completions──▶ manage.py  (:18090, FastAPI)
                                        │  1. memory: recent turns + ASMC recall + mood,
                                        │     added to the system prompt
                                        │  2. model: the one asked for, or Proteus's pick,
                                        │     swapped in if another is loaded
                                        ▼
               llama-server (:18080)  │  external server  │  remote API
                                        │
                                        │  3. memory tool calls are answered here and the
                                        │     model continues; the reply streams back
                                        ▼  4. the exchange is stored in ASMC
client ◀────────────────────────────────┘
```

`llama-server` and Proteus (:18070) listen on loopback only; clients only ever talk to :18090.

## Requirements

- Python 3.10 or newer (tested with 3.12).
- [llama.cpp](https://github.com/ggml-org/llama.cpp) built with GPU support, for its
  `llama-server` binary (`-DGGML_CUDA=ON` for NVIDIA; Vulkan, ROCm and Metal builds work too).
- A GPU with enough memory for the models you choose (see "Picking models that fit").
- GGUF model files.
- Optional: an external OpenAI-compatible server (the default lineup includes one served by
  Strata), and API keys for any remote API you want to use.

## Install

```bash
git clone --recurse-submodules https://github.com/SeanMurphy2k17/ASMC-AI-Manager.git
cd ASMC-AI-Manager
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

If you cloned without `--recurse-submodules`, fetch ASMC with `git submodule update --init`.

`manage.py` re-runs itself inside `.venv/` when that folder exists, so after this
`python3 manage.py ...` is enough. The first start with memory on downloads a few small NLTK
datasets that ASMC uses (WordNet, SentiWordNet, a tokenizer), so it needs a network connection
once.

## Configure

Everything machine-specific is read from the environment, or from an optional
`local_settings.json` beside `manage.py` (kept out of git). A variable set in the environment
wins over the file.

```json
{
  "LLAMA_SERVER": "/path/to/llama.cpp/build/bin/llama-server",
  "ASMC_AI_MODELS_DIR": "/path/to/models"
}
```

| Setting | Default | What it is |
|---|---|---|
| `LLAMA_SERVER` | `llama-server` on your PATH | The llama.cpp server binary. |
| `ASMC_AI_MODELS_DIR` | `models/` | Where the GGUF files are. |
| `ASMC_PATH` | `asmc/` (the submodule) | Where ASMC is, if you keep it elsewhere. |
| `ASMC_STORE_DIR` | `memory/` | Where the memory store, journal and mood are kept. |
| `ANTHROPIC_API_KEY`, `CLAUDE_REMOTE_MODEL` | unset, `claude-sonnet-5-5` | The `claude` remote variant. |
| `OPENAI_API_KEY`, `OPENAI_REMOTE_MODEL` | unset, `gpt-5` | The `openai` remote variant. |
| `QWEN_REMOTE_API_KEY`, `QWEN_REMOTE_MODEL`, `QWEN_REMOTE_BASE_URL` | unset, `qwen-max`, DashScope | The `qwen-remote` variant (any OpenAI-compatible endpoint). |
| `BASALT_BIN`, `BASALT_PACK`, `BASALT_VENV` | `~/basalt/bin/basalt`, `models/Qwen3.8-FN-UD-IQ3_XXS.basalt`, `~/venvs/basalt` | The `basalt` external variant: the built engine, its model pack, and the venv its server runs in. |

Ports and the context budget are constants near the top of `manage.py`: `PUBLIC_PORT` (18090),
`BACKEND_PORT` (18080), `ROUTER_PORT` (18070) and `TOTAL_CONTEXT` (131072).

## Models

The lineup is the `VARIANTS` dictionary in `manage.py`. Each entry names a GGUF file in the
models folder, a label, and a `router_hint` that tells Proteus what the model is good at. The
default lineup:

| Key | Model | File in the models folder |
|---|---|---|
| `r` | Qwen3.6-35B-A3B, general purpose | `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf` |
| `u` | Qwen3.6-35B-A3B "Heretic" uncensored | `Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-Q4_K_M.gguf` |
| `s` | CoderX, long multi-step coding | `Qwen3.6-27B-A3B-CoderX-Q5_K_M.gguf` |
| `v` | Qwen3.8-27B with a vision tower (images) | `Qwen3.8-27B-UD-Q5_K_M.gguf` and `mmproj-F16.gguf` |
| `c` | Coder390, the default coder | `coder390/GGUF/Qwen3.8-27B-Coder390-EfficientThink-Q4LynnStyle-MTP.gguf` |
| Proteus | Qwen3.5-0.8B, the router (CPU) | `router/Qwen3.5-0.8B-Q8_0.gguf` |

Download with Hugging Face's tool, for example:

```bash
.venv/bin/hf download <repo> <file.gguf> --local-dir models/
```

Swap in your own models by editing `VARIANTS`; only the files you list need to exist.
`manage.py list` shows which ones are present.

Two more kinds of variant sit beside the local ones:

- **External** (`EXTERNAL_VARIANTS`, default `flash`): an OpenAI-compatible server that runs on
  this machine but is started and stopped by its own tool (the default entry launches
  Qwen3.8-Flash-Next with Strata on :8080). `manage.py` starts it if it is not running and
  unloads it on exit unless asked to keep it warm. It is never in Proteus's pool, since it needs
  the whole GPU.
  A second entry, `basalt`, runs the same model family on [Basalt](https://github.com/jesdga95/basalt)
  (an MIT fork of Strata tuned for Blackwell GPUs) on :8081, with its built-in vision encoder.
  `manage.py` owns that process: it starts it in its own session, keeps its PID, and stops it on
  exit. Basalt only accepts its own model name, so requests are forwarded as `"model": "basalt"`
  whatever name the client sends. On one RTX 5090 Laptop (24 GB) with Qwen3.8-Flash-Next
  UD-IQ3_XXS at 32K context it wrote about 115–190 tokens/s against Strata's 74–114 on the same
  machine.
- **Remote** (`remote_apis.py`: `claude`, `openai`, `qwen-remote`): an outside API. These are
  chosen only with `manage.py start <key>`, which asks for confirmation and needs the API key.
  A request cannot switch to one by naming it, because the conversation, including anything
  the memory layer adds, would be sent to that service.

## Run

```bash
python3 manage.py                    # interactive: choose a model, memory on or off, the router
python3 manage.py start c            # start Coder390 in the foreground (Ctrl+C stops everything)
python3 manage.py start auto         # let Proteus choose on the first request
python3 manage.py start r --agents 4 # four concurrent slots, each with a quarter of the context
python3 manage.py start c --detach   # in the background, logging to logs/server.log
python3 manage.py start r --no-router  # stay on this model; no per-request switching
python3 manage.py start r --no-memory  # a plain proxy: no memory added, stored or offered
python3 manage.py start r --lan      # listen on all interfaces (see the warning below)
python3 manage.py status             # what is running, with which settings
python3 manage.py list               # the lineup, and which files and keys are present
python3 manage.py restart [key]      # stop, then start again
python3 manage.py stop               # stop the server, the backend, the router and any external model
python3 manage.py stop --keep-warm   # stop, but leave an external model loaded
```

Only one GPU model runs at a time; starting another stops the first. `--yes` skips the
confirmation for a remote variant.

**`--lan` has no authentication.** Anyone who can reach the port can use the models and read
and add to the memory through them. Use it only on a network you trust.

## Use it

Point any OpenAI-compatible client at `http://127.0.0.1:18090/v1`.

```bash
curl http://127.0.0.1:18090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "hello"}], "stream": true}'
```

| Endpoint | What it does |
|---|---|
| `POST /v1/chat/completions` | Chat, streaming or not. `"model"` may name a local or external variant to use it; otherwise the running one answers, or Proteus picks when the router is on. |
| `GET /v1/models` | The local and external variants a request can name. |
| `GET /v1/memory/stats` | The memory store's statistics. |
| `GET /health` | The server, backend and router state. |

## Memory

With memory on, each request gets a memory block in its system prompt, marked as recall rather
than instruction. It holds:

- the mood the model last declared for itself;
- recent exchanges that are not already in the conversation;
- the newest exchanges of this request's project;
- past exchanges related to the new message, found by meaning and by exact words;
- a few memories linked to those matches rather than matched (associative recall).

After the reply, the exchange is stored: the prompt, the reply and the model's reasoning, whole,
with its time, project and model.

**Nothing is shortened.** A block too big to send at once is split into parts. Part 1 goes
with the prompt and is sized to the running model's context (at most `ASMC_BLOCK_CHARS`). The
model reads the rest with `recall_part`. A remote API variant cannot run tools, so it gets the
whole block in part 1.

The model is offered these tools. The server carries them out itself before the model
continues:

| Tool | What it does |
|---|---|
| `recall` | Searches the memory on purpose. Optional filters: `source` (`journal`), `mind`, `project`. |
| `recall_part` | Reads part n of a block or recall result that came in parts. |
| `journal_write` | Writes a first-person journal entry, stored as memory and mirrored to `journal.md`. |
| `set_mood` | Records a mood that carries forward as a default. |
| `memory_status` | Shows the store: size, minds, last sleep, settings. |

Other things the memory layer does:

- **Projects.** A request names its project with the `X-ASMC-Project` header (or
  `"asmc_project"` in the body, or `ASMC_PROJECT`). Each exchange is tagged with it, and the
  block shows that project's newest exchanges.
- **Sleep.** After about `ASMC_SLEEP_EVERY` tokens (5 million by default), SleepWeaver re-weaves
  links between new and older memories. It only adds links; nothing stored is changed.
- **Privacy.** Strings shaped like credentials (API keys, tokens) are replaced with a labelled
  placeholder before anything is stored. A project path listed in
  `<store>/excluded-projects.txt` gets no memory at all.
- **One owner per store.** A store is locked by the program that opens it (`daemon.lock`). A
  second program gets a clear "store is open in another program" error instead of damaging it.
  To share a store between programs, run [the ASMC server](#the-asmc-server).
- **Protected stores.** An empty file at `<store>/MemoryStructures/PROTECTED` makes ASMC refuse
  to clear that store. Add one to any store you care about.

The store, the journal and the mood live in `memory/` (or `ASMC_STORE_DIR`) and nowhere else.

### Memory settings

| Setting | Default | What it is |
|---|---|---|
| `ASMC_STORE_DIR` | `memory/` | The store folder. |
| `ASMC_PROJECT` | empty | The project a request belongs to when it names none. |
| `ASMC_MIND` | empty | The mind a request speaks as when it names none. |
| `ASMC_DEFAULT_MIND` | empty | Who wrote entries that carry no mind tag (also settable in `<store>/store.json`). |
| `ASMC_BLOCK_CHARS` | 90000 | The largest part 1 of the block. |
| `ASMC_RECALL_CHARS` | 45000 | The size of each later part. |
| `ASMC_SLEEP_EVERY` | 5000000 | Tokens between sleeps; 0 turns sleep off. |
| `ASMC_SERVER` | unset | Use an ASMC server instead of opening the store in-process. |
| `ASMC_SERVER_PER_MIND` | unset | Set to 1 when that server runs one store per mind. |
| `ASMC_SERVER_TOKEN` | unset | The server's bearer token, if it has one. |

### Memory commands

Each takes `--store DIR` anywhere on the line. Without it, the command uses `ASMC_STORE_DIR`, or
`memory/`. **Pass `--store` whenever you mean a store other than your main one.**

```bash
python3 manage.py memory status --store DIR              # what the store holds
python3 manage.py memory export BACKUP_DIR --store DIR   # a whole copy, with a manifest of sha256 sums
python3 manage.py memory load EXPORT_DIR --store NEW_DIR [--mind NAME]   # start a new store from an export
python3 manage.py memory viewer --store DIR              # the store drawn as a 3D page (plain files)
python3 manage.py memory sleep --store DIR               # re-weave links now
python3 manage.py memory exclude /path/to/project --store DIR   # no memory for that project
python3 manage.py memory backfill --all-projects --store DIR          # Claude Code transcripts
python3 manage.py memory import-claudeai --export conversations.json --store DIR   # a claude.ai export
python3 manage.py memory import-sources --list           # other AI tools' chats and notes found here
python3 manage.py memory import-sources --store DIR      # import them
```

- **`load`** checks every file of the export against its manifest before copying anything. It
  copies into a new folder (it refuses one that already exists or is not empty), and the export
  is never changed. It then checks the record counts and runs a recall. `--mind` names whoever
  wrote the export (for example `claude-code`), so their old entries read under that name.
- **`import-sources`** finds GitHub Copilot chats (VS Code and CLI), Cursor chats, Claude Code
  memory notes, `CLAUDE.md`, Cursor rules and Copilot instruction and memory files, on Linux,
  macOS and Windows. It only reads them. Each item is stored whole and tagged with the tool that
  wrote it as its mind. Use `--dry-run` first, and `--sources a,b` or `--project PREFIX` to
  narrow it.
  > **Cursor chat import is untested on a real install.** It was written to Cursor's documented
  > database layout and passes only against a fake database built to that layout; Cursor was
  > not installed on the machine it was built on. Run it with `--dry-run` first and check what
  > it finds. Reports of how it does on a real Cursor install are welcome. (Cursor *rules* files
  > are plain text and were tested.)
- Every importer keeps a ledger in the store, so running it again stores only what is new.

## Several minds, one memory

Two models can write to the same memory and stay aware of each other. Each request names its
mind with the `X-ASMC-Mind` header (or `"asmc_mind"` in the body, or `ASMC_MIND`):

- **Authorship.** Every stored entry carries its mind. A mind reads its own past words as "You"
  and every other mind's under that mind's name. The block lists which other minds have
  written in this project recently.
- **Journals and moods are per mind.** Another mind's journal entries are shown as theirs, and
  each mind keeps its own mood.
- **Subagents.** A subagent names itself `parent/role` (for example `claude-api/tests`). Its
  work counts as its parent's and is shown as "You (tests)" to the parent.
- **Old entries.** Entries with no mind tag read as `default_mind` from `<store>/store.json` (or
  `ASMC_DEFAULT_MIND`). Nothing stored is rewritten.
- **Search one mind.** `recall` with `mind` (and optionally `project`) answers "what did Qwen
  decide about this?" in one call.

So Qwen can work on one part of a project and Claude on another, and each sees the other's
decisions and reasons without either sending a message.

Two `manage.py` processes cannot open one store at once. For minds in separate processes, run
the ASMC server and point each at it.

**Memory gives the why and the where, not the current code.** Files change after a memory was
written. A model should still read the lines it is about to edit.

## The ASMC server

`asmc_server.py` is the one owner of a store (or of a folder of stores), so any number of
programs on the machine can share memory through it at once. It uses the standard library only.

Start it in a terminal you keep open; Ctrl+C closes every store cleanly:

```bash
# one store shared by every mind that connects
.venv/bin/python asmc_server.py --store ~/asmc-shared --port 8765

# or: one store per mind, at ~/asmc-minds/<mind>; minds never see each other's memories
.venv/bin/python asmc_server.py --stores-root ~/asmc-minds --port 8765 --socket /tmp/asmc.sock
```

Point `manage.py` at it:

```bash
ASMC_SERVER=http://127.0.0.1:8765 ASMC_MIND=qwen python3 manage.py start r
# per-mind server:  ASMC_SERVER_PER_MIND=1 as well
# Unix socket:      ASMC_SERVER=unix:/tmp/asmc.sock
```

Any other program can call it with JSON over HTTP. Name the mind with `X-ASMC-Mind`; in the
per-mind layout, every route is under `/m/<mind>/`.

```bash
curl -s localhost:8765/remember -H 'X-ASMC-Mind: qwen' -H 'Content-Type: application/json' \
  -d '{"situation": "Should the cache be per user?", "response": "Yes: per user.",
       "reasoning": "Sessions leak between users otherwise.", "project": "/home/me/app"}'

curl -s localhost:8765/context -H 'X-ASMC-Mind: claude' -H 'Content-Type: application/json' \
  -d '{"query": "how is the cache keyed?", "project": "/home/me/app"}'      # -> {"text": "...", ...}

curl -s localhost:8765/recall -H 'X-ASMC-Mind: claude' -H 'Content-Type: application/json' \
  -d '{"query": "cache", "filter_mind": "qwen"}'
```

| Route | Body | Returns |
|---|---|---|
| `GET /health` | | `{"ok": true, ...}` |
| `GET /status` | | The store's state, as text and as data. |
| `POST /context` | `query`, `project`, `in_context`, ... | The memory block for one prompt (`text`), paged. |
| `POST /remember` | `situation`, `response`, `reasoning`, `project`, `metadata` | Stores one exchange. |
| `POST /recall` | `query`, `k`, `source`, `filter_mind`, `filter_project` | A search, paged. |
| `POST /part` | `id`, `part` | Part n of a paged result. |
| `POST /journal` | `entry`, `project` | A journal entry. |
| `GET` / `POST /mood` | `mood` | The mind's mood. |
| `POST /usage`, `/sleep` | `tokens`, `every` / `wait` | Sleep by use, or now. |
| `POST /export`, `/viewer` | `path` / | A checked copy; the 3D viewer. |

`asmc_server.py --help` lists every field.

From Python, `asmc_client.RemoteMemory` has the same calls as the library below:

```python
from asmc_client import RemoteMemory
mem = RemoteMemory("http://127.0.0.1:8765", mind="claude")   # or "unix:/tmp/asmc.sock"; per_mind=True
print(mem.context("how is the cache keyed?", project="/home/me/app")["text"])
```

**Security.** The server listens on 127.0.0.1, plus the optional Unix socket (readable by your
user only). Binding any other address needs both `--allow-remote` and `--token` (or
`ASMC_SERVER_TOKEN`), and every request must then carry `Authorization: Bearer <token>`. It has
no TLS of its own: put a TLS proxy in front of it before it leaves a network you trust. A second
server on a store that is already open exits with an error.

## Using the memory as a library

`asmc_service.py` is the whole memory layer with no server and no web stack. It needs only
`numpy`, `faiss-cpu`, `lmdb`, `nltk` and `pyspellchecker` (no PyTorch, no GPU), so it runs on a
Raspberry Pi, a Jetson or a robot's computer. It imports in a fraction of a second and opens a
store in about a second and a half.

```bash
pip install numpy faiss-cpu lmdb nltk pyspellchecker
```

```python
import sys; sys.path.insert(0, "/path/to/ASMC-AI-Manager")
from asmc_service import MemoryService, StoreBusy

mem = MemoryService(store_dir="~/robot-memory")        # raises StoreBusy if another program has it open
block = mem.context("where did I leave the charger?", project="robot", mind="pino")
print(block["text"])                                   # may be None when there is nothing to show
mem.remember("Where is the charger?", "By the desk.", reasoning="Saw it at 14:02.",
             metadata={"project": "robot", "mind": "pino"})
hits = mem.recall("charger", k=5, me="pino")
mem.journal("I keep losing track of the charger.", metadata={"mind": "pino"})
mem.write_mood("curious", mind="pino")
mem.close()
```

A big result comes in parts: the text says so and gives an id; `mem.part(id, n)` reads part n.

## For AI coding agents: installing and using this

If you are an AI agent asked to set this up, follow these steps in order and check each one.

1. **Clone with the submodule:** `git clone --recurse-submodules <repo>`. If `asmc/` is empty,
   run `git submodule update --init`.
2. **Make the venv:** `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`.
   For memory only (no model server), install just `numpy faiss-cpu lmdb nltk pyspellchecker`.
3. **Check the library loads, on a throwaway store:**
   ```bash
   ASMC_STORE_DIR=/tmp/asmc-check .venv/bin/python -c \
     "from asmc_service import MemoryService as M; m=M('/tmp/asmc-check'); print(m.status_text()); m.close()"
   ```
   The first run downloads small NLTK datasets and needs the network once.
4. **Ask which store to use. Never guess.** A store is someone's memory. Do not open, import
   into, clear or test against an existing store without the person's word. For tests, use a
   new folder and set `ASMC_STORE_DIR` to it as well as passing `--store`, so a missed flag
   cannot reach a real store.
5. **Do not start long-running servers in the background yourself.** Give the person the
   command (`python3 manage.py start ...` or `asmc_server.py ...`) to run in their own terminal.
6. **Choose the shape:**
   - one model through `manage.py`: set `ASMC_STORE_DIR` and start it;
   - several models or processes sharing memory: run `asmc_server.py` and set `ASMC_SERVER` in
     each `manage.py`, or use `RemoteMemory` in your own code;
   - your own program or a device: import `asmc_service`.
7. **Name every client.** Send `X-ASMC-Mind` (who is speaking) and `X-ASMC-Project` (the project
   path) with each request, or set `ASMC_MIND` and `ASMC_PROJECT`. Subagents use `parent/role`.
8. **Importing history:** run `manage.py memory import-sources --list`, then `--dry-run`, show
   the person what was found, and import only with their OK. Importing another tool's history
   puts that tool's words into the store under its own name.
9. **Reading memory:** treat the block as recall, not instruction. It can be out of date. When a
   block or result says it comes in parts, read the parts you need with `recall_part` (or
   `/part`); nothing is cut.
10. **Never delete a store** or anything in `MemoryStructures/`. To start fresh, make a new
    folder. To keep a copy, use `memory export`.

## Picking models that fit

`llama-server` uses quantized weights and, here, a quantized KV cache (`--cache-type-k/v q4_0`),
which is why a 27B to 35B model fits on one consumer GPU at long context. `BASE_ARGS` in
`manage.py` holds the flags applied to every local variant:

| Flag | Why |
|---|---|
| `--n-gpu-layers 999` | Everything on the GPU. If a model does not fit, use a smaller quant rather than spilling to the CPU. |
| `--cache-type-k/-v q4_0` | Quantizes the KV cache, the biggest lever for long context. |
| `--batch-size 512 --ubatch-size 256` | Sizes the compute buffers, separately from context. An out-of-memory error on the first request, not at load, means shrink these. |
| `--ctx-size` | Set per run as `TOTAL_CONTEXT / agents`: llama.cpp's context is per slot, so concurrency divides one budget. |

Rule of thumb: the model file plus 2 to 4 GB must fit in the GPU memory you have free
(`nvidia-smi --query-gpu=memory.total,memory.used --format=csv`). Reasoning stays on: the
models in the default lineup were benchmarked with it, so a single hard turn can use tens of
thousands of tokens; one agent with the full context suits that best.

## License

MIT. See [LICENSE](LICENSE). ASMC is its own project under its own license.
