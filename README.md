# ASMC AI Manager

Long-term memory for any AI, on your own machine. Run it as a memory server that your models,
agents and programs share, or as a full local LLM server with the memory built in.

## Quick start: a memory server in one command

No model or GPU needed. The memory server runs on its own, so a laptop, a desktop or a
Raspberry Pi can host it for everything else on your network.

It needs git and Python 3.10 or newer. A fresh Ubuntu or Debian install has Python but not git:

```bash
sudo apt install -y git python3-venv
```

Then, in one go (each step runs only if the one before it worked, so a failed clone stops there):

```bash
git clone --recurse-submodules https://github.com/SeanMurphy2k17/ASMC-AI-Manager.git && \
cd ASMC-AI-Manager && \
python3 -m venv .venv && \
.venv/bin/pip install numpy faiss-cpu lmdb nltk pyspellchecker && \
.venv/bin/python asmc_server.py --quick
```

The clone makes the `ASMC-AI-Manager` folder; everything after it runs inside that folder. Later
starts are just `cd ASMC-AI-Manager && .venv/bin/python asmc_server.py --quick`.

It prints the address and a key:

```
  Address:  http://192.168.0.20:8765
  User:     sean
  Key:      9h_sr0hNz...

  The key is shown this once; only its hash is kept. Save it now.
```

Keep that terminal open; Ctrl+C stops the server and closes every store cleanly. Stores live in
`~/asmc-server/` (one per user). The first start downloads a few small NLTK datasets once.

**Use it** from any machine on your network, with the address and key it printed:

```bash
export ASMC_SERVER=http://192.168.0.20:8765
export ASMC_SERVER_TOKEN=<your key>
export ASMC_MIND=sean
export ASMC_SERVER_PER_MIND=1
python3 manage.py start ...           # this repo's LLM server, now using the shared memory
```

From your own Python program:

```python
from asmc_client import RemoteMemory      # one file, standard library only: copy it anywhere
mem = RemoteMemory("http://192.168.0.20:8765", mind="sean", token="<your key>", per_mind=True)
mem.remember("Should the cache be per user?", "Yes, per user.",
             reasoning="Sessions leak between users otherwise.", metadata={"project": "my-app"})
print(mem.context("how is the cache keyed?", project="my-app")["text"])   # the memory block for a prompt
print(mem.recall("cache"))                                                 # a search
```

Or plain HTTP from any language:

```bash
curl -s http://192.168.0.20:8765/m/sean/recall -H 'Authorization: Bearer <your key>' \
  -H 'Content-Type: application/json' -d '{"query": "cache"}'
```

**More options:**

| Command | What it does |
|---|---|
| `asmc_server.py --quick` | Reachable on your network, with a key. |
| `asmc_server.py --quick --local-only` | This machine only. |
| `asmc_server.py --quick --user alice` | Makes a key for someone else, with their own store. If the server is already running, it picks up the new key without a restart. |
| `asmc_server.py --quick --new-key` | Makes a new key if you lost yours. |
| `asmc_server.py --quick --port 9000 --home /srv/asmc` | Another port or storage folder. |

The server has no TLS of its own, so keep it on a network you trust, or put a TLS proxy in front
of it. Every route, the shared-store layout and hosting for many people are in
[The ASMC server](#the-asmc-server).

## The full LLM server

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

**You don't have to download these yourself.** The `python3 manage.py` menu marks anything that
isn't on this machine yet with its size, and when you pick it, it offers to fetch it:

- the model files, from their public Hugging Face repos (resumable, with a disk-space check first);
- llama.cpp's server, built from source into `engines/llama.cpp`, for the GPU when the CUDA compiler
  (`nvcc`) is installed. The build needs `git`, `cmake` and a C++ compiler
  (`sudo apt install -y git cmake build-essential`), plus the CUDA toolkit for the GPU build;
- Basalt for `qwen4`, from its release archive into `engines/`, checked against the release's
  checksum, with its Python packages and Basalt's own `basalt doctor` check. Basalt needs an NVIDIA
  Blackwell GPU (RTX 50-series) as its main card, driver 580+ and Ubuntu 24.04 or newer;
- on any other GPU, picking `qwen4` runs Qwen4 on llama.cpp instead (the `q4` entry): it picks the
  largest of Unsloth's GGUF quants that fits the GPU plus RAM, and llama.cpp keeps what doesn't fit on
  the GPU in RAM. On a 5090 limited to 11 GB of VRAM that gave about 60 tokens/s. Qwen4's GGUF
  quants all carry the same 11.5 GB n-gram (engram) table, so even the smallest needs about 21 GB
  of disk;
- likewise `inkling` runs Inkling 2 Mini on llama.cpp off RTX 50-series (the `ik` entry), starting
  from Unsloth's UD-Q4_K_M (16.6 GB) and going smaller when that doesn't fit. It needs a recent llama.cpp
  (one that knows the looped `inkling2_loop` architecture, as a fresh build does); an older build is
  offered an update and rebuild. On a 5090 limited to 11 GB of VRAM it gave about 21 tokens/s.

Nothing is downloaded or built without a yes. What gets set up is saved in `local_settings.json`.
`manage.py download KEY` does the same without starting a server, and `manage.py list` shows
what's ready.

| Key | Downloaded from |
|---|---|
| `r` | `unsloth/Qwen3.6-35B-A3B-GGUF` |
| `u` | `llmfan46/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-GGUF` |
| `s` | `ManniX-ITA/Qwen3.6-27B-A3B-CoderX-MTP-GGUF` |
| `v` | `unsloth/Qwen3.8-27B-GGUF` |
| `c` | `nerkyor/Qwen3.8-27B-Coder390-EfficientThink-Opus5.5-GPT6Astra-Grok4.7-DSV4Pro-K3-SFT-RLOO-MTP-DFlash2` |
| Proteus | `unsloth/Qwen3.5-0.8B-GGUF` |
| `qwen4` | `jesdga/Qwen4-35B-A3B-Basalt` (pack) and the latest Basalt release, on RTX 50-series |
| `qwen4` elsewhere (`q4`) | `unsloth/Qwen4-35B-A3B-GGUF` |
| `inkling` elsewhere (`ik`) | `unsloth/Inkling-2-Mini-GGUF` |

Swap in your own models by editing `VARIANTS` (and `SOURCES` in `model_setup.py` for the download);
only the files you list need to exist. `flash`, `basalt` and `inkling` run on engines and packs
that are still set up by hand (below).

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
python3 manage.py memory import-chatgpt --export conversations.json --store DIR    # a ChatGPT export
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

### Bringing in your chats from online AI services

Your past conversations with online assistants can go into the memory, so your local model starts
out knowing your projects, your decisions and how you work. The services let you download your
own data; the importers then store each exchange whole, with its date and the conversation's name.

**Supported now: claude.ai and ChatGPT.** Both send an email with a download link. The menus below
were right when this was written, but services move them, so look for "export data" in the
settings if they've moved. The link can expire after a day or so, so download it when it arrives.

| Service | Where to ask for it | What you get | Command |
|---|---|---|---|
| claude.ai | Settings → Privacy → **Export data** | a zip with `conversations.json` | `memory import-claudeai` |
| ChatGPT | Settings → Data controls → **Export data** → Confirm export | a zip with `conversations.json` (and `chat.html`, which isn't needed) | `memory import-chatgpt` |

Then, with `manage.py` stopped (one program writes to a store at a time):

```bash
# 1. Unzip into a folder of its own
mkdir -p ~/ai-exports/chatgpt && unzip ~/Downloads/<the-export>.zip -d ~/ai-exports/chatgpt

# 2. Back up the store first
python3 manage.py memory export ~/asmc-backups/before-import --store DIR

# 3. See what it would store: conversation count, exchange count, size, first and last date
python3 manage.py memory import-chatgpt --export ~/ai-exports/chatgpt/conversations.json --store DIR --dry-run

# 4. Import, then check
python3 manage.py memory import-chatgpt --export ~/ai-exports/chatgpt/conversations.json --store DIR
python3 manage.py memory status --store DIR
```

The claude.ai steps are the same with `import-claudeai` and the claude.ai `conversations.json`.

**What gets stored:**
- **claude.ai:** text, thinking, tool calls and results, and the text of attached files. Images
  and other files are named.
- **ChatGPT:** reply text, code it ran and the output, browsing results, reasoning summaries,
  and named images and files. Every branch is kept, so an edited prompt or a regenerated reply
  is its own exchange. Hidden system messages and the custom-instructions block are not stored.
- Each run keeps a ledger, so you can import a newer export later and only new exchanges are
  added.
- The credential scrubber runs on everything, as with live exchanges.

**Whose words they are.** Imported replies are tagged with the service as their mind
(`claude.ai` or `chatgpt`). A model reading the store sees them as another mind's words, as in
`chatgpt: About 5.36 kg of force at the tip.`, not as things it said itself. If you want your
model to take that history as its own, add `--mind <your model's name>`. That changes who it
thinks it has been, so it is a choice to make on purpose. It can't be undone in place; you'd
re-import into a new store.

**Keep the export private.** It holds everything you ever typed into that service. The import
reads it locally and nothing is sent anywhere; delete the zip when you're done if you don't
want a second copy lying around.

> **The ChatGPT importer is tested only against a sample export** built to the export's known
> layout (branches, code runs, tool output, images, reasoning, hidden messages), not yet a real
> account's download. Run it with `--dry-run` first and check the counts look right. Reports
> are welcome.

**Other services** (Gemini through Google Takeout, Microsoft Copilot, Grok, Perplexity and the
rest) can usually export your data too, but there's no importer for them yet. Each one is a
small converter in the same pattern as `tools/import_chatgpt.py`, and contributions are welcome.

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
user only). Binding any other address needs `--allow-remote` and a token: `--token` (or
`ASMC_SERVER_TOKEN`) for one shared token, or `--tokens` for one per person (below); every request must then carry `Authorization: Bearer <token>`. It has
no TLS of its own: put a TLS proxy in front of it before it leaves a network you trust. A second
server on a store that is already open exits with an error.

### Hosting it for other people

With `--tokens`, each person gets their own token, and that token opens only their own store.

```bash
# add people (prints each token once; the file keeps only a hash of it, mode 600)
python3 asmc_server.py --tokens /srv/asmc/tokens.json --add-user alice
python3 asmc_server.py --tokens /srv/asmc/tokens.json --add-user bob

# run it (here behind a TLS proxy on the same machine, so it stays on 127.0.0.1)
python3 asmc_server.py --stores-root /srv/asmc/stores --tokens /srv/asmc/tokens.json \
    --idle-close 600 --max-store-mb 2048 --rate-per-min 120

# remove someone (their store is left alone; no restart needed)
python3 asmc_server.py --tokens /srv/asmc/tokens.json --remove-user bob
```

Each person points their client at `https://your-host/m/<their name>`. With `manage.py`, set
`ASMC_SERVER=https://your-host`, `ASMC_SERVER_PER_MIND=1`, `ASMC_MIND=<their name>` and `ASMC_SERVER_TOKEN=<their token>`.

| Flag | What it does |
|---|---|
| `--tokens FILE` | Per-person tokens. A token opens only `/m/<name>/...`; that person's subagents (`<name>/<role>`) write to the same store. In the shared layout it fixes which mind they speak as. Whatever a client puts in `metadata`, their entries are stored under their own name. The file is re-read when it changes. |
| `--token` | Still works alongside `--tokens`, as the host's own unrestricted token. |
| `--idle-close SECONDS` | Closes a store nobody has used for that long, and reopens it on the next request. |
| `--max-store-mb N` | Refuses new writes (HTTP 507) once a person's store reaches N MB. Reads keep working. The size is measured at most once a minute, so it's a soft limit. |
| `--rate-per-min N` | Refuses requests over N a minute per person (HTTP 429). |

Token users can't use `/export` or `/viewer`, because those write to a path on the server. Exports
for them are made by the host for now.

Before you host anyone else's memory, tell them plainly:
- where it's stored and who can read it (you, as the host, can);
- how they get a copy;
- how they get it deleted.

Stores aren't encrypted at rest.

**Sizing, measured** on one test server, with no GPU:

| | Measured |
|---|---|
| RAM, server with nothing open | 22 MB |
| RAM, the first store opened | about 300 MB (the libraries, loaded once) |
| RAM, each further small store | about 1.5 MB (30 stores open: 361 MB) |
| RAM, a store with a long-term memory in use | about 100–150 MB more while it's open (600 entries: +105 MB; a real 6,257-entry store: about 455 MB in total) |
| Disk per exchange | about 19 KB at a 7.5 KB average exchange (2.6 times the text); a real heavy store averages 28 KB |
| Time per request, 600-entry store | remember 70 ms, memory block 0.23 s, recall 0.6 s |

So RAM depends on how many people are active at once, which `--idle-close` keeps down. Disk
grows with use: about 15 MB a month for someone chatting 20 times a day, about 60 MB a month for
all-day coding use, plus whatever they import once (2,600 claude.ai exchanges is about 70 MB).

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
   puts that tool's words into the store under its own name. For claude.ai and ChatGPT, the
   person downloads their own export (see "Bringing in your chats from online AI services");
   you run `import-claudeai` or `import-chatgpt` with `--dry-run` first. Don't pass `--mind`
   with their model's name unless they ask for it.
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
