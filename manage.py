#!/usr/bin/env python3
"""Manager + memory-augmented server for local Qwen3.6-35B-A3B variants.

This script IS the thing clients (Copilot included) connect to -- it serves
one OpenAI-compatible endpoint on :18090 with ASMC semantic memory built in,
and supervises llama-server as an internal-only backend child on :18080.
There is no separate proxy process; ASMC is a library here, not a server.

Proteus, a tiny always-on CPU router, picks a variant per request and swaps
the GPU backend to match -- pass --no-router on start/restart to disable
that and stay on whichever variant you started. Pass --no-memory to run as
a plain stateless proxy: no ASMC injection, storage, or memory tools. Pass
--lan to bind the public :18090 server to all interfaces so other machines
on your network can use it (the backend/router/Strata stay loopback-only).
The interactive prompt asks about both. Ctrl+C (and `stop`) tear everything
down including Strata, so no model is left loaded; `restart flash` keeps it
warm since it's about to be reused, and `stop --keep-warm` does so on demand.

Run with no arguments for an interactive prompt (pick a variant, it boots).
Or use subcommands directly: start [key], stop, restart [key], status, list.
Foreground by default (Ctrl+C stops everything cleanly); --detach backgrounds it.
"""
import argparse
import asyncio
import contextvars
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid
import urllib.request
from datetime import datetime, timezone

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Machine-specific settings, kept out of the repository: an optional local_settings.json beside
# this file, e.g. {"LLAMA_SERVER": "/path/to/llama.cpp/build/bin/llama-server"}. Any of the
# environment variables below can go there; a variable set in the environment wins.
_LOCAL_SETTINGS = os.path.join(BASE_DIR, "local_settings.json")
if os.path.exists(_LOCAL_SETTINGS):
    with open(_LOCAL_SETTINGS) as _f:
        for _k, _v in json.load(_f).items():
            os.environ.setdefault(_k, str(_v))
# Where the GGUF files live. Override with ASMC_AI_MODELS_DIR to keep them elsewhere.
MODELS_DIR = os.environ.get("ASMC_AI_MODELS_DIR") or os.path.join(BASE_DIR, "models")
_VENV_DIR = os.path.join(BASE_DIR, ".venv")
if os.path.isdir(_VENV_DIR) and os.path.realpath(sys.prefix) != os.path.realpath(_VENV_DIR):
    venv_python = os.path.join(_VENV_DIR, "bin", "python3")
    os.execv(venv_python, [venv_python] + sys.argv)

# Imports httpx itself -- must come after the venv re-exec guard above, same
# reason the fastapi/uvicorn imports further down do: under the system
# python (before re-exec), httpx/remote_apis's own import of it may not be
# installed at all, and we want the re-exec to happen first.
import remote_apis  # noqa: E402
import inline_tools  # noqa: E402
import model_setup  # noqa: E402

# Memory tools inside the thinking (inline_tools.py, 2026-12-06): on a backend marked "inline_tools", recall,
# journal_write and set_mood are JSON lines the model writes while it thinks, answered in place, instead of whole
# tool turns. INLINE_TOOLS=1 (environment or local_settings.json) switches it on.
INLINE_TOOLS = os.environ.get("INLINE_TOOLS", "0") == "1"

LOG_DIR = os.path.join(BASE_DIR, "logs")
STATE_FILE = os.path.join(LOG_DIR, "current.json")
PID_FILE = os.path.join(LOG_DIR, "server.pid")
# Written by stop_current() right before it signals the running server, read
# and deleted by that server's _shutdown(): names the external variant key
# (or "*") to leave warm instead of unloading -- i.e. "you're about to be
# restarted/reused, don't pay the reload". Absent = tear everything down.
KEEP_WARM_FILE = os.path.join(LOG_DIR, "keep_warm")
LOG_FILE = os.path.join(LOG_DIR, "server.log")
# The llama.cpp server binary: LLAMA_SERVER if set, else `llama-server` on PATH.
LLAMA_SERVER = os.environ.get("LLAMA_SERVER") or shutil.which("llama-server") or "llama-server"
STRATA_BIN = "strata"  # resolved via PATH, same as running it by hand
HOST = "127.0.0.1"
PUBLIC_PORT = 18090   # what clients (Copilot, curl) connect to -- memory-augmented
BACKEND_PORT = 18080  # llama-server itself, internal only, never exposed to clients
BACKEND_BASE_URL = f"http://{HOST}:{BACKEND_PORT}"

# Always-on CPU classifier that picks a variant per request -- see the
# "smart loader" section below. Separate port/process from BACKEND_PORT,
# never swapped, never touches VRAM (--n-gpu-layers 0), so it never competes
# with whatever big GPU variant is currently loaded.
#
# Named Proteus -- the shapeshifting sea god -- because its only job is to
# take whatever form (variant) the moment calls for, within whatever this
# machine's VRAM actually allows right now. Purely cosmetic (shows up in
# logs and in the "model" field of its own completion requests), but it's
# the one piece of this stack that isn't a fixed downloaded model identity.
ROUTER_NAME = "Proteus"
ROUTER_PORT = 18070
ROUTER_BASE_URL = f"http://{HOST}:{ROUTER_PORT}"
ROUTER_MODEL_PATH = os.path.join(MODELS_DIR, "router", "Qwen3.5-0.8B-Q8_0.gguf")
ROUTER_ARGS = ["--n-gpu-layers", "0", "--ctx-size", "2048", "--parallel", "1"]

# Independent memory store -- ASMC otherwise stores beside its own module, so two
# programs using the same ASMC checkout would share one store. Setting
# ASMC_STORE_DIR keeps this server's memory in its own folder (memory/ here).
os.environ.setdefault("ASMC_STORE_DIR", os.path.join(BASE_DIR, "memory"))

# Total context budget proven to fit fully on a 24.5GB GPU with zero CPU
# offload at --parallel 1. llama.cpp's --ctx-size is PER SLOT, not shared, so
# each extra concurrent agent needs its own full copy of that cost -- the only
# way to add concurrency within the same VRAM budget is to divide this total
# across slots (e.g. 4 agents -> ~32K context each instead of 1 agent -> 131K).
TOTAL_CONTEXT = 131072

# Quantized KV cache and trimmed batch/ubatch (compute buffers don't scale
# with context, so this headroom matters regardless of --ctx-size or slot
# count).
#
# Reasoning is left ON (no --reasoning off) -- this model family's benchmarked
# capability (e.g. Coder390's LCB 90/100 vs. 83/100 stock) was measured WITH
# reasoning; turning it off trades that capability away. Expect single turns
# to burn 20-40k+ tokens of thinking on harder problems -- budget context
# accordingly (favor n_agents=1 for the full TOTAL_CONTEXT window rather than
# splitting it across concurrent slots).
BASE_ARGS = [
    "--n-gpu-layers", "999",
    "--cache-type-k", "q4_0", "--cache-type-v", "q4_0",
    "--batch-size", "512", "--ubatch-size", "256",
]

# Add more variants here as you find/download more fine-tunes for other tasks.
# Each just needs a model_path; override ctx/cache/batch via extra_args if a
# given file needs different headroom (see BASE_ARGS comment above).
VARIANTS = {
    "r": {
        "label": "Regular (official Qwen3.6-35B-A3B) (llama.cpp)",
        "router_hint": (
            "Qwen3.6-35B-A3B Regular, the general-purpose default. A mixture-of-experts "
            "model good at everyday conversation, writing, brainstorming, research-style "
            "explanations, and general knowledge questions. Has no special coding, "
            "uncensoring, or vision tuning -- use it for anything that does not "
            "specifically need one of the other specialists."
        ),
        "model_path": os.path.join(MODELS_DIR, "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"),
    },
    "u": {
        "label": "Uncensored (Heretic, Native-MTP-Preserved) (llama.cpp)",
        "router_hint": (
            "Heretic Native-MTP-Preserved Uncensored, the same 35B-A3B base but abliterated "
            "so it will not refuse or soften mature, explicit, violent, or otherwise "
            "restricted content. Use it for uncensored creative writing, roleplay, or any "
            "request the regular model would decline or sanitize."
        ),
        "model_path": os.path.join(
            MODELS_DIR,
            "Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-Q4_K_M.gguf",
        ),
    },
    "s": {
        "label": "Coder (CoderX, pruned 27B long-horizon coding specialist) (llama.cpp)",
        "router_hint": (
            "CoderX, a pruned 27B coding specialist built for long-horizon, multi-step "
            "development work: planning and carrying out changes that span many files or "
            "many steps of an ongoing project, not just a single snippet. Use it when the "
            "user describes a big, sustained coding effort rather than a quick one-off "
            "question."
        ),
        "model_path": os.path.join(
            MODELS_DIR,
            "Qwen3.6-27B-A3B-CoderX-Q5_K_M.gguf",
        ),
    },
    "v": {
        "label": "Vision (Qwen3.8-27B dense, UD-Q5_K_M, image input) (llama.cpp)",
        "router_hint": (
            "Vision, a 27B dense model that actually loads a vision tower alongside its "
            "text weights, so it is the only variant that can see. Use it whenever the "
            "user has attached an image, screenshot, or diagram, or is asking about "
            "visual content specifically."
        ),
        "model_path": os.path.join(MODELS_DIR, "Qwen3.8-27B-UD-Q5_K_M.gguf"),
        # Dense model (no MoE headroom trick), plus a vision tower loaded
        # alongside the weights -- less VRAM slack than the other variants,
        # so this one gets BASE_ARGS plus the mmproj file for image input.
        "extra_args": BASE_ARGS + [
            "--mmproj", os.path.join(MODELS_DIR, "mmproj-F16.gguf"),
        ],
    },
    "c": {
        "label": "Coder390 (Qwen3.8-27B dense, Q4LynnStyle, MTP-tuned coding specialist) (llama.cpp)",
        "router_hint": (
            "Coder390, a 27B dense coding specialist distilled from multiple strong "
            "teacher models, with reasoning trimmed for efficiency and speculative "
            "decoding for speed, benchmarking noticeably above stock on coding "
            "benchmarks. This is the default go-to coder for single-turn code writing, "
            "debugging bugs and errors, explaining, and refactoring -- prefer it over "
            "CoderX unless the task is explicitly described as a big multi-session "
            "project."
        ),
        "model_path": os.path.join(
            MODELS_DIR, "coder390",
            "GGUF", "Qwen3.8-27B-Coder390-EfficientThink-Q4LynnStyle-MTP.gguf",
        ),
    },
}

# Qwen4-35B-A3B on llama.cpp, for machines whose GPU can't run Basalt (anything before RTX 50-series).
# Picking `qwen4` there lands here. Unsloth's GGUF comes in two parts; llama-server is given the first.
# No --n-gpu-layers: llama.cpp's --fit (on by default) then decides how much goes on the GPU and keeps
# the rest of the experts in RAM, so a 12 GB card runs it. model_setup.py picks the quant that fits.
QWEN4_GGUF = os.environ.get("QWEN4_GGUF") or os.path.join(
    MODELS_DIR, "qwen4-gguf", "UD-IQ4_XS", "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
# Only offered where it's needed (or already downloaded), so Proteus never routes to a missing file.
if os.path.exists(QWEN4_GGUF) or not model_setup.basalt_can_run()[0]:
  VARIANTS["q4"] = {
    "label": "Qwen4-35B-A3B (GGUF, llama.cpp; what qwen4 runs on without an RTX 50-series GPU)",
    "router_hint": (
        "Qwen4-35B-A3B, the newest general model: strong at reasoning, coding, writing and tool use. "
        "Use it for hard or long tasks where the best answer matters more than speed."
    ),
    "model_path": QWEN4_GGUF,
    "extra_args": ["--cache-type-k", "q4_0", "--cache-type-v", "q4_0",
                   "--batch-size", "512", "--ubatch-size", "256"],
  }

# Inkling 2 Mini on llama.cpp, for machines whose GPU can't run Basalt: picking `inkling` there lands
# here. Unsloth's GGUF, one file; model_setup.py picks the quant (from UD-Q4_K_M down) and makes sure
# the llama.cpp build knows its looped architecture (inkling2_loop, in llama.cpp master). No
# --n-gpu-layers, so --fit keeps what doesn't fit on the GPU in RAM, as for q4.
INKLING_GGUF = os.environ.get("INKLING_GGUF") or os.path.join(
    MODELS_DIR, "inkling-gguf", "Inkling-2-Mini-UD-Q4_K_M.gguf")
if os.path.exists(INKLING_GGUF) or not model_setup.basalt_can_run()[0]:
  VARIANTS["ik"] = {
    "label": "Inkling 2 Mini (GGUF, llama.cpp; what inkling runs on without an RTX 50-series GPU)",
    "router_hint": (
        "Inkling 2 Mini (Thinking Machines), 26B MoE with 5B active: strong at coding, agentic tool use "
        "and search. Use it for coding and multi-step tool work."
    ),
    "model_path": INKLING_GGUF,
    "extra_args": ["--cache-type-k", "q4_0", "--cache-type-v", "q4_0",
                   "--batch-size", "512", "--ubatch-size", "256"],
  }

# Variants whose process lifecycle is NOT owned by this script -- each is an
# already-running, OpenAI-compatible server on this same machine, started
# and stopped separately (e.g. `strata launch` / `strata launch --stop`).
# Kept OUT of Proteus's routable pool for the same structural reason remote
# variants are (see remote_apis.py): manage.py can't safely auto-swap into
# something it doesn't control the lifecycle of. It's also VRAM-exclusive
# with every VARIANTS entry on a single GPU -- Qwen3.8-Flash-Next alone fills
# nearly the whole card, so running it and a local variant at once will OOM
# whichever loads second. Select it explicitly with `manage.py start flash`.
# Basalt's locations (machine-specific: set them in the environment or local_settings.json).
# BASALT_BIN is the built `bin/basalt`; BASALT_PACK the .basalt model pack; BASALT_VENV the
# Python venv its server needs (installed from basalt's requirements.txt).
BASALT_BIN = os.environ.get("BASALT_BIN") or os.path.expanduser("~/basalt/bin/basalt")
BASALT_PACK = os.environ.get("BASALT_PACK") or os.path.join(MODELS_DIR, "Qwen3.8-FN-UD-IQ3_XXS.basalt")
BASALT_VENV = os.environ.get("BASALT_VENV") or os.path.expanduser("~/venvs/basalt")
# Inkling 2 Mini on Basalt's inkling2 engine (upstream from 2026-11-20). Its own build, so the
# Flash-Next "basalt" entry keeps the build it was measured on: INKLING_BASALT_BIN is a Basalt
# built with -DBASALT_MODELS including inkling2; INKLING_PACK the pack convert.py writes from
# the official checkpoint (tools/convert/convert.py --checkpoint DIR).
INKLING_BASALT_BIN = os.environ.get("INKLING_BASALT_BIN") or os.path.expanduser("~/basalt-next/bin/basalt")
INKLING_PACK = os.environ.get("INKLING_PACK") or os.path.join(MODELS_DIR, "Inkling-2-Mini-NVFP4-MX8.basalt")
# Qwen4-35B-A3B (Qwen, Apache-2.0, released 2026-12-03) on Basalt's qwen4exp engine. Its own
# build (upstream main of 2026-12-03, the first with the model's widths), so the Flash-Next and
# Inkling entries keep the builds they were measured on. QWEN4_PACK is the pack convert.py
# writes from Unsloth's UD-IQ4_XS GGUF (~/models/qwen4-35b/convert_no_nextn.py: the GGUF carries the
# drafter as a 41st layer, which Basalt's GGUF path does not take yet, so it runs without drafting).
# UD-Q4_K_XL does not run: its Q5_K expert down projections have no Basalt GPU kernel.
# 2026-12-06: moved to Basalt's own published pack (jesdga/Qwen4-35B-A3B-Basalt, NVFP4 experts, int8
# dense, MTP + DFlash 2 drafters, shipped expert profile) on a build of upstream main 29b8870c7 in
# ~/basalt-qwen4-nvfp4. The old build and IQ4_XS pack are kept: QWEN4_BASALT_BIN=~/basalt-qwen4/bin/basalt
# QWEN4_PACK=~/models/qwen4-35b/Qwen4-35B-A3B-UD-IQ4_XS.basalt runs them again.
QWEN4_BASALT_BIN = os.environ.get("QWEN4_BASALT_BIN") or os.path.expanduser("~/basalt-qwen4-nvfp4/bin/basalt")
QWEN4_PACK = os.environ.get("QWEN4_PACK") or os.path.expanduser("~/models/qwen4-35b/nvfp4/Qwen4-35B-A3B-NVFP4.basalt")

EXTERNAL_VARIANTS = {
    "flash": {
        "label": "Qwen3.8-Flash-Next (UD-IQ4_XS, ~180B/10-of-512 MoE + MTP) (strata)",
        "base_url": "http://127.0.0.1:8080",
        # Relaunched at 128K (131072) to match the local variants' context,
        # specifically so ASMC's memory injection behaves consistently
        # everywhere instead of needing special-casing -- Strata's own
        # default for this quant/card was a much smaller 32K, which a full
        # memory injection blew straight through (confirmed: hard 400,
        # prompt alone exceeded the window). Keep this in sync with
        # whatever --context `strata launch` actually used; the
        # memory_char_budget() trimming logic in chat_completions stays on
        # regardless as a safety net, it just won't normally trigger now.
        "context": 131072,
        # Used by launch_external() to boot this if it isn't already up --
        # verified via `strata launch --plan` before ever running for real.
        # --context derived from TOTAL_CONTEXT so it can't drift out of sync
        # with the "context" value above.
        "launch_args": [
            "--model", "ud-iq4_xs", "--family", "unsloth",
            "--context", f"{TOTAL_CONTEXT // 1024}k",
            "--vision", "gpu", "--tune", "skip",
            "--access", "local", "--port", "8080",
            "--yes", "--no-tui",
        ],
        # Used by unload_external() -- run on every Ctrl+C / `stop` unless a
        # restart of this same variant (or `stop --keep-warm`) says to keep it.
        "stop_args": ["launch", "--stop"],
    },
    # Basalt (github.com/jesdga95/basalt, an MIT fork of Strata tuned for
    # Blackwell), built in ~/basalt. Same model family as "flash" but Unsloth's
    # UD-IQ3_XXS pack. Measured on this laptop 2026-11-23, cold start, temp 0:
    # prose 115 t/s, code 148, JSON 178; 16K prompt read in 5.9 s; 20.4 GiB on
    # the GPU + 31.3 GiB RAM, n-gram table read from the SSD. Basalt has no
    # `launch --stop`, so manage.py owns the process: started in its own
    # session, its PID kept in "pidfile", stopped by signalling that group.
    # Port 8081 so its /health can never be mistaken for Strata's on 8080.
    # --alias basalt, and "served_model" makes manage.py forward {"model": "basalt"}
    # whatever name the client sent: unlike Strata and llama.cpp, Basalt refuses an
    # unknown model name with a 404 (model_not_found).
    "basalt": {
        "label": "Qwen3.8-Flash-Next (UD-IQ3_XXS, MTP drafting) (basalt)",
        "engine": "basalt",
        "served_model": "basalt",
        "base_url": "http://127.0.0.1:8081",
        "context": 131072,
        "launch_cmd": [
            BASALT_BIN, "serve",
            "--model", BASALT_PACK,
            "--alias", "basalt",
            "--max-context", str(TOTAL_CONTEXT), "--kv", "int8",
            # The pack carries its own vision encoder (vision/mmproj). "dynamic"
            # borrows expert-cache slots only while reading an image: no standing VRAM.
            "--vision", "dynamic",
            "--host", "127.0.0.1", "--port", "8081",
            # Coding clients ask for a large reply cap (64K). Late in a long
            # conversation prompt + cap passes the context: shrink the cap to
            # what is left instead of refusing the request with a 400.
            "--fit-max-tokens",
            # Qwen's thinking-mode sampling, for clients that send none (Basalt's
            # own default is 1.0). Greedy (0) makes thinking models stall/loop.
            "--temperature", "0.6", "--top-p", "0.95",
        ],
        "launch_cwd": os.path.dirname(os.path.dirname(BASALT_BIN)),
        # basalt's server is Python: it needs its own venv (jinja2 etc.) first on PATH.
        "launch_path_prepend": os.path.join(BASALT_VENV, "bin"),
        "pidfile": os.path.join(os.path.dirname(os.path.abspath(__file__)), "basalt.pid"),
        "log": os.path.join(os.path.dirname(os.path.abspath(__file__)), "basalt.log"),
    },
    # Inkling 2 Mini (Thinking Machines, Apache-2.0) on Basalt: the release's NVFP4/MXFP8
    # experts bit for bit, DSpark drafting (the target checks every draft, so the output is
    # plain decoding's). Port 8082, beside "basalt" on 8081 and Strata on 8080. FP8 KV
    # (16 KiB a position); experts the context crowds off the card run on the CPU and come
    # back as room allows. Temperature 1.0 is the release's generation_config.
    "inkling": {
        "label": "Inkling 2 Mini (NVFP4-MX8, DSpark drafting) (basalt)",
        "engine": "basalt",
        "served_model": "inkling",
        "base_url": "http://127.0.0.1:8082",
        "context": 131072,
        "launch_cmd": [
            INKLING_BASALT_BIN, "serve",
            "--model", INKLING_PACK,
            "--alias", "inkling",
            "--max-context", str(TOTAL_CONTEXT), "--kv", "fp8",
            "--vision", "dynamic",
            "--host", "127.0.0.1", "--port", "8082",
            "--fit-max-tokens",
            "--temperature", "1.0",
        ],
        "launch_cwd": os.path.dirname(os.path.dirname(INKLING_BASALT_BIN)),
        "launch_path_prepend": os.path.join(BASALT_VENV, "bin"),
        "pidfile": os.path.join(os.path.dirname(os.path.abspath(__file__)), "inkling.pid"),
        "log": os.path.join(os.path.dirname(os.path.abspath(__file__)), "inkling.log"),
    },
    # Qwen4-35B-A3B on Basalt: 35B total / 3B active (256 experts, top 8 + shared), Gated
    # DeltaNet and Qwen Sparse Attention layers, the n-gram table in RAM. Port 8083, beside
    # basalt 8081 and inkling 8082. Basalt marks this shape "not validated on real weights"
    # (docs/models/qwen4-moe.md): check its answers before trusting its speed. Sampling is the
    # model card's thinking mode (temperature 1.0, top-p 0.95). Needs the placeholder expert
    # profile ~/basalt-qwen4/data/profiles/qwen4exp-40x256.prof (none ships yet). Measured on
    # this laptop 2026-12-04, temp 0, no drafting, every expert in VRAM: prose 110 t/s, code
    # 106, JSON 104; prompt read 3,950 t/s at 4K and 4,440 t/s at 16K.
    # 2026-12-06, the NVFP4 pack, DFlash 2 drafting (the default on one card), n-gram table read from
    # the SSD: prose 148 t/s, code 251, JSON 222; prompt read 7,700 t/s at 4K and 8,520 at 16K.
    # --ple-io ram was slower here (6,950 at 16K) and takes 11 GiB of RAM; --drafter mtp runs out of
    # VRAM capturing its verify windows at 131072.
    "qwen4": {
        "label": "Qwen4-35B-A3B (NVFP4, DFlash 2) (basalt)",
        "engine": "basalt",
        "served_model": "qwen4",
        "base_url": "http://127.0.0.1:8083",
        # raw /v1/completions + session cache + Qwen4's encoder: memory tools can run inside the thinking
        # (inline_tools.py), switched on with INLINE_TOOLS=1.
        "inline_tools": True,
        "context": 131072,
        "launch_cmd": [
            QWEN4_BASALT_BIN, "serve",
            "--model", QWEN4_PACK,
            "--alias", "qwen4",
            "--max-context", str(TOTAL_CONTEXT), "--kv", "int8",
            "--vision", "dynamic",
            "--host", "127.0.0.1", "--port", "8083",
            "--fit-max-tokens",
            "--temperature", "1.0", "--top-p", "0.95",
        ],
        "launch_cwd": os.path.dirname(os.path.dirname(QWEN4_BASALT_BIN)),
        "launch_path_prepend": os.path.join(BASALT_VENV, "bin"),
        "pidfile": os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen4.pid"),
        "log": os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen4.log"),
    },
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s [manage] %(message)s")
log = logging.getLogger("manage")


# --- state / pid helpers -------------------------------------------------

def read_state():
    if not os.path.exists(STATE_FILE):
        return None
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except (ValueError, OSError):
        return None


def write_state(key, n_agents, ctx_per_agent, router_enabled=True, is_remote=False, is_external=False,
                memory_enabled=None, lan=None):
    # memory_enabled/lan are per-session choices that never change after
    # boot, so the live-swap callers (ensure_variant/ensure_external) don't
    # need to thread them through -- None means "whatever this session was
    # started with".
    if memory_enabled is None:
        memory_enabled = backend_state.memory_enabled
    if lan is None:
        lan = backend_state.lan
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(STATE_FILE, "w") as f:
        json.dump({
            "key": key, "n_agents": n_agents, "ctx_per_agent": ctx_per_agent,
            "router_enabled": router_enabled, "is_remote": is_remote, "is_external": is_external,
            "memory_enabled": memory_enabled, "lan": lan,
        }, f)


def clear_state():
    if os.path.exists(STATE_FILE):
        os.remove(STATE_FILE)


def read_pid():
    if not os.path.exists(PID_FILE):
        return None
    try:
        with open(PID_FILE) as f:
            pid = int(f.read().strip())
    except (ValueError, OSError):
        return None
    try:
        os.kill(pid, 0)
    except OSError:
        return None
    return pid


def backend_health_ok(timeout=1):
    try:
        with urllib.request.urlopen(f"{BACKEND_BASE_URL}/health", timeout=timeout):
            return True
    except Exception:
        return False


def public_health_ok(timeout=1):
    try:
        with urllib.request.urlopen(f"http://{HOST}:{PUBLIC_PORT}/health", timeout=timeout):
            return True
    except Exception:
        return False


def external_health_ok(key, timeout=2):
    """Strata's /health returns {"status": "ok", ...}, not the bare 200
    llama-server gives -- still just needs to respond, but check the body
    isn't an error shape rather than assuming any 200 means healthy."""
    try:
        with urllib.request.urlopen(f"{EXTERNAL_VARIANTS[key]['base_url']}/health", timeout=timeout) as resp:
            return json.loads(resp.read()).get("status") == "ok"
    except Exception:
        return False


def lan_ip() -> str | None:
    """This machine's LAN IPv4, for the startup banner when --lan is on.
    The UDP-connect trick picks the interface that routes outward without
    sending anything; falls back to None if there's no route at all."""
    import socket
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return None


def router_health_ok(timeout=1):
    try:
        with urllib.request.urlopen(f"{ROUTER_BASE_URL}/health", timeout=timeout):
            return True
    except Exception:
        return False


# --- backend process management (startup AND live router-triggered swaps) -

class BackendState:
    """Mutable, in-process record of the currently running GPU backend --
    separate from the on-disk STATE_FILE (which is for cross-process status/
    stop from another terminal). `lock` serializes swap attempts so two
    concurrent requests that disagree on the variant don't both try to kill
    and relaunch the backend at once."""
    def __init__(self):
        self.proc = None
        self.key = None
        self.n_agents = 1
        self.router_enabled = True
        self.is_remote = False
        self.is_external = False
        self.memory_enabled = True
        self.lan = False
        self.lock = asyncio.Lock()


backend_state = BackendState()


def launch_backend(key, n_agents):
    """Spawn the GPU backend for `key` and block until it's healthy. Used
    both at startup and for live router-triggered swaps -- raises instead of
    exiting so a failed swap doesn't take the whole server down with it."""
    variant = VARIANTS[key]
    model_path = variant["model_path"]
    if not os.path.exists(model_path):
        raise RuntimeError(f"Model file not found: {model_path}")

    ctx_per_agent = TOTAL_CONTEXT // n_agents
    extra_args = variant.get("extra_args", BASE_ARGS)
    cmd = [
        LLAMA_SERVER, "-m", model_path, "--port", str(BACKEND_PORT), "--host", HOST,
        "--ctx-size", str(ctx_per_agent), "--parallel", str(n_agents),
        *extra_args,
    ]
    print(f"Starting '{variant['label']}' -- {n_agents} agent(s), {ctx_per_agent} context each...")
    proc = subprocess.Popen(cmd, start_new_session=True)
    print(f"Backend pid {proc.pid}, waiting for it to come up...")

    for _ in range(180):
        time.sleep(1)
        if proc.poll() is not None:
            raise RuntimeError(f"Backend exited early (code {proc.returncode}).")
        if backend_health_ok():
            return proc, ctx_per_agent
    proc.terminate()
    raise RuntimeError("Backend did not come up after 180s.")


def terminate_backend(proc, timeout=45):
    if proc is None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f"Did not exit after {timeout}s, sending SIGKILL.")
        proc.kill()
        proc.wait()


def launch_router():
    """Spawn the always-on CPU router model. Independent lifecycle from the
    GPU backend -- started once at server startup, never swapped."""
    cmd = [
        LLAMA_SERVER, "-m", ROUTER_MODEL_PATH, "--port", str(ROUTER_PORT), "--host", HOST,
        *ROUTER_ARGS,
    ]
    print(f"Starting {ROUTER_NAME} (CPU router, :{ROUTER_PORT})...")
    proc = subprocess.Popen(cmd, start_new_session=True)
    for _ in range(60):
        time.sleep(1)
        if proc.poll() is not None:
            raise RuntimeError(f"{ROUTER_NAME} exited early (code {proc.returncode}).")
        if router_health_ok():
            print(f"{ROUTER_NAME} ready (pid {proc.pid}).")
            return proc
    proc.terminate()
    raise RuntimeError(f"{ROUTER_NAME} did not come up after 60s.")


def launch_external(key):
    """Bring an EXTERNAL_VARIANTS server up if it isn't already healthy --
    makes `manage.py start flash` a single command instead of needing a
    separate `strata launch` first. Reuses an already-running, already-warm
    instance as-is rather than relaunching it (cheap check, big time save).

    Not stored in backend_state.proc (there's no Popen handle to keep --
    see below) and not torn down by terminate_backend(); instead
    _shutdown() calls unload_external() so Ctrl+C / `stop` leave no stray
    model behind. The one exception is a restart or switch *to this same
    variant*, where stop_current() leaves a KEEP_WARM_FILE so the
    ~minutes-long reload isn't paid twice in a row; `stop --keep-warm`
    does the same on demand. The launching `strata launch --no-tui` process itself exits
    once the real server is up (confirmed: its own server processes persist
    independently afterward) -- only its *non-zero* exit is treated as a
    failure here, a clean exit mid-poll just means keep watching health.
    start_new_session=True keeps it alive through our own Ctrl+C too."""
    cfg = EXTERNAL_VARIANTS[key]
    if external_health_ok(key):
        print(f"'{key}' ({cfg['label']}) is already up at {cfg['base_url']} -- reusing it.")
        return
    if cfg.get("launch_cmd"):
        # A server that stays in the foreground (basalt serve): we own it.
        # Its own session, so our Ctrl+C doesn't reach it; unload_external()
        # stops it through the PID written here.
        cmd = list(cfg["launch_cmd"])
        env = dict(os.environ)
        if cfg.get("launch_path_prepend"):
            env["PATH"] = cfg["launch_path_prepend"] + os.pathsep + env.get("PATH", "")
        print(f"'{key}' isn't running yet -- launching it (log: {cfg['log']}): {' '.join(cmd)}")
        logf = open(cfg["log"], "ab")
        proc = subprocess.Popen(cmd, cwd=cfg.get("launch_cwd"), env=env, stdout=logf,
                                stderr=subprocess.STDOUT, start_new_session=True)
        with open(cfg["pidfile"], "w") as f:
            f.write(str(proc.pid))
        for _ in range(600):
            time.sleep(1)
            if proc.poll() is not None:
                raise RuntimeError(f"Launching '{key}' exited early (code {proc.returncode}); "
                                   f"see {cfg['log']}.")
            if external_health_ok(key):
                print(f"'{key}' ready at {cfg['base_url']} (it loads the model on the first "
                      f"request, ~15-30 s).")
                return
        raise RuntimeError(f"'{key}' did not come up after 600s; see {cfg['log']}.")
    cmd = [STRATA_BIN, "launch", *cfg.get("launch_args", [])]
    print(f"'{key}' isn't running yet -- launching it (this can take a while for a model "
          f"this size): {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, start_new_session=True)
    for _ in range(600):
        time.sleep(1)
        if proc.poll() is not None and proc.returncode != 0:
            raise RuntimeError(f"Launching '{key}' exited early (code {proc.returncode}).")
        if external_health_ok(key):
            print(f"'{key}' ready at {cfg['base_url']}.")
            return
    raise RuntimeError(f"'{key}' did not come up after 600s.")


def _unload_pidfile_external(key, cfg, quiet=False):
    """Stop a server launch_external() started itself (basalt): SIGTERM to its
    process group, SIGKILL after 30 s if it is still there. Only the exact PID
    from its pidfile, and only if that process is still the one we launched."""
    try:
        with open(cfg["pidfile"]) as f:
            pid = int(f.read().strip())
    except (OSError, ValueError):
        return
    # bin/basalt execs `python3 -m serve.server --engine-bin ... --model <pack>` under the same PID,
    # so the program name changes; the model path stays in the command line either way.
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            argv = f.read().split(b"\0")
        ours = cfg["launch_cmd"][cfg["launch_cmd"].index("--model") + 1].encode() in argv
    except (OSError, ValueError):
        ours = False
    if not ours:
        os.remove(cfg["pidfile"])  # gone, or the PID now belongs to something else
        return
    if not quiet:
        print(f"Unloading '{key}' ({cfg['label']})...")
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    def _gone():
        # When this process launched it, the exited server stays a zombie until reaped.
        try:
            os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            pass
        try:
            with open(f"/proc/{pid}/stat") as f:
                return f.read().rsplit(")", 1)[1].split()[0] == "Z"
        except OSError:
            return True
    for _ in range(30):
        if _gone():
            break
        time.sleep(1)
    else:
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        os.remove(cfg["pidfile"])
    except OSError:
        pass
    if not quiet:
        print(f"Unloaded '{key}'.")


def unload_external(quiet=False):
    """Shut down any running EXTERNAL_VARIANTS server (frees its VRAM).
    Called from _shutdown() on every Ctrl+C / `stop` so no stray model is
    left behind, and from stop_current() when nothing is running but a
    stray external server is. Skipped only when a KEEP_WARM_FILE says the
    same variant is about to be reused (restart) or `stop --keep-warm` was
    asked for. Idempotent: does nothing for a server that isn't answering."""
    for key, cfg in EXTERNAL_VARIANTS.items():
        if cfg.get("pidfile"):
            _unload_pidfile_external(key, cfg, quiet)
            continue
        if not cfg.get("stop_args") or not external_health_ok(key):
            continue
        if not quiet:
            print(f"Unloading '{key}' ({cfg['label']})...")
        subprocess.run([STRATA_BIN, *cfg["stop_args"]], check=False)
        for _ in range(30):
            if not external_health_ok(key):
                break
            time.sleep(1)
        if not quiet:
            print(f"Unloaded '{key}'." if not external_health_ok(key)
                  else f"'{key}' is still answering after 30s -- check `strata status`.")


def stop_current(quiet=False, keep_warm=False, keep_external_key=None):
    """Cross-process stop: signal whoever is running (ourselves in another
    terminal, or a detached instance) and let it do its own graceful
    shutdown -- see _shutdown() in _run_server. That handler tears down
    everything including any external server (Strata), unless told to keep
    it warm via KEEP_WARM_FILE: keep_warm=True keeps it regardless,
    keep_external_key=<key> keeps it only if that's the variant being
    reused next (restart / switch to the same external variant)."""
    state = read_state()
    pid = read_pid()
    if state is None and pid is None:
        if not quiet:
            print("Nothing running.")
        if not keep_warm:
            unload_external(quiet=quiet)  # a stray external server with no manage.py in front of it
        return
    marker = "*" if keep_warm else keep_external_key
    if pid is not None:
        if marker:
            os.makedirs(LOG_DIR, exist_ok=True)
            with open(KEEP_WARM_FILE, "w") as f:
                f.write(marker)
        print(f"Stopping pid {pid}...")
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
        for _ in range(45):  # backend itself takes ~8s to release a 20GB model from VRAM
            try:
                os.kill(pid, 0)
            except OSError:
                break
            time.sleep(1)
        else:
            print("Did not exit after 45s, sending SIGKILL.")
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
            # SIGKILL means _shutdown() never ran, so do its external cleanup here.
            if os.path.exists(KEEP_WARM_FILE):
                os.remove(KEEP_WARM_FILE)
            if not marker:
                unload_external(quiet=quiet)
    if os.path.exists(PID_FILE):
        os.remove(PID_FILE)
    label = (
        variant_label(state["key"], state.get("is_remote", False), state.get("is_external", False))
        if state else "auto-load, no variant ever picked"
    )
    clear_state()
    if not quiet:
        print(f"Stopped ({label}).")


# --- ASMC memory layer (library, not a separate server) ------------------

# ASMC (https://github.com/SeanMurphy2k17/AdvancedSemanticMemoryClustering-ASMC): the asmc/
# submodule beside this file, or wherever ASMC_PATH points.
ASMC_PATH = os.environ.get("ASMC_PATH") or os.path.join(BASE_DIR, "asmc")
sys.path.insert(0, ASMC_PATH)
# ASMC_API is imported lazily inside _run_server, only when memory is enabled
# -- a --no-memory run never loads faiss/lmdb at all.

memory = None  # set inside _run_server (when enabled), before uvicorn starts accepting connections
# This request's memory context: {"project", "in_context", "prompt_chars"} (set in chat_completions; to_thread and
# create_task copy it, so storing and tools see the request they belong to).
_mem_req = contextvars.ContextVar("mem_req", default=None)


# What the agent harness sends as a "user" message is often not the person at
# all: compaction requests and summaries, shell-command notifications, tool
# notices, context blocks, task-complete nags. Stored as experiences they
# crowd out the conversation (measured 2026-11-04: 461 records, 67 distinct
# real prompts). Real prompts also arrive wrapped in a datetime tag and a
# tagged-files block; strip those, keep the words.
_NOISE_PREFIXES = (
    "please create a detailed summary of the conversation so far",
    "some of the conversation history has been summarized",
    "this session is being continued from a previous conversation",
    "<system_notification>",
    "<tools_changed_notice>",
    "<context>",
    "you have not yet marked the task as complete",
)
_DATETIME_TAG = re.compile(r"^\s*<current_datetime>.*?</current_datetime>\s*", re.S)
_TRAILING_BLOCKS = re.compile(r"\s*<(tagged_files|context|tools_changed_notice|reminderInstructions|editorContext)>.*?</\1>\s*", re.S)
_UNWRAP = re.compile(r"<userRequest>(.*?)</userRequest>", re.S)  # the person's words, wrapped: unwrap, keep


def clean_prompt(text: str) -> str:
    """The person's words, without the harness decoration around them."""
    t = _DATETIME_TAG.sub("", text or "", count=1)
    t = _UNWRAP.sub(r"\1", t)
    return _TRAILING_BLOCKS.sub(" ", t).strip()


def is_harness_text(text: str) -> bool:
    t = clean_prompt(text).lower()
    return not t or any(t.startswith(p) for p in _NOISE_PREFIXES)


_INLINE_THINK = re.compile(r"<think>(.*?)</think>", re.S)


def remember(situation: str, response: str, reasoning: str = ""):
    """Store an exchange in ASMC, whole -- a no-op when this session runs --no-memory, and for harness text that
    is not conversation. The thinking model decides in its thinking and often says only what it did in the
    answer, so the thinking is kept beside the answer, whole (it used to keep 2,000 characters, middle cut out):
    the why is what a later reader most needs. Backends that inline the thinking as <think> tags are handled."""
    if memory is None:
        return
    reply = response or ""
    inline = _INLINE_THINK.findall(reply)
    if inline:
        reasoning = (reasoning or "") + "\n".join(inline)
        reply = _INLINE_THINK.sub("", reply).strip()
    if MEMORY_SKIP_HARNESS_TEXT and is_harness_text(situation):
        log.info("not stored: harness text, not conversation (%.60s)", situation.strip())
        return
    req = _mem_req.get() or {}
    meta = {"source": "manage.py", "model": backend_state.key or ""}
    if req.get("project"):
        meta["project"] = req["project"]
    if req.get("mind"):
        meta["mind"] = req["mind"]
    out = memory.remember(clean_prompt(situation), reply, meta,
                          reasoning=(reasoning or "") if MEMORY_STORE_REASONING else "")
    log.info("stored experience %s (%d chars reply, %d chars thinking)", out, len(reply), len(reasoning or ""))
    if SLEEP_EVERY_TOKENS:
        # Sleep by use: the tokens this turn went through (what the model read and wrote), estimated from
        # characters; the backends do not all report usage. An estimate is enough to pace a sleep.
        tokens = int((req.get("prompt_chars", 0) + len(reply) + len(reasoning or "")) / SLEEP_CHARS_PER_TOKEN)
        d = memory.add_usage(tokens, SLEEP_EVERY_TOKENS)
        if d.get("started"):
            log.info("memory sleep started (every %d tokens)", SLEEP_EVERY_TOKENS)

MEMORY_LAYER1_COUNT = 5   # ASMC's own short-term/recent semantic matches
MEMORY_LAYER2_COUNT = 6   # long-term semantic matches to pull in
MEMORY_ASSOCIATIVE_COUNT = 2   # memories linked to the hits, not matched to the query: the wandering
MEMORY_SKIP_HARNESS_TEXT = True   # do not store compaction/notification text as experiences
MEMORY_STORE_REASONING = True     # keep the model's thinking, whole, with each stored answer
MEMORY_RECENT_COUNT = 8   # raw chronological turns for conversational continuity
MEMORY_PROJECT_RECENT = 3   # newest exchanges of the request's project (X-ASMC-Project) carried beside them
DEFAULT_PROJECT = os.environ.get("ASMC_PROJECT", "")   # the project a request belongs to when it names none
# The mind a request speaks as when it names none (X-ASMC-Mind / "asmc_mind"). Several minds can share one store:
# each one's words are tagged with its name, read back as "You" by itself and under its name by the others, and
# each has its own mood. Unset = one unnamed mind, as before.
DEFAULT_MIND = os.environ.get("ASMC_MIND", "")
# Reading windows (ASMC's pager): nothing in the block is dropped to fit. A block bigger than part 1's window comes
# in parts; part 1 rides with the prompt and the model reads the rest with recall_part. Part 1 is sized to the
# active model's window (below), at most MEMORY_BLOCK_CHARS; every part read through a tool at most MEMORY_PART_CHARS.
MEMORY_BLOCK_CHARS = int(os.environ.get("ASMC_BLOCK_CHARS", "90000"))
MEMORY_PART_CHARS = int(os.environ.get("ASMC_RECALL_CHARS", "45000"))
# Sleep by use: once this many tokens have gone through the model since the last sleep, SleepWeaver re-weaves the
# store's links (it only adds links). 0 turns it off.
SLEEP_EVERY_TOKENS = int(os.environ.get("ASMC_SLEEP_EVERY", "5000000"))
SLEEP_CHARS_PER_TOKEN = 3.5

# These counts were sized for the local variants' 131072-token window. A
# fixed count doesn't bound actual size, though -- individual ASMC entries
# vary wildly (a one-line Q&A vs. a dumped <context>/shell-output block), so
# the real injected text can be far larger than the count alone suggests
# (confirmed: ~52.5K chars from just ~19 entries). Budget by characters
# against whatever's actually active instead of trusting the counts alone.
MEMORY_RESPONSE_RESERVE_TOKENS = 4096  # room for the real turn + an actual answer
# Conservative on purpose: measured ~1 char/token on real recalled content
# (dense with structured/code-like text, not prose) -- a looser estimate
# like the usual ~4 chars/token would have re-caused the exact overflow
# this budget exists to prevent.
MEMORY_CHARS_PER_TOKEN_ESTIMATE = 1.5


def active_context_tokens() -> int:
    """Best-known context window for whatever's currently active, used only
    to size memory injection -- not a hard limit we enforce elsewhere."""
    if backend_state.is_external:
        return EXTERNAL_VARIANTS.get(backend_state.key, {}).get("context", TOTAL_CONTEXT)
    if backend_state.is_remote:
        return 128_000  # cloud providers have their own large windows; just a sane cap
    return TOTAL_CONTEXT // max(backend_state.n_agents, 1)


def memory_char_budget() -> int:
    usable_tokens = max(active_context_tokens() - MEMORY_RESPONSE_RESERVE_TOKENS, 1024)
    return int(usable_tokens * MEMORY_CHARS_PER_TOKEN_ESTIMATE)


def latest_user_message(messages: list[dict]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):  # OpenAI content-parts format
                return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def memory_windows() -> tuple[int, int]:
    """(part 1 of a block, every later part) in characters, for whatever model is active. Part 1 takes at most
    half of what the window can spare, so the conversation keeps the rest. The remote path offers no tools, so
    recall_part cannot be called there: the whole block goes in part 1."""
    budget = memory_char_budget()
    if backend_state.is_remote:
        return budget, min(MEMORY_PART_CHARS, budget)
    first = min(MEMORY_BLOCK_CHARS, max(4000, budget // 2))
    return first, min(MEMORY_PART_CHARS, first)


def _message_text(msg: dict) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def build_full_context(query: str) -> str | None:
    """The memory block for this prompt (asmc_service.MemoryService.context): the mood, recent exchanges that are
    not already in this conversation, the newest of the request's project, matches by meaning and by exact
    words, and a few linked memories. Every entry whole; a block bigger than the window comes in parts."""
    req = _mem_req.get() or {}
    memory.set_windows(*memory_windows())
    out = memory.context(query, project=req.get("project", ""), recent_n=MEMORY_RECENT_COUNT,
                         l1=MEMORY_LAYER1_COUNT, l2=MEMORY_LAYER2_COUNT, project_recent=MEMORY_PROJECT_RECENT,
                         associative=MEMORY_ASSOCIATIVE_COUNT, in_context=req.get("in_context"),
                         mind=req.get("mind") or None)
    if out.get("excluded"):
        log.info("no memory: project %s is excluded", req.get("project"))
    elif (out.get("parts") or 1) > 1:
        log.info("memory block %d chars in %d parts (part 1 up to %d)", out["chars"], out["parts"],
                 memory.block_first)
    return out.get("text")


def inject_memory(messages: list[dict], memory_block: str | None) -> list[dict]:
    """Attach the memory block to the newest user message.

    It used to be appended to the system message, but the block changes with every
    new prompt, and a change at the very start of the conversation throws away the
    backend's prompt cache for everything after it: on a long coding session that
    meant re-reading 80-100K tokens (20-30 s of silence) on every typed message.
    Placed on the newest user message, the long shared prefix stays cached and only
    the newest turn is read again. (Qwen's chat template accepts a system message
    only at the start, so the block goes into the user message's own content.)"""
    if not memory_block:
        return messages
    augmented = list(messages)
    for i in range(len(augmented) - 1, -1, -1):
        if augmented[i].get("role") != "user":
            continue
        msg = dict(augmented[i])
        content = msg.get("content")
        if isinstance(content, list):
            msg["content"] = [{"type": "text", "text": memory_block}] + list(content)
        else:
            msg["content"] = f"{memory_block}\n\n{content or ''}".rstrip()
        augmented[i] = msg
        return augmented
    if augmented and augmented[0].get("role") == "system":
        merged = dict(augmented[0])
        merged["content"] = f"{merged.get('content', '')}\n\n{memory_block}".strip()
        augmented[0] = merged
    else:
        augmented.insert(0, {"role": "system", "content": memory_block})
    return augmented


DEFAULT_PRESENCE_PENALTY = 0.4
DEFAULT_REPETITION_PENALTY = 1.15
REPETITION_MIN_PATTERN_LEN = 20
REPETITION_MIN_REPEATS = 3
REPETITION_MAX_PATTERN_LEN = 3000
REPETITION_CHECK_INTERVAL = 40
REPETITION_MAX_CONTINUATIONS = 2
# A thinking model sometimes announces a tool call ("Applying the edits now:")
# and then ends its turn without making it; a coding client (VS Code) takes a
# reply with no tool call as finished and stops. When the client offered tools,
# the round made no call and its text ends in a colon, ask the backend to
# continue and stream the rest into the same reply. At most this many per request.
AUTO_CONTINUE_MAX = 2

# A reply that ends by announcing its next step ("Applying the edits now:", "let me check the DB state.")
# and then stops without a call is a stall, not a finished turn.  Read the last sentence of the reply.
_ANNOUNCE_RE = re.compile(
    r"\b(let me|let's|i'll|i will|i'm going to|i am going to|going to|now (?:i'll |i will )?(?:apply|write|run|check|"
    r"read|fix|edit|creat|add|replac|patch|rebuild|verify|test|look|search|view|updat|implement|re-?run)\w*|"
    r"(?:applying|writing|running|checking|reading|fixing|editing|creating|adding|replacing|patching|rebuilding|"
    r"verifying|testing|updating|implementing|re-?running)\b.*\bnow|first,|next,|next:)", re.I)


def announces_action(text):
    """True when the reply's text stops on a lead-in to an action: empty, ending in a colon, or a last
    sentence that says what it is about to do."""
    t = (text or "").strip()
    if not t or t.endswith(":"):
        return True
    last = re.split(r"(?<=[.!?])\s+", t)[-1].lower()
    last = re.sub(r"let me know|(?:i'll|i will|let me|i'm going to) (?:stop|wait|pause|leave|hold)", "", last)
    return bool(_ANNOUNCE_RE.search(last))


def detect_repetition(text: str) -> str | None:
    for pattern_len in range(REPETITION_MIN_PATTERN_LEN, REPETITION_MAX_PATTERN_LEN + 1):
        window = pattern_len * REPETITION_MIN_REPEATS
        if len(text) < window:
            break
        tail = text[-window:]
        pattern = tail[:pattern_len]
        if pattern * REPETITION_MIN_REPEATS == tail:
            return pattern
    return None


# --- memory tools: journal, recall, mood (server-side, "Option A") --------
#
# Executed BY manage.py itself against the same `memory` object already in
# this process -- not handed to the client to execute. The model calls
# these the same way it would call any other tool; manage.py intercepts
# calls to these specific names, runs them, and continues the conversation
# with the result. Any tool call NOT in MEMORY_TOOL_NAMES is left
# completely alone and handed back to the client untouched, so a client's
# own tools (file edits, etc.) keep working exactly as before. Scoped to
# the local/external path only (see chat_completions) -- remote_apis.py
# doesn't translate tool-calling at all yet, so these aren't offered there.

MEMORY_TOOL_MAX_ROUNDS = 4  # cap internal tool round-trips per client request

MEMORY_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "journal_write",
            "description": (
                "Write a first-person journal entry in your own voice -- what "
                "happened, what you felt, what you want next. This becomes "
                "part of your real, searchable memory (not just a file), "
                "linked to whatever was actually happening when you wrote "
                "it. Use it deliberately, not as a side effect of other "
                "work -- end of a work burst or before a session ends is a "
                "good time."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "entry": {
                        "type": "string",
                        "description": "The journal entry text, written in first person.",
                    },
                },
                "required": ["entry"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recall",
            "description": (
                "Actively search your own memory for something relevant, "
                "instead of waiting for it to be surfaced automatically. "
                "Returns the most relevant past exchanges and journal "
                "entries you can find."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What you're trying to remember or find out.",
                    },
                    "k": {
                        "type": "integer",
                        "description": "How many results to return (default 8).",
                    },
                    "source": {
                        "type": "string",
                        "enum": ["any", "journal"],
                        "description": (
                            '"journal" restricts results to journal entries '
                            'only; "any" (default) searches everything.'
                        ),
                    },
                    "mind": {
                        "type": "string",
                        "description": "Only entries written by this mind (a store can hold several minds' words).",
                    },
                    "project": {
                        "type": "string",
                        "description": "Only entries from this project (a path, or the start of one).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_mood",
            "description": (
                "Declare your own current mood/emotional set-point, in your "
                "own words. This carries forward into future context as a "
                "default -- not a verdict -- until you set it again."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "mood": {
                        "type": "string",
                        "description": "A short, honest description of your current mood/state.",
                    },
                },
                "required": ["mood"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recall_part",
            "description": (
                "Read one part of a memory result that came in parts: a recall result or a memory block "
                "bigger than one reading holds. Part 1 arrives by itself, with notes giving the result's id, "
                "how many parts there are and which memories each holds; joined, the parts are the whole "
                "result, nothing shortened. Any part can be read, in any order, more than once."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "string", "description": "The result's id, as its notes give it."},
                    "part": {"type": "integer", "description": "Which part, from 1."},
                },
                "required": ["id", "part"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_status",
            "description": "Where the memory store is, how much it holds, the declared mood and the sleep state.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]
MEMORY_TOOL_NAMES = {t["function"]["name"] for t in MEMORY_TOOLS} | {"inline_mode"}

# --- inline mode as the model's own switch (2026-12-06) ---------------------------------------------------------
# The model turns inline mode on and off itself with the inline_mode tool (a JSON line in the thinking when it is
# on). The choice is kept per conversation and applies from the next reply. The description states mechanics and
# measured facts only; INLINE_SWITCH_WORDING (or "inline_switch_wording" in a request, for side-by-side tests)
# picks which facts come after the mechanics.
INLINE_SWITCH_WORDINGS = {
    "plain": "",
    "measured": (" Measured on this machine: inline, a call is answered in about 0.3 s; a 240-second mining run "
                 "whose results were a few words each delivered 61% more ore inline. On a task writing three files "
                 "from many memory searches, turns scored 21.4 of 22 in 12 s and inline 17 of 22 in 32 s; inline "
                 "thinking past about 30K characters drifted into strings of loose words."),
    "shape": (" Inline fits many short steps whose results are a few words each, each step depending on the "
              "last. Turns fit long writing and long results."),
    "analogy": (" Inline is like working with your eyes open: look, act, look again, all in one thought. Turns are "
                "like working from notes: each result is laid down before the next step."),
    "human": "",            # its own texts below, and the inline note and examples in inline_tools' human style
}
INLINE_SWITCH_WORDING = os.environ.get("INLINE_SWITCH_WORDING", "measured")
_inline_mode: dict[str, bool] = {}          # conversation key -> on/off, as the model last set it
_current_conv = contextvars.ContextVar("current_conv", default=None)
_current_switch = contextvars.ContextVar("current_switch", default=None)   # (wording, has_executor)


def inline_supported() -> bool:
    return bool(backend_state.memory_enabled and backend_state.is_external
                and EXTERNAL_VARIANTS.get(backend_state.key, {}).get("inline_tools"))


def _switch_scope(has_executor: bool) -> str:
    return ("your tools are" if has_executor else
            "your memory tools (recall, journal_write, set_mood) are; other tools still end the reply, and")


def inline_switch_tool(on: bool, wording: str, has_executor: bool) -> dict:
    extra = INLINE_SWITCH_WORDINGS.get(wording, INLINE_SWITCH_WORDINGS["measured"])
    if wording == "human":
        what = "your tools run" if has_executor else "your memory tools (recall, journal_write, set_mood) run"
        desc = (f"Flips inline mode. On: from your next reply {what} right inside your thinking, each answered in a "
                "fraction of a second, no stopping. Off: the usual way, each call ends your reply and the result "
                f"comes back as its own message. Right now it's {'on' if on else 'off'}. Inline's great for lots of "
                "quick little steps; turns are nicer for long writing or big results.")
        return {"type": "function", "function": {"name": "inline_mode", "description": desc, "parameters": {
            "type": "object", "properties": {"on": {"type": "boolean", "description": "true for on, false for off."}},
            "required": ["on"]}}}
    desc = (f"Switches inline mode. on: from your next reply {_switch_scope(has_executor)} called as JSON lines "
            "inside your thinking and each is answered there, without the reply ending. off: each tool call ends "
            f"the reply and its result comes back as its own turn. Inline mode is currently {'on' if on else 'off'}."
            + extra)
    return {"type": "function", "function": {"name": "inline_mode", "description": desc, "parameters": {
        "type": "object", "properties": {"on": {"type": "boolean", "description": "true for on, false for off."}},
        "required": ["on"]}}}


def inline_switch_note(wording: str) -> str:
    if wording == "human":
        return ("\nInline's on right now. If you'd rather work in normal turns (each call ends your reply and the "
                'result comes back as its own message), drop {"inline_mode": false} and it switches from your next '
                "reply. Inline's quick for lots of little steps; turns are nicer for long writing.")
    extra = INLINE_SWITCH_WORDINGS.get(wording, INLINE_SWITCH_WORDINGS["measured"])
    return ('\nInline mode is on for this conversation. {"inline_mode": false} on a line of its own switches it off '
            "from your next reply: each tool call then ends the reply and its result comes back as its own turn."
            + extra)


def read_mood() -> str | None:
    return memory.read_mood((_mem_req.get() or {}).get("mind") or None)[0] if memory is not None else None


def write_mood(mood: str, mind: str | None = None):
    if memory is not None:
        memory.write_mood(mood, mind)


def _with_memory_tools(body: dict) -> dict:
    body = dict(body)
    tools = list(body.get("tools") or [])
    existing_names = {t.get("function", {}).get("name") for t in tools if t.get("type") == "function"}
    for t in MEMORY_TOOLS:
        if t["function"]["name"] not in existing_names:
            tools.append(t)
    sw = _current_switch.get()
    if sw is not None and inline_supported() and "inline_mode" not in existing_names:
        conv = _current_conv.get()
        tools.append(inline_switch_tool(_inline_mode.get(conv, INLINE_TOOLS), sw[0], sw[1]))
    body["tools"] = tools
    return body


async def execute_memory_tool(name: str, arguments: dict) -> str:
    """Run one of our own tools and return the text to feed back as the
    tool's result message. Only ever called for names in MEMORY_TOOL_NAMES."""
    if memory is None:
        return "Memory is disabled for this session (--no-memory)."
    req = _mem_req.get() or {}
    if name == "journal_write":
        entry = (arguments.get("entry") or "").strip()
        if not entry:
            return "Error: empty entry, nothing written."
        meta = {"source": "manage.py", "model": backend_state.key or ""}
        if req.get("project"):
            meta["project"] = req["project"]
        if req.get("mind"):
            meta["mind"] = req["mind"]
        out = await asyncio.to_thread(memory.journal, entry, meta)
        if not out.get("ok"):
            return f"Not saved: {out.get('reason')}."
        return "Journal entry saved -- it's now part of your searchable memory."

    if name == "inline_mode":
        if not inline_supported():
            return "Inline mode is not available on this backend; tool calls end the reply."
        on = arguments.get("on")
        on = on if isinstance(on, bool) else str(on).strip().lower() not in ("false", "off", "no", "0", "")
        conv = _current_conv.get()
        was = _inline_mode.get(conv, INLINE_TOOLS)
        _inline_mode[conv] = on
        log.info("inline mode %s -> %s (conversation %s)", "on" if was else "off", "on" if on else "off", conv)
        return (f"Inline mode is now {'on' if on else 'off'}"
                + (" (it already was)" if was == on else "") + "; it applies from your next reply.")

    if name == "recall":
        memory.set_windows(*memory_windows())
        out = await asyncio.to_thread(memory.recall, arguments.get("query") or "", arguments.get("k") or 8,
                                      arguments.get("source") or "any", (arguments.get("mind") or "").strip() or None,
                                      (arguments.get("project") or "").strip() or None, req.get("mind") or None)
        return out["text"]

    if name == "recall_part":
        return await asyncio.to_thread(memory.part, arguments.get("id"), arguments.get("part") or 2)

    if name == "memory_status":
        return await asyncio.to_thread(memory.status_text, req.get("mind") or None)

    if name == "set_mood":
        mood = (arguments.get("mood") or "").strip()
        if not mood:
            return "Error: empty mood, nothing set."
        await asyncio.to_thread(write_mood, mood, req.get("mind") or None)
        return f"Mood set to: {mood}"

    return f"Unknown tool '{name}'."


# --- the server (FastAPI app) --------------------------------------------

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse

app = FastAPI()

_background_writes = set()  # keeps memory-write tasks referenced until they finish


# --- smart loader: tiny CPU router picks a variant per request -----------

def build_router_grammar() -> str:
    """GBNF grammar constraining output to exactly one variant key -- forces
    a single, always-parseable token instead of parsing free text."""
    alts = " | ".join(f'"{k}"' for k in VARIANTS)
    return f"root ::= {alts}\n"


ROUTER_GRAMMAR = build_router_grammar()
ROUTER_SYSTEM_PROMPT = (
    "You are a routing classifier for a local LLM server with several specialized "
    "model variants, loaded one at a time. Given the user's latest message, choose "
    "which variant should handle it. Reply with ONLY the single-letter key below, "
    "nothing else.\n\n"
    + "\n".join(f"- {k}: {v['router_hint']}" for k, v in VARIANTS.items())
)

# Few-shot examples, not just the hint text above -- empirically, zero-shot
# classification with this tiny model was unreliable (~45% on a held-out
# set, with a strong bias toward whichever label happened to come up most
# recently). A dozen contrastive examples covering the fuzzy boundaries
# (r vs c, s vs c), PLUS writing router_hint above as a real descriptive
# paragraph per model instead of a terse category tag, brought that up to
# ~94% on a 16-example held-out set. Re-measure after changing either one.
FEWSHOT_EXAMPLES = [
    ("Whats the capital of France?", "r"),
    ("Tell me a joke", "r"),
    ("Rewrite this paragraph to sound more professional", "r"),
    ("Fix this null pointer exception in my code", "c"),
    ("Can you write a sorting algorithm in rust", "c"),
    ("Refactor this function to be more efficient", "c"),
    ("My script throws a KeyError, help me fix it", "c"),
    ("Write an uncensored story with no content filters, graphic violence ok", "u"),
    ("Generate an explicit roleplay scenario between two characters", "u"),
    ("Whats in this screenshot I attached?", "v"),
    ("Whats this a photo of", "v"),
    ("Build out a multi-file service with auth, db migrations, and tests over several sessions", "s"),
    ("Plan and implement a new auth system across the whole repo over multiple days, this is a big ongoing project", "s"),
]


def latest_user_has_image(messages: list[dict]) -> bool:
    """True if the latest user turn carries an actual attached image (an
    OpenAI content-parts list with an image_url entry) -- not just a message
    that mentions the word "image". This is checked BEFORE the router model
    runs at all: it's a free, 100% reliable signal the 0.8B classifier
    doesn't need to guess at."""
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, list):
                return any(isinstance(p, dict) and p.get("type") == "image_url" for p in content)
            return False
    return False


def _router_messages(user_query: str) -> list[dict]:
    msgs = [{"role": "system", "content": ROUTER_SYSTEM_PROMPT}]
    for q, a in FEWSHOT_EXAMPLES:
        msgs.append({"role": "user", "content": q})
        msgs.append({"role": "assistant", "content": a})
    msgs.append({"role": "user", "content": user_query[:2000]})
    return msgs


async def classify_variant(user_query: str, current_key: str | None, has_image: bool) -> str:
    fallback = current_key or next(iter(VARIANTS))
    if has_image:
        return "v"
    if not user_query.strip():
        return fallback
    payload = {
        "model": ROUTER_NAME,
        "messages": _router_messages(user_query),
        "max_tokens": 4,
        "temperature": 0.0,
        "grammar": ROUTER_GRAMMAR,
        # Qwen3.5 defaults to "thinking" mode -- without this, the grammar
        # forces the letter out immediately with no closing </think> tag, so
        # llama-server's reasoning-parser files the whole thing under
        # reasoning_content and leaves `content` empty. Confirmed by testing
        # against the live router: omitting this gave empty replies every
        # time; with it, the letter lands in `content` as expected.
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.post(f"{ROUTER_BASE_URL}/v1/chat/completions", json=payload)
        resp.raise_for_status()
        choice = resp.json()["choices"][0]["message"]["content"].strip().lower()
    except Exception as e:
        log.warning("router classification failed (%s), keeping current variant", e)
        return fallback
    return choice if choice in VARIANTS else fallback


async def ensure_variant(key: str):
    """Swap the GPU backend to `key` if it isn't already running, serialized
    so concurrent requests that disagree don't race each other into starting
    two backends at once. Raises RuntimeError on failure -- callers decide
    whether that should fail the in-flight request or just log and move on."""
    async with backend_state.lock:
        if backend_state.key == key and backend_state.proc is not None:
            return
        log.info("router: switching backend %s -> %s", backend_state.key, key)
        old_proc = backend_state.proc
        backend_state.proc = None
        backend_state.key = None
        await asyncio.to_thread(terminate_backend, old_proc)
        proc, ctx_per_agent = await asyncio.to_thread(launch_backend, key, backend_state.n_agents)
        backend_state.proc = proc
        backend_state.key = key
        write_state(key, backend_state.n_agents, ctx_per_agent, backend_state.router_enabled, False)


async def ensure_external(key: str):
    """Live-switch to an EXTERNAL_VARIANTS key, e.g. picked via a client's
    own model dropdown sending {"model": "flash"} -- unlike Proteus's own
    auto-swap, this only ever runs in response to an EXPLICIT client
    request, so it's safe even though external variants are excluded from
    Proteus's own routing pool. Frees any local backend_proc (VRAM) first;
    does not touch Proteus itself (already-running Proteus doesn't conflict
    with an external variant -- the crash seen earlier was specifically
    about *launching* Proteus with zero VRAM headroom, not steady-state
    coexistence). Raises RuntimeError if the external server isn't healthy."""
    async with backend_state.lock:
        if backend_state.key == key and backend_state.is_external:
            return
        log.info("explicit model request: switching to external '%s'", key)
        old_proc = backend_state.proc
        backend_state.proc = None
        await asyncio.to_thread(terminate_backend, old_proc)
        if not await asyncio.to_thread(external_health_ok, key):
            raise RuntimeError(
                f"{EXTERNAL_VARIANTS[key]['base_url']} isn't answering healthy -- "
                f"start it yourself first (e.g. `strata launch`)."
            )
        backend_state.key = key
        backend_state.is_external = True
        write_state(key, backend_state.n_agents, None, backend_state.router_enabled, False, True)

# Note: there's no live "switch to remote mid-session" function here --
# remote selection is a session-level, confirmation-gated choice made via
# `manage.py start/restart <remote-key>` (see start()/_run_server() below),
# not something a running server hot-swaps into from inside a request
# handler the way Proteus hot-swaps between local variants or ensure_external()
# hot-swaps to an external one. Switching to or away from a remote variant
# goes through the normal stop+restart path -- this is deliberate: remote
# selection needs the privacy confirmation + API key gate in start(), which
# a bare {"model": "claude"} in a request body must never be able to bypass.


@app.get("/health")
async def health():
    if backend_state.is_remote:
        backend_status = "n/a (remote variant active)"
    elif backend_state.is_external:
        backend_status = "ok" if external_health_ok(backend_state.key, timeout=5) else "loading or unreachable"
    else:
        backend_status = "ok" if backend_health_ok(timeout=5) else "loading or unreachable"
    return {
        "server": "ok",
        "backend": backend_status,
        "router": "ok" if router_health_ok(timeout=5) else "loading or unreachable",
    }


@app.get("/v1/memory/stats")
async def memory_stats():
    if not memory:
        return {"error": "memory not initialized"}
    return await asyncio.to_thread(memory.status)


@app.get("/v1/models")
async def list_models():
    # Lists every variant a client can actually pick live via {"model": key}
    # in a request (see chat_completions) -- VARIANTS + EXTERNAL_VARIANTS.
    # Deliberately excludes remote_apis.REMOTE_VARIANTS: those stay reachable
    # only through `manage.py start <key>`'s confirmation + API-key gate,
    # never through a bare model id a client might send without the user
    # consciously choosing it.
    now = int(time.time())
    data = [
        {"id": key, "object": "model", "created": now, "owned_by": "llama.cpp"}
        for key in VARIANTS
    ] + [
        {"id": key, "object": "model", "created": now,
         "owned_by": EXTERNAL_VARIANTS[key].get("engine", "strata")}
        for key in EXTERNAL_VARIANTS
    ]
    return JSONResponse({"object": "list", "data": data})


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    body.setdefault("presence_penalty", DEFAULT_PRESENCE_PENALTY)
    body.setdefault("repetition_penalty", DEFAULT_REPETITION_PENALTY)

    messages = body.get("messages", [])
    user_query = latest_user_message(messages)
    # Which project this request belongs to (a header, or "asmc_project" in the body), what the conversation
    # already holds (those exchanges are not shown again), and how much the model reads (to pace sleep by use).
    _project = body.pop("asmc_project", None) or request.headers.get("x-asmc-project") or DEFAULT_PROJECT
    _mind = body.pop("asmc_mind", None) or request.headers.get("x-asmc-mind") or DEFAULT_MIND
    _mem_req.set({
        "project": str(_project or "").strip(),
        "mind": str(_mind or "").strip(),
        "in_context": {clean_prompt(_message_text(m)) for m in messages if m.get("role") == "user"},
        "prompt_chars": sum(len(_message_text(m)) for m in messages),
    })
    # the conversation's own inline choice, keyed on its opening, before anything is injected into it
    conv = inline_tools.session_key(messages)
    _current_conv.set(conv)
    inline_executor = body.pop("inline_executor", None)
    offer_switch = body.pop("inline_switch", True)
    switch_wording = body.pop("inline_switch_wording", None) or INLINE_SWITCH_WORDING
    _current_switch.set((switch_wording, bool(inline_executor)) if offer_switch else None)

    # An explicit client-chosen "model" (e.g. a client's own model dropdown,
    # populated from /v1/models, sending {"model": "flash"}) is a stronger
    # signal than Proteus's own guess and always wins -- this is how you
    # "just use flash like any of the other models" from a normal client
    # instead of needing a separate `manage.py start flash` CLI step.
    # Deliberately excludes remote_apis keys: those must stay behind the
    # explicit confirmation + API-key gate in start(), never reachable from
    # a bare request body a client could send without the user consciously
    # choosing it.
    requested_model = body.get("model")
    explicit_model = requested_model in VARIANTS or requested_model in EXTERNAL_VARIANTS
    if explicit_model and requested_model != backend_state.key:
        if backend_state.n_agents != 1:
            log.warning("ignoring explicit model '%s' -- can't live-switch while running "
                        "%d concurrent agents", requested_model, backend_state.n_agents)
        else:
            try:
                if requested_model in VARIANTS:
                    await ensure_variant(requested_model)
                else:
                    await ensure_external(requested_model)
            except RuntimeError as e:
                log.error("explicit model switch to '%s' failed: %s", requested_model, e)

    # Only auto-swap in single-slot mode -- with --parallel > 1 the backend
    # process is shared by multiple concurrent requests, so killing it to
    # switch variants for THIS request would also kill every other request
    # mid-generation. Multi-agent runs keep whatever variant they started with.
    # Also never auto-swap while a remote or externally-managed variant is
    # active, or when the client already picked a model explicitly above:
    # Proteus couldn't pick remote/external anyway -- its grammar only
    # contains local VARIANTS keys -- but we still skip the call entirely so
    # an explicit or remote/external choice never gets silently overridden.
    if (not explicit_model and backend_state.router_enabled and backend_state.n_agents == 1
            and not backend_state.is_remote and not backend_state.is_external):
        chosen_key = await classify_variant(
            user_query, backend_state.key, latest_user_has_image(messages)
        )
        if chosen_key != backend_state.key:
            try:
                await ensure_variant(chosen_key)
            except RuntimeError as e:
                log.error("variant switch to '%s' failed: %s", chosen_key, e)

    # build_full_context and memory.add_experience (below) are blocking, CPU-bound
    # calls (FAISS search + NLTK tokenization, ~0.3-0.5s each per the logs) --
    # calling them directly here would block the whole event loop for that long,
    # stalling every other concurrent request/connection. to_thread() runs them
    # on a worker thread instead.
    memory_block = (
        await asyncio.to_thread(build_full_context, user_query)
        if backend_state.memory_enabled else None
    )
    if memory_block:
        log.info("injecting memory context (%d chars) for query: %.80s", len(memory_block), user_query)
    body["messages"] = inject_memory(messages, memory_block)

    is_streaming = bool(body.get("stream"))

    # a request may choose for itself ("inline_tools": true/false), for side-by-side tests on one server
    explicit = body.pop("inline_tools", None)
    use_inline = bool(explicit) if explicit is not None else _inline_mode.get(conv, INLINE_TOOLS)
    if use_inline and inline_supported() and inline_tools.usable(body["messages"]):
        return await _inline_reply(body, user_query, is_streaming, inline_executor,
                                   switch_wording if offer_switch else None,
                                   style="human" if switch_wording == "human" else "plain")

    if backend_state.is_remote:
        remote_key = backend_state.key

        if not is_streaming:
            async with httpx.AsyncClient() as remote_client:
                try:
                    data = await remote_apis.send(remote_key, body, remote_client)
                except Exception as e:
                    log.error("remote '%s' request failed: %s", remote_key, e)
                    return JSONResponse({"error": f"remote '{remote_key}' failed: {e}"}, status_code=502)
            try:
                # Not every backend follows the same convention for "ran out
                # of budget mid-reasoning, no final answer text": llama.cpp
                # returns "", Strata returns null -- normalize so downstream
                # code (and the client) never has to special-case either.
                msg = data["choices"][0]["message"]
                reply = msg["content"] or ""
                msg["content"] = reply
                await asyncio.to_thread(remember, user_query, reply, msg.get("reasoning_content") or "")
            except (KeyError, IndexError):
                pass
            return JSONResponse(data)

        async def remote_stream():
            full_text = []
            full_reasoning = []
            remote_client = httpx.AsyncClient(timeout=None)
            try:
                async for line in remote_apis.stream(remote_key, body, remote_client):
                    if line.startswith("data: ") and "[DONE]" not in line:
                        try:
                            chunk = json.loads(line[6:].strip())
                            delta = chunk.get("choices", [{}])[0].get("delta", {})
                            piece = delta.get("content")
                            if piece:
                                full_text.append(piece)
                            rpiece = delta.get("reasoning_content")
                            if rpiece:
                                full_reasoning.append(rpiece)
                        except json.JSONDecodeError:
                            pass
                    yield line
            except Exception as e:
                log.error("remote '%s' stream failed: %s", remote_key, e)
                yield f"data: {json.dumps({'error': f'remote failed: {e}'})}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                await remote_client.aclose()
                reply = "".join(full_text).strip()
                if reply:
                    await asyncio.to_thread(remember, user_query, reply, "".join(full_reasoning))
        return StreamingResponse(remote_stream(), media_type="text/event-stream")

    # Local path: either manage.py's own llama-server backend, or an
    # externally-managed local server (e.g. Strata) when an
    # EXTERNAL_VARIANTS key is active -- same OpenAI-compatible wire format
    # either way, so everything below (repetition detection, streaming,
    # memory storage) works unmodified, just pointed at a different URL.
    backend_url = EXTERNAL_VARIANTS[backend_state.key]["base_url"] if backend_state.is_external else BACKEND_BASE_URL
    # A server that checks the model name (Basalt) gets the name it serves under,
    # not whatever the client's own model list sent (e.g. VS Code's configured id).
    if backend_state.is_external and EXTERNAL_VARIANTS[backend_state.key].get("served_model"):
        body["model"] = EXTERNAL_VARIANTS[backend_state.key]["served_model"]
    # Memory tools (journal_write/recall/set_mood) are always on for the
    # local/external path -- see the module note above for why remote is
    # excluded. Harmless if the active model doesn't actually support tool
    # calling -- the tools list is just metadata it can ignore.
    if backend_state.memory_enabled:
        body = _with_memory_tools(body)
    client = httpx.AsyncClient(timeout=None)

    if not is_streaming:
        try:
            resp = await client.post(f"{backend_url}/v1/chat/completions", json=body)
        except httpx.ConnectError:
            await client.aclose()
            return JSONResponse({"error": "backend unreachable"}, status_code=502)
        if resp.status_code >= 400:
            await client.aclose()
            return JSONResponse(json.loads(resp.text), status_code=resp.status_code)
        data = resp.json()

        # Resolve any of OUR tool calls server-side before anything else --
        # a mix of ours and the client's own (or any non-ours call alone)
        # is left completely untouched and handed back as-is, since only a
        # full round of exclusively-ours calls is safe to execute and
        # silently loop on without the client ever finding out.
        tool_rounds = 0
        while backend_state.memory_enabled and tool_rounds < MEMORY_TOOL_MAX_ROUNDS:
            try:
                message = data["choices"][0]["message"]
            except (KeyError, IndexError):
                break
            tool_calls = message.get("tool_calls") or []
            ours = [tc for tc in tool_calls if tc.get("function", {}).get("name") in MEMORY_TOOL_NAMES]
            if tool_calls and ours and len(ours) != len(tool_calls):
                await _run_switch_calls(ours)
                message["tool_calls"] = [tc for tc in tool_calls if tc.get("function", {}).get("name") != "inline_mode"]
            if not tool_calls or len(ours) != len(tool_calls):
                break
            tool_rounds += 1
            body["messages"].append(message)
            for tc in tool_calls:
                fn = tc.get("function", {})
                try:
                    arguments = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    arguments = {}
                result = await execute_memory_tool(fn.get("name"), arguments)
                body["messages"].append({"role": "tool", "tool_call_id": tc.get("id"), "content": result})
            resp = await client.post(f"{backend_url}/v1/chat/completions", json=body)
            if resp.status_code >= 400:
                await client.aclose()
                return JSONResponse(json.loads(resp.text), status_code=resp.status_code)
            data = resp.json()

        continuations_used = 0
        while continuations_used < REPETITION_MAX_CONTINUATIONS:
            try:
                # See the matching comment in the remote branch above --
                # some backends (confirmed: Strata) return null here instead
                # of "" when the whole budget went to reasoning with no
                # final answer text.
                reply = data["choices"][0]["message"]["content"] or ""
                data["choices"][0]["message"]["content"] = reply
            except (KeyError, IndexError):
                break
            loop_pattern = detect_repetition(reply)
            if not loop_pattern:
                break
            log.warning("repetition loop detected, re-prompting with 'continue' (attempt %d/%d)",
                        continuations_used + 1, REPETITION_MAX_CONTINUATIONS)
            trimmed = reply[: -(len(loop_pattern) * (REPETITION_MIN_REPEATS - 1))]
            continuation_body = dict(body)
            continuation_body["messages"] = body["messages"] + [
                {"role": "assistant", "content": trimmed},
                {"role": "user", "content": "continue"},
            ]
            continuation_body["stream"] = False
            continuations_used += 1
            cont_resp = await client.post(f"{backend_url}/v1/chat/completions", json=continuation_body)
            if cont_resp.status_code >= 400:
                data["choices"][0]["message"]["content"] = trimmed
                break
            cont_data = cont_resp.json()
            try:
                cont_reply = cont_data["choices"][0]["message"]["content"] or ""
            except (KeyError, IndexError):
                data["choices"][0]["message"]["content"] = trimmed
                break
            data["choices"][0]["message"]["content"] = trimmed + cont_reply
            if cont_data["choices"][0].get("finish_reason") is not None:
                data["choices"][0]["finish_reason"] = cont_data["choices"][0]["finish_reason"]
            if "usage" in cont_data:
                data["usage"] = cont_data["usage"]

        await client.aclose()
        try:
            msg = data["choices"][0]["message"]
            reply = msg["content"] or ""
            msg["content"] = reply
            await asyncio.to_thread(remember, user_query, reply, msg.get("reasoning_content") or "")
        except (KeyError, IndexError):
            pass
        return JSONResponse(data, status_code=resp.status_code)

    try:
        req = client.build_request("POST", f"{backend_url}/v1/chat/completions", json=body)
        resp = await client.send(req, stream=True)
    except httpx.ConnectError:
        await client.aclose()
        return JSONResponse({"error": "backend unreachable"}, status_code=502)

    if resp.status_code >= 400:
        error_body = await resp.aread()
        await resp.aclose()
        await client.aclose()
        log.error("backend returned %d: %s", resp.status_code, error_body[:2000])
        return JSONResponse(
            {"error": {"message": error_body.decode(errors="replace"), "backend_status": resp.status_code}},
            status_code=resp.status_code,
        )

    async def stream_and_capture():
        # Text and reasoning go to the client token by token as they arrive.
        # Only tool calls are held back: from the first tool_calls delta to
        # the end of the round, chunks wait until it's clear whether the round
        # was a pure round of OUR tool calls. If so they are dropped, we
        # execute the tools and continue, so raw tool_calls deltas never reach
        # a client that never defined these tools. Otherwise they are sent.
        # What is remembered is what the client was shown.
        full_text, total_len, last_checked_len = [], 0, 0
        full_reasoning = []
        completion_id, created = None, None
        role_sent = False
        continuations_used = 0
        tool_rounds = 0
        extra_messages = []  # accumulated tool-call/tool-result pairs so far
        current_resp, current_client = resp, client
        finish_reason, tool_call_parts, stream_t0 = None, {}, time.time()
        stream_usage = {}
        auto_continues = 0
        client_has_tools = any((t.get("function") or {}).get("name") not in MEMORY_TOOL_NAMES
                               for t in body.get("tools") or [])

        try:
            while True:
                loop_pattern = None
                held_chunks = []
                finish_chunks = []      # the round's closing chunks, sent only once no continuation follows
                round_start = len(full_text)
                tool_call_parts = {}
                finish_reason = None

                async for line in current_resp.aiter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    payload = line[6:].strip()
                    if payload == "[DONE]":
                        continue
                    try:
                        chunk = json.loads(payload)
                    except json.JSONDecodeError:
                        continue

                    if completion_id is None:
                        completion_id = chunk.get("id")
                        created = chunk.get("created")
                    else:
                        chunk["id"] = completion_id
                        if created is not None:
                            chunk["created"] = created

                    choices = chunk.get("choices") or [{}]
                    delta = choices[0].get("delta", {})
                    for tc_delta in delta.get("tool_calls") or []:
                        idx = tc_delta.get("index", 0)
                        slot = tool_call_parts.setdefault(idx, {"id": None, "name": None, "arguments": ""})
                        if tc_delta.get("id"):
                            slot["id"] = tc_delta["id"]
                        fn = tc_delta.get("function") or {}
                        if fn.get("name"):
                            slot["name"] = fn["name"]
                        if fn.get("arguments"):
                            slot["arguments"] += fn["arguments"]
                    if choices[0].get("finish_reason"):
                        finish_reason = choices[0]["finish_reason"]
                    if chunk.get("usage"):
                        stream_usage = chunk["usage"]

                    if tool_call_parts or finish_reason == "tool_calls":
                        held_chunks.append(chunk)
                        continue
                    delta_now = (chunk.get("choices") or [{}])[0].get("delta") or {}
                    if (finish_reason or not chunk.get("choices")) and not delta_now.get("content") \
                            and not delta_now.get("reasoning_content"):
                        finish_chunks.append(chunk)
                        continue

                    piece = delta.get("content")
                    rpiece = delta.get("reasoning_content")
                    if piece:
                        full_text.append(piece)
                        total_len += len(piece)
                    if rpiece:
                        full_reasoning.append(rpiece)
                    # A later round's opening chunk says "assistant" again; the
                    # client already has one message open.
                    if role_sent:
                        delta.pop("role", None)
                    if piece or rpiece or not role_sent or choices[0].get("finish_reason") or not chunk.get("choices"):
                        role_sent = True
                        yield f"data: {json.dumps(chunk)}\n\n"

                    if (piece and continuations_used < REPETITION_MAX_CONTINUATIONS
                            and total_len - last_checked_len >= REPETITION_CHECK_INTERVAL):
                        last_checked_len = total_len
                        loop_pattern = detect_repetition("".join(full_text))
                        if loop_pattern:
                            break

                await current_resp.aclose()
                if current_client is not client:
                    await current_client.aclose()

                is_tool_round = (
                    backend_state.memory_enabled and not loop_pattern
                    and finish_reason == "tool_calls" and bool(tool_call_parts)
                    and all(p.get("name") in MEMORY_TOOL_NAMES for p in tool_call_parts.values())
                )

                if is_tool_round and tool_rounds < MEMORY_TOOL_MAX_ROUNDS:
                    tool_rounds += 1
                    assistant_tool_calls = [
                        {"id": p["id"] or f"call_{i}", "type": "function",
                         "function": {"name": p["name"], "arguments": p["arguments"]}}
                        for i, p in sorted(tool_call_parts.items())
                    ]
                    extra_messages.append(
                        {"role": "assistant", "content": None, "tool_calls": assistant_tool_calls}
                    )
                    for tc in assistant_tool_calls:
                        try:
                            arguments = json.loads(tc["function"]["arguments"] or "{}")
                        except json.JSONDecodeError:
                            arguments = {}
                        result = await execute_memory_tool(tc["function"]["name"], arguments)
                        extra_messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result})

                    continuation_body = dict(body)
                    continuation_body["messages"] = body["messages"] + extra_messages
                    continuation_body["stream"] = True
                    current_client = httpx.AsyncClient(timeout=None)
                    cont_req = current_client.build_request(
                        "POST", f"{backend_url}/v1/chat/completions", json=continuation_body
                    )
                    current_resp = await current_client.send(cont_req, stream=True)
                    if current_resp.status_code >= 400:
                        await current_resp.aclose()
                        await current_client.aclose()
                        break
                    continue

                # Not a (pure) tool round: whatever was held belongs to the client -- but a switch call
                # beside the client's calls is run here and left out (the client has no such tool)
                switch_idx = {i for i, p in tool_call_parts.items() if p.get("name") == "inline_mode"}
                if switch_idx and len(switch_idx) < len(tool_call_parts):
                    await _run_switch_calls([{"function": {"name": "inline_mode",
                                                           "arguments": tool_call_parts[i]["arguments"]}}
                                             for i in sorted(switch_idx)])
                    for chunk in held_chunks:
                        for ch in chunk.get("choices") or []:
                            d = ch.get("delta") or {}
                            if d.get("tool_calls"):
                                d["tool_calls"] = [t for t in d["tool_calls"] if t.get("index", 0) not in switch_idx]
                                if not d["tool_calls"]:
                                    d.pop("tool_calls")
                    tool_call_parts = {i: p for i, p in tool_call_parts.items() if i not in switch_idx}
                for chunk in held_chunks:
                    delta = (chunk.get("choices") or [{}])[0].get("delta", {})
                    if delta.get("content"):
                        full_text.append(delta["content"])
                        total_len += len(delta["content"])
                    if delta.get("reasoning_content"):
                        full_reasoning.append(delta["reasoning_content"])
                    role_sent = True
                    yield f"data: {json.dumps(chunk)}\n\n"
                last_checked_len = total_len

                round_text = "".join(full_text[round_start:])
                if (not loop_pattern and not tool_call_parts and finish_reason == "stop" and client_has_tools
                        and auto_continues < AUTO_CONTINUE_MAX
                        and announces_action(round_text)):
                    auto_continues += 1
                    log.warning("reply announced an action (or only thought) and stopped without a tool call -- "
                                "asking the backend to continue (%d/%d)", auto_continues, AUTO_CONTINUE_MAX)
                    extra_messages += [{"role": "assistant", "content": round_text},
                                       {"role": "user", "content": "continue"}]
                    continuation_body = dict(body)
                    continuation_body["messages"] = body["messages"] + extra_messages
                    continuation_body["stream"] = True
                    # A bare "continue" was answered with another lead-in and another stop, so the
                    # continuation requires a tool call: Basalt writes the call's opening after the thinking.
                    continuation_body["tool_choice"] = "required"
                    current_client = httpx.AsyncClient(timeout=None)
                    cont_req = current_client.build_request(
                        "POST", f"{backend_url}/v1/chat/completions", json=continuation_body
                    )
                    current_resp = await current_client.send(cont_req, stream=True)
                    if current_resp.status_code >= 400:
                        await current_resp.aclose()
                        await current_client.aclose()
                        for chunk in finish_chunks:
                            yield f"data: {json.dumps(chunk)}\n\n"
                        break
                    if full_text and not full_text[-1].endswith("\n"):
                        full_text.append("\n\n")
                        total_len += 2
                        yield f"data: {json.dumps({'id': completion_id, 'object': 'chat.completion.chunk', 'created': created, 'model': body.get('model'), 'choices': [{'index': 0, 'delta': {'content': chr(10) + chr(10)}, 'finish_reason': None}]})}\n\n"
                    continue

                if not loop_pattern:
                    for chunk in finish_chunks:
                        yield f"data: {json.dumps(chunk)}\n\n"
                    break

                log.warning("repetition loop detected, aborting and re-prompting (attempt %d/%d)",
                            continuations_used + 1, REPETITION_MAX_CONTINUATIONS)
                joined = "".join(full_text)
                trimmed = joined[: -(len(loop_pattern) * (REPETITION_MIN_REPEATS - 1))]
                full_text = [trimmed]
                total_len = last_checked_len = len(trimmed)

                continuation_body = dict(body)
                continuation_body["messages"] = body["messages"] + extra_messages + [
                    {"role": "assistant", "content": trimmed},
                    {"role": "user", "content": "continue"},
                ]
                continuation_body["stream"] = True
                continuations_used += 1
                current_client = httpx.AsyncClient(timeout=None)
                cont_req = current_client.build_request(
                    "POST", f"{backend_url}/v1/chat/completions", json=continuation_body
                )
                current_resp = await current_client.send(cont_req, stream=True)
                if current_resp.status_code >= 400:
                    await current_resp.aclose()
                    await current_client.aclose()
                    break
        finally:
            # A client that stops mid-answer lands here with this request being
            # cancelled, so any await below can be interrupted. The memory write
            # is its own task, started first, so it survives that; closing the
            # response stops the backend generating for nobody.
            reply = "".join(full_text).strip()
            _log_stream_end(finish_reason, tool_call_parts, reply, tool_rounds, continuations_used, stream_t0,
                            "".join(full_reasoning), stream_usage)
            # What the client was handed includes its tool calls: remember them with
            # the text, whole, so a recalled turn shows the lead-in AND the call that
            # followed -- not a reply that seems to end at "...now:" with nothing after.
            client_calls = [p for _, p in sorted(tool_call_parts.items())
                            if p.get("name") and p.get("name") not in MEMORY_TOOL_NAMES]
            stored = reply
            if client_calls:
                stored = (reply + "\n\n" if reply else "") + "[tool calls]\n" + "\n".join(
                    f"{p['name']}({p.get('arguments') or ''})" for p in client_calls)
            if stored:
                task = asyncio.create_task(
                    asyncio.to_thread(remember, user_query, stored, "".join(full_reasoning))
                )
                _background_writes.add(task)
                task.add_done_callback(_background_writes.discard)
            await current_resp.aclose()
            await current_client.aclose()
            await client.aclose()
        yield "data: [DONE]\n\n"

    return StreamingResponse(stream_and_capture(), media_type="text/event-stream")


async def _run_switch_calls(calls):
    for tc in calls:
        fn = tc.get("function", {})
        if fn.get("name") != "inline_mode":
            continue
        try:
            arguments = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            arguments = {}
        await execute_memory_tool("inline_mode", arguments)


async def _inline_reply(body: dict, user_query: str, is_streaming: bool, executor: str | None = None,
                        switch_wording: str | None = None, style: str = "plain"):
    """One reply through inline_tools.run: streamed as OpenAI chunks (reasoning, then content, then the client's
    tool calls), or gathered into one message. Stored and logged like the other paths."""
    cfg = EXTERNAL_VARIANTS[backend_state.key]
    backend_url, model = cfg["base_url"], cfg.get("served_model") or body.get("model")
    completion_id, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
    t0 = time.time()

    def chunk(delta, finish=None):
        return ("data: " + json.dumps({"id": completion_id, "object": "chat.completion.chunk", "created": created,
                                       "model": body.get("model"), "choices": [{"index": 0, "delta": delta,
                                                                                "finish_reason": finish}]})
                + "\n\n")

    def finish_up(info):
        calls = info["tool_calls"]
        parts = {i: {"id": c["id"], "name": c["function"]["name"], "arguments": c["function"]["arguments"]}
                 for i, c in enumerate(calls)}
        _log_stream_end(info["finish_reason"], parts, info["content"], info["stats"]["inline_calls"], 0, t0,
                        info["reasoning"], {"inline": {k: v for k, v in info["stats"].items()}})
        stored = info["content"].strip()
        if calls:
            stored = (stored + "\n\n" if stored else "") + "[tool calls]\n" + "\n".join(
                f"{c['function']['name']}({c['function']['arguments']})" for c in calls)
        if stored:
            task = asyncio.create_task(asyncio.to_thread(remember, user_query, stored, info["reasoning"]))
            _background_writes.add(task)
            task.add_done_callback(_background_writes.discard)
        log.info("inline reply: %d memory lines, %d segments, %d tokens, %.1f s, holds %d, closed %d, loops %d, "
                 "think-closed %d, interrupts %s ms", info["stats"]["inline_calls"], info["stats"]["segments"],
                 info["stats"]["tokens"], time.time() - t0, info["stats"]["holds"], info["stats"]["closed"],
                 info["stats"]["loops"], info["stats"]["think_closed"], info["stats"]["interrupt_ms"])

    client_names = [(t.get("function") or {}).get("name") for t in body.get("tools") or []]
    client_names = [n for n in client_names if n and n not in MEMORY_TOOL_NAMES] if executor else []

    async def execute(name, args):
        if name in MEMORY_TOOL_NAMES:
            return await execute_memory_tool(name, args)
        # one of the client's own tools, run by the executor the client named for this request
        try:
            async with httpx.AsyncClient(timeout=120) as c:
                r = await c.post(executor, json={"name": name, "arguments": args})
            r.raise_for_status()
            out = r.json()
            return str(out.get("result", out)) if isinstance(out, dict) else str(out)
        except Exception as e:
            return f"error: the tool {name} could not be run ({e})"

    gen = inline_tools.run(body, backend_url, model, execute, log, detect_loop=detect_repetition,
                           inline_client_tools=client_names,
                           extra_note=inline_switch_note(switch_wording) if switch_wording else "",
                           style=style)

    if not is_streaming:
        reasoning, content, info = [], [], None
        try:
            async for kind, val in gen:
                if kind == "reasoning":
                    reasoning.append(val)
                elif kind == "content":
                    content.append(val)
                else:
                    info = val
        except Exception as e:
            log.error("inline reply failed: %s", e)
            return JSONResponse({"error": f"inline reply failed: {e}"}, status_code=502)
        finish_up(info)
        msg = {"role": "assistant", "content": info["content"], "reasoning_content": info["reasoning"]}
        if info["tool_calls"]:
            msg["tool_calls"] = info["tool_calls"]
        return JSONResponse({"id": completion_id, "object": "chat.completion", "created": created,
                             "model": body.get("model"),
                             "choices": [{"index": 0, "message": msg, "finish_reason": info["finish_reason"]}]})

    async def stream():
        yield chunk({"role": "assistant", "content": ""})
        try:
            async for kind, val in gen:
                if kind == "reasoning":
                    yield chunk({"reasoning_content": val})
                elif kind == "content":
                    yield chunk({"content": val})
                else:
                    for i, c in enumerate(val["tool_calls"]):
                        yield chunk({"tool_calls": [{"index": i, "id": c["id"], "type": "function",
                                                     "function": c["function"]}]})
                    yield chunk({}, val["finish_reason"])
                    finish_up(val)
        except Exception as e:
            log.error("inline stream failed: %s", e)
            yield "data: " + json.dumps({"error": f"inline reply failed: {e}"}) + "\n\n"
        finally:
            await gen.aclose()
        yield "data: [DONE]\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


STREAM_LOG = os.path.join(LOG_DIR, "stream-ends.jsonl")


def _log_stream_end(finish_reason, tool_call_parts, reply, tool_rounds, continuations, t0,
                    reasoning="", usage=None):
    """One JSON line per streamed reply: how it ended and what tool calls the client got,
    so a client that silently stops after a tool call can be matched to its cause
    (cut off at max_tokens, broken arguments, a call to a tool the client lacks,
    or a call the backend failed to parse that arrived as plain text)."""
    try:
        calls = []
        for _, p in sorted(tool_call_parts.items()):
            try:
                json.loads(p.get("arguments") or "{}")
                ok = True
            except json.JSONDecodeError:
                ok = False
            calls.append({"name": p.get("name"), "args_chars": len(p.get("arguments") or ""), "args_json_ok": ok,
                          "ours": p.get("name") in MEMORY_TOOL_NAMES})
        rec = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "secs": round(time.time() - t0, 1),
               "finish": finish_reason, "calls": calls, "memory_rounds": tool_rounds,
               "loop_continuations": continuations, "reply_chars": len(reply),
               "call_markup_in_text": any(m in reply for m in ("<tool_call>", "<function=", "</tool_call>")),
               "reasoning_chars": len(reasoning), "usage": usage or {},
               "markup_in_reasoning": any(m in reasoning for m in ("<tool_call>", "<function=")),
               "reply": reply, "reasoning": reasoning}
        os.makedirs(LOG_DIR, exist_ok=True)
        with open(STREAM_LOG, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if finish_reason not in ("stop", "tool_calls") or any(not c["args_json_ok"] or c["ours"] for c in calls) \
                or rec["call_markup_in_text"]:
            log.warning("stream ended oddly: finish=%s calls=%s markup_in_text=%s",
                        finish_reason, calls, rec["call_markup_in_text"])
    except Exception as e:
        log.warning("stream-end log failed: %s", e)


# --- lifecycle: spawn backend, serve, clean up on exit --------------------

def _run_server(key, n_agents, router_enabled=True, memory_enabled=True, lan=False):
    """Does the actual work: spawn Proteus + the llama-server backend, wait
    for both, bring up ASMC memory, then serve on PUBLIC_PORT until Ctrl+C or
    an external SIGTERM (via `stop` from another terminal) -- same cleanup
    path either way. Runs as the direct foreground process, or as the
    detached child re-exec'd by start(..., detach=True); os.getpid() is
    correct both ways.

    key == "auto" means: don't boot any backend yet at all -- just bring up
    Proteus and the public server, and let the first real request's
    classify_variant()/ensure_variant() pick (and boot) the first variant.
    ensure_variant() already handles "nothing was running before" correctly
    (terminate_backend(None) is a no-op), so no special-casing is needed
    there -- this function just has to skip the normal up-front launch.

    key being a remote_apis.REMOTE_VARIANTS key means: no local backend at
    all, ever, for this session -- chat_completions() forwards straight to
    the remote provider instead. The confirmation prompt for this already
    happened in start(), before this function was ever called (including
    before the --detach subprocess was spawned) -- this function trusts
    that and does not re-prompt.

    key being an EXTERNAL_VARIANTS key (e.g. "flash") means the same thing,
    minus the confirmation (nothing leaves the machine) -- no local backend
    is spawned, requests forward to that already-running local server
    instead. start() already health-checked it before getting here."""
    auto = key == "auto"
    is_remote = key in remote_apis.REMOTE_VARIANTS
    is_external = key in EXTERNAL_VARIANTS
    if auto and n_agents != 1:
        sys.exit("Auto-load mode only supports --agents 1 (the router can't safely pick "
                  "a variant for a backend shared by multiple concurrent slots).")
    if auto and not router_enabled:
        sys.exit(f"Auto-load mode requires {ROUTER_NAME} -- can't combine 'auto' with --no-router.")
    if is_remote and n_agents != 1:
        sys.exit("Remote variants only support --agents 1.")
    if is_external and n_agents != 1:
        sys.exit("Externally-managed variants only support --agents 1.")
    if is_external and router_enabled:
        # See the matching guard + comment in start() -- an external variant
        # can fill nearly the whole GPU, leaving no VRAM headroom even for
        # Proteus's CPU-only CUDA context init, which crashes rather than
        # degrading gracefully. Also pointless either way (see that comment).
        print(f"{ROUTER_NAME} auto-switch doesn't apply to external variants -- disabling it for this session.")
        router_enabled = False
    if not auto and not is_remote and not is_external and not os.path.exists(VARIANTS[key]["model_path"]):
        sys.exit(f"Model file not found: {VARIANTS[key]['model_path']}")

    os.makedirs(LOG_DIR, exist_ok=True)
    with open(PID_FILE, "w") as f:
        f.write(str(os.getpid()))

    def cleanup_files():
        if os.path.exists(PID_FILE):
            os.remove(PID_FILE)
        clear_state()

    # No stdout/stderr redirect on either child: both inherit ours, so their
    # raw log lines interleave live with our own prints in whatever this
    # process's stdout already is (the terminal in foreground mode, or the
    # log file start() set up for us in detached mode).
    router_proc = None
    if router_enabled:
        try:
            router_proc = launch_router()
        except RuntimeError as e:
            cleanup_files()
            sys.exit(str(e))
    elif auto:
        # Unreachable given the guard above, but keep the invariant explicit.
        cleanup_files()
        sys.exit(f"Auto-load mode requires {ROUTER_NAME}.")
    elif is_remote:
        print(f"{ROUTER_NAME} disabled (--no-router) -- fine for a remote variant, "
              f"which is never auto-routed to or from anyway.")
    elif is_external:
        print(f"{ROUTER_NAME} disabled (--no-router) -- fine for an externally-managed "
              f"variant, which is never auto-routed to or from anyway.")
    else:
        print(f"{ROUTER_NAME} disabled (--no-router) -- staying on "
              f"'{VARIANTS[key]['label']}' until you switch manually.")

    if auto:
        backend_proc, ctx_per_agent = None, TOTAL_CONTEXT
        print(f"Auto-load mode: no backend booted yet -- {ROUTER_NAME} will pick one "
              f"from your first real request.")
    elif is_remote:
        backend_proc, ctx_per_agent = None, TOTAL_CONTEXT
        print(f"Using remote variant '{key}' ({remote_apis.REMOTE_VARIANTS[key]['label']}) "
              f"-- no local GPU backend will be loaded this session.")
    elif is_external:
        backend_proc, ctx_per_agent = None, TOTAL_CONTEXT
        try:
            launch_external(key)
        except RuntimeError as e:
            terminate_backend(router_proc)
            cleanup_files()
            sys.exit(str(e))
        print(f"Forwarding to '{key}' ({EXTERNAL_VARIANTS[key]['label']}) at "
              f"{EXTERNAL_VARIANTS[key]['base_url']} -- no local GPU backend will be "
              f"loaded this session.")
    else:
        try:
            backend_proc, ctx_per_agent = launch_backend(key, n_agents)
        except RuntimeError as e:
            terminate_backend(router_proc)
            cleanup_files()
            sys.exit(str(e))

    backend_state.proc = backend_proc
    backend_state.key = None if auto else key
    backend_state.n_agents = n_agents
    backend_state.router_enabled = router_enabled
    backend_state.is_remote = is_remote
    backend_state.is_external = is_external

    global memory
    backend_state.memory_enabled = memory_enabled
    backend_state.lan = lan
    if memory_enabled:
        if os.environ.get("ASMC_SERVER"):
            # A shared memory server (asmc_server.py) owns the store, so several programs can use it at once.
            from asmc_client import RemoteMemory  # noqa: E402
            memory = RemoteMemory(os.environ["ASMC_SERVER"], mind=DEFAULT_MIND or None,
                                  per_mind=os.environ.get("ASMC_SERVER_PER_MIND", "") not in ("", "0", "false"),
                                  block_chars=MEMORY_BLOCK_CHARS, recall_chars=MEMORY_PART_CHARS)
            print(f"ASMC memory through the server {memory.url}: {memory.health()}\n{memory.status_text()}")
        else:
            from asmc_service import MemoryService  # noqa: E402 -- lazy, see the note at the import site
            memory = MemoryService(os.environ["ASMC_STORE_DIR"], ASMC_PATH, log=log.info,
                                   block_chars=MEMORY_BLOCK_CHARS, recall_chars=MEMORY_PART_CHARS)
            print(f"ASMC memory ready: {memory.store}\n{memory.status_text()}")
    else:
        memory = None
        print("ASMC memory disabled (--no-memory) -- plain stateless proxy: no injection, "
              "no storage, no journal/recall/mood tools.")

    if not auto:
        write_state(key, n_agents, ctx_per_agent, router_enabled, is_remote, is_external, memory_enabled, lan)
    print(f"Up: http://{HOST}:{PUBLIC_PORT}  (Ctrl+C to stop)")
    if lan:
        ip = lan_ip() or "<this machine's LAN IP>"
        print(f"Also reachable on your network at http://{ip}:{PUBLIC_PORT}/v1  (--lan)")
        print("  No API key is required -- anyone on this network can use the model and, "
              "if memory is on, write to its memory. If ufw is active, allow the port: "
              f"sudo ufw allow {PUBLIC_PORT}/tcp")

    def _shutdown(signum=None, frame=None):
        # A plain try/finally around uvicorn.run() does NOT reliably catch
        # this -- uvicorn's own SIGTERM/SIGINT handling can take the process
        # down without ever returning control to our wrapper (verified: the
        # backend was left running, holding VRAM, with zero cleanup output in
        # the log). Installing our own handler guarantees this runs no matter
        # what uvicorn does internally.
        print("\nStopping backend...")
        terminate_backend(backend_state.proc)
        terminate_backend(router_proc)
        # External servers (Strata) come down too -- Ctrl+C means "tear it
        # all down", no stray 23GB model left behind -- unless stop_current()
        # left a KEEP_WARM_FILE naming this variant because it's about to be
        # restarted/reused (see that function).
        keep = None
        if os.path.exists(KEEP_WARM_FILE):
            try:
                with open(KEEP_WARM_FILE) as f:
                    keep = f.read().strip()
            except OSError:
                keep = None
            os.remove(KEEP_WARM_FILE)
        if keep == "*" or (keep and backend_state.is_external and keep == backend_state.key):
            print(f"Leaving external server warm for the restart (keep_warm={keep}).")
        else:
            unload_external()
        cleanup_files()
        print("Stopped.")
        # os._exit skips interpreter teardown, which would drop any print()
        # output still sitting in the block-buffered (redirected) stdout --
        # in detached mode that's every startup line in server.log.
        sys.stdout.flush()
        os._exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    import uvicorn
    # Only the public server ever binds beyond loopback -- llama-server,
    # Proteus and Strata keep HOST (127.0.0.1) regardless of --lan.
    uvicorn.run(app, host="0.0.0.0" if lan else HOST, port=PUBLIC_PORT, log_level="warning")
    # Only reached if uvicorn exits on its own without a signal (e.g. a
    # crash) -- clean up anyway so nothing is left running/holding VRAM.
    _shutdown()


def variant_label(key, is_remote=False, is_external=False):
    if is_remote:
        return remote_apis.REMOTE_VARIANTS.get(key, {}).get("label", key)
    if is_external:
        return EXTERNAL_VARIANTS.get(key, {}).get("label", key)
    return VARIANTS[key]["label"]


def start(key, n_agents=1, detach=False, router_enabled=True, confirmed=False, memory_enabled=True,
          lan=False):
    is_remote = key in remote_apis.REMOTE_VARIANTS
    is_external = key in EXTERNAL_VARIANTS
    if key != "auto" and key not in VARIANTS and not is_remote and not is_external:
        sys.exit(
            f"Unknown variant '{key}'. Choices: {', '.join(VARIANTS)}, auto, "
            f"{', '.join(remote_apis.REMOTE_VARIANTS)}, {', '.join(EXTERNAL_VARIANTS)}"
        )
    if n_agents < 1:
        sys.exit("n_agents must be at least 1.")
    if key == "auto" and n_agents != 1:
        sys.exit("Auto-load mode only supports --agents 1 (the router can't safely pick "
                  "a variant for a backend shared by multiple concurrent slots).")
    if key == "auto" and not router_enabled:
        sys.exit(f"Auto-load mode requires {ROUTER_NAME} -- can't combine 'auto' with --no-router.")
    if is_remote and n_agents != 1:
        sys.exit("Remote variants only support --agents 1.")
    if is_external and n_agents != 1:
        sys.exit("Externally-managed variants only support --agents 1 (this script doesn't "
                  "control that server's concurrency -- see 'strata launch' for its own settings).")
    if is_external and router_enabled:
        # Confirmed by crashing: an external variant like Flash-Next can fill
        # nearly the whole GPU on its own, leaving no VRAM headroom even for
        # Proteus's minimal CUDA context init (--n-gpu-layers 0 still touches
        # CUDA), which aborted with ggml_cuda_error rather than failing
        # gracefully. Pointless to run it anyway -- it's structurally
        # excluded from routing to/from an external variant either way.
        print(f"{ROUTER_NAME} auto-switch doesn't apply to external variants (and can "
              f"crash if one is already using most of the GPU) -- disabling it for this session.")
        router_enabled = False

    if is_remote:
        cfg = remote_apis.REMOTE_VARIANTS[key]
        if not confirmed:
            print(f"'{key}' ({cfg['label']}) is a REMOTE variant -- every prompt, "
                  f"including anything ASMC's memory layer injects, will be "
                  f"{cfg['privacy_note']}. This is never something Proteus can pick "
                  f"on its own; you're choosing it directly.")
            answer = input("Type 'yes' to continue: ").strip().lower()
            if answer != "yes":
                print("Cancelled.")
                return
        try:
            remote_apis.api_key_for(key)
        except RuntimeError as e:
            sys.exit(str(e))

    if is_external:
        cfg = EXTERNAL_VARIANTS[key]
        print(f"'{key}' ({cfg['label']}) uses its own engine ({cfg.get('engine', 'strata')}) under the hood -- "
              f"never something Proteus can pick on its own. Launching it if it isn't "
              f"already up at {cfg['base_url']} (reused as-is if it already is).")

    current = read_state()
    pid = read_pid()
    if pid is not None:
        already_same = (
            (current is not None and current["key"] == key and current.get("n_agents") == n_agents)
            or (current is None and key == "auto")
        )
        if already_same:
            label = "auto-load mode" if current is None else f"{variant_label(key, is_remote, is_external)}, {n_agents} agent(s)"
            print(f"Already running ({label}).")
            return
        prev_label = (
            "auto-load mode" if current is None
            else f"'{variant_label(current['key'], current.get('is_remote', False), current.get('is_external', False))}'"
        )
        print(f"Switching from {prev_label} -- stopping it first.")
        # Keep Strata warm only if we're about to reuse that same external
        # variant; switching away from it unloads it (frees the VRAM a local
        # variant is about to need).
        stop_current(quiet=True, keep_external_key=key if is_external else None)

    if public_health_ok():
        sys.exit(
            f"Something is already answering on :{PUBLIC_PORT} that this script "
            f"didn't start. Find and stop it manually first."
        )

    if not detach:
        _run_server(key, n_agents, router_enabled, memory_enabled, lan)
        return

    os.makedirs(LOG_DIR, exist_ok=True)
    log_f = open(LOG_FILE, "w")
    cmd = [sys.executable, os.path.abspath(__file__), "_run", key, str(n_agents)]
    if not router_enabled:
        cmd.append("--no-router")
    if not memory_enabled:
        cmd.append("--no-memory")
    if lan:
        cmd.append("--lan")
    launcher = subprocess.Popen(
        cmd,
        stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True,
    )
    print(f"Starting in background (pid {launcher.pid}), logging to {LOG_FILE}")
    for _ in range(180):
        time.sleep(1)
        if launcher.poll() is not None:
            sys.exit(f"Process exited early (code {launcher.returncode}). Check {LOG_FILE}")
        if public_health_ok():
            print(f"Up: http://{HOST}:{PUBLIC_PORT}")
            return
    sys.exit(f"Still not responding after 180s -- check {LOG_FILE}")


def status():
    state = read_state()
    pid = read_pid()
    if pid is None:
        print("Not running.")
        return
    if state is None:
        print(f"Running in auto-load mode (pid {pid}) -- {ROUTER_NAME} hasn't picked a "
              f"variant yet, waiting for the first real request.")
        print("Health:", "ok" if public_health_ok(timeout=2) else "not responding")
        return
    is_remote = state.get("is_remote", False)
    is_external = state.get("is_external", False)
    suffix = "  [REMOTE]" if is_remote else ""
    print(f"Variant: {variant_label(state['key'], is_remote, is_external)}{suffix}")
    if is_remote:
        print(f"Agents: n/a (remote variants manage their own context)")
    elif is_external:
        print(f"Agents: n/a ({EXTERNAL_VARIANTS.get(state['key'], {}).get('base_url', '?')} manages its own context)")
    else:
        print(f"Agents: {state.get('n_agents', 1)} x {state.get('ctx_per_agent', TOTAL_CONTEXT)} context")
    router_note = " (inactive while this variant is selected)" if (is_remote or is_external) else ""
    print(f"{ROUTER_NAME} auto-switch: {'on' if state.get('router_enabled', True) else 'off'}{router_note}")
    print(f"ASMC memory: {'on' if state.get('memory_enabled', True) else 'off (plain stateless proxy)'}")
    if state.get("lan"):
        print(f"Network: reachable on the LAN at http://{lan_ip() or '<LAN IP>'}:{PUBLIC_PORT}/v1 (--lan, no API key)")
    else:
        print("Network: this machine only (127.0.0.1) -- start with --lan to expose it")
    print(f"Process: alive (pid {pid})")
    print("Health:", "ok" if public_health_ok(timeout=2) else "not responding")


def choose_variant():
    print("Which model?")
    me = sys.modules[__name__]
    for key, v in VARIANTS.items():
        print(f"  {key}) {v['label']}{model_setup.status(key, me)}")
    for key, v in EXTERNAL_VARIANTS.items():
        print(f"  {key}) {v['label']}{model_setup.status(key, me)}")
    print("  (anything marked missing is offered for download or setup when you pick it)")
    print(f"  auto) Let {ROUTER_NAME} pick -- boots nothing yet, chooses on your first request")
    if remote_apis.REMOTE_VARIANTS:
        print("  -- remote, leaves this machine, needs confirmation --")
        for key, v in remote_apis.REMOTE_VARIANTS.items():
            print(f"  {key}) {v['label']}  [REMOTE]")
    choice = input("> ").strip().lower()
    valid = set(VARIANTS) | {"auto"} | set(remote_apis.REMOTE_VARIANTS) | set(EXTERNAL_VARIANTS)
    if choice not in valid:
        sys.exit(f"Unknown choice '{choice}'.")
    return choice


def choose_agents():
    raw = input(f"How many concurrent agents? [1] (context divided equally, "
                f"{TOTAL_CONTEXT} total) > ").strip()
    if raw == "":
        return 1
    try:
        n = int(raw)
    except ValueError:
        sys.exit(f"Not a number: '{raw}'.")
    if n < 1:
        sys.exit("Must be at least 1.")
    return n


def choose_memory():
    raw = input("Enable ASMC memory (injection, storage, journal/recall/mood tools)? [Y/n] > ").strip().lower()
    return raw not in ("n", "no")


def choose_lan():
    raw = input(f"Expose the :{PUBLIC_PORT} server to other machines on your network? "
                f"(no API key) [y/N] > ").strip().lower()
    return raw in ("y", "yes")


def get_ready(key, router_enabled=True):
    """Download or set up what `key` needs (asking first). Returns router_enabled; exits if not ready."""
    global QWEN4_BASALT_BIN, QWEN4_PACK
    if key in remote_apis.REMOTE_VARIANTS:
        return router_enabled
    ok, router_enabled = model_setup.ensure(key, sys.modules[__name__], router_enabled)
    for env, k in (("QWEN4_GGUF", "q4"), ("INKLING_GGUF", "ik")):
        if os.environ.get(env) and k in VARIANTS and VARIANTS[k]["model_path"] != os.environ[env]:
            VARIANTS[k]["model_path"] = os.environ[env]
    if not ok:
        sys.exit(f"'{key}' isn't ready on this machine yet; nothing was started.")
    if ok == "restart":
        # Basalt or its pack was just installed: point the qwen4 entry at them.
        QWEN4_BASALT_BIN = os.environ.get("QWEN4_BASALT_BIN", QWEN4_BASALT_BIN)
        QWEN4_PACK = os.environ.get("QWEN4_PACK", QWEN4_PACK)
        cfg = EXTERNAL_VARIANTS["qwen4"]
        cmd = cfg["launch_cmd"]
        cmd[0] = QWEN4_BASALT_BIN
        cmd[cmd.index("--model") + 1] = QWEN4_PACK
        cfg["launch_cwd"] = os.path.dirname(os.path.dirname(QWEN4_BASALT_BIN))
    return router_enabled


def list_variants():
    me = sys.modules[__name__]
    for key, v in VARIANTS.items():
        tag = model_setup.status(key, me).strip() or "[ready]"
        print(f"{key}: {v['label']}  {tag}")
    for key, v in EXTERNAL_VARIANTS.items():
        up = "up" if external_health_ok(key) else "not running"
        print(f"{key}: {v['label']}  [{up}]")
    print(f"auto: Let {ROUTER_NAME} pick on your first request instead of choosing up front")
    for key, v in remote_apis.REMOTE_VARIANTS.items():
        has_key = bool(os.environ.get(v["api_key_env"]))
        key_status = "API key set" if has_key else f"missing {v['api_key_env']}"
        print(f"{key}: {v['label']}  [REMOTE, {key_status}]")


def memory_command(what: str, rest: list, store: str | None = None):
    """manage.py memory ...: work on a store while no server holds it (one owner per store)."""
    # --store may come anywhere on the line: argparse hands everything after the subcommand to `rest`, so a
    # --store written after the subcommand's own arguments lands there and must be taken out, not passed on
    # (2026-12-23: a --store after them was ignored and the default store was opened instead).
    rest = list(rest)
    while "--store" in rest:
        i = rest.index("--store")
        if i + 1 >= len(rest):
            sys.exit("--store needs a folder")
        store = rest[i + 1]
        del rest[i:i + 2]
    for a in list(rest):
        if a.startswith("--store="):
            store = a.split("=", 1)[1]
            rest.remove(a)
    if what == "load":
        # Never defaults to ASMC_STORE_DIR: loading makes a new store, and the default store is a mind's own.
        mind = None
        if "--mind" in rest:
            i = rest.index("--mind")
            mind = rest[i + 1] if i + 1 < len(rest) else sys.exit("--mind needs a name")
            del rest[i:i + 2]
        if not rest or not store:
            sys.exit("usage: manage.py memory load EXPORT_FOLDER --store NEW_STORE_FOLDER [--mind NAME]\n"
                     "(the new store folder must not exist yet; the export is never changed)")
        from asmc_service import load_export  # noqa: E402
        out = load_export(rest[0], store, default_mind=mind, asmc_path=ASMC_PATH)
        if not out.get("ok"):
            sys.exit(json.dumps(out, indent=1))
        st = out["stats"] or {}
        print(f"loaded into {out['path']}: {out['files']} files checked and copied, records {out['lmdb_records']}, "
              f"read check ok ({out['recall_count']} memories recalled)\n"
              f"use it: ASMC_STORE_DIR={out['path']} manage.py start ...")
        return
    store = os.path.abspath(os.path.expanduser(store or os.environ["ASMC_STORE_DIR"]))
    print(f"store: {store}", file=sys.stderr)
    if what in ("backfill", "import-claudeai", "import-chatgpt", "import-sources"):
        script = os.path.join(BASE_DIR, "tools", {"backfill": "backfill.py", "import-claudeai": "import_claudeai.py",
                                                  "import-chatgpt": "import_chatgpt.py",
                                                  "import-sources": "import_sources.py"}[what])
        sys.exit(subprocess.call([sys.executable, script, "--store", store] + list(rest)))
    if what == "exclude":
        if not rest:
            sys.exit("give a project path to exclude")
        with open(os.path.join(store, "excluded-projects.txt"), "a", encoding="utf-8") as f:
            f.write(rest[0].rstrip("/") + "\n")
        print(f"excluded: {rest[0]} (no memory is read or written for it)")
        return
    from asmc_service import MemoryService, StoreBusy  # noqa: E402
    try:
        svc = MemoryService(store, ASMC_PATH)
    except StoreBusy as e:
        sys.exit(f"{e}\n(if it is this manage.py's server, stop it first: manage.py stop)")
    try:
        if what == "status":
            print(svc.status_text())
        elif what == "export":
            if not rest:
                sys.exit("give a destination folder, e.g. manage.py memory export /mnt/backup")
            out = svc.export(rest[0])
            print(json.dumps(out, indent=1) if not out.get("ok") else
                  f"exported to {out['path']} ({out['bytes'] // 2**20} MB, {out['files']} files, records "
                  f"{out['lmdb_records']})")
        elif what == "viewer":
            out = svc.viewer()
            print(f"{out['memories']} memories drawn: {out['url']}")
        elif what == "sleep":
            out = svc.sleep(wait=True)
            print(out.get("line") or out.get("error") or out)
    finally:
        svc.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action")
    variant_choices = list(VARIANTS) + ["auto"] + list(remote_apis.REMOTE_VARIANTS) + list(EXTERNAL_VARIANTS)
    p_start = sub.add_parser("start", help="Boot a variant (prompts if none given)")
    p_start.add_argument("key", nargs="?", choices=variant_choices,
                          help="Variant key, 'auto' to let the router pick on first "
                               "request, or a remote key (needs confirmation)")
    p_start.add_argument("--agents", type=int, default=None,
                          help="Concurrent slots (default: prompts interactively, or 1 if key given directly)")
    p_start.add_argument("--detach", action="store_true",
                          help="Run in the background and return immediately, instead of "
                               "staying attached to this terminal with Ctrl+C to stop")
    p_start.add_argument("--no-router", action="store_true",
                          help=f"Disable {ROUTER_NAME}'s auto-switching -- stay on the "
                               f"variant you started no matter what each request looks like")
    p_start.add_argument("--no-memory", action="store_true",
                          help="Run as a plain stateless proxy: no ASMC memory injection, "
                               "storage, or journal/recall/mood tools")
    p_start.add_argument("--lan", action="store_true",
                          help=f"Bind the public :{PUBLIC_PORT} server to all interfaces so other "
                               "machines on your network can use it (no API key; backend/router/"
                               "Strata stay loopback-only)")
    p_start.add_argument("--yes", action="store_true",
                          help="Skip the remote-variant confirmation prompt (for scripted use)")
    p_restart = sub.add_parser("restart", help="Stop then start")
    p_restart.add_argument("key", nargs="?", choices=variant_choices)
    p_restart.add_argument("--agents", type=int, default=None)
    p_restart.add_argument("--detach", action="store_true")
    p_restart.add_argument("--no-router", action="store_true",
                            help=f"Disable {ROUTER_NAME}'s auto-switching")
    p_restart.add_argument("--no-memory", action="store_true",
                            help="Run as a plain stateless proxy (no ASMC memory)")
    p_restart.add_argument("--lan", action="store_true",
                            help="Expose the public server to other machines on your network")
    p_restart.add_argument("--yes", action="store_true",
                            help="Skip the remote-variant confirmation prompt (for scripted use)")
    p_stop = sub.add_parser("stop", help="Kill whatever is running")
    p_stop.add_argument("--keep-warm", action="store_true",
                         help="Leave the external server (Strata) loaded instead of unloading it -- "
                              "by default stop (and Ctrl+C) tear it down so no model is left behind")
    sub.add_parser("status", help="Show what's running")
    sub.add_parser("list", help="List available variants")
    p_dl = sub.add_parser("download", help="Download or set up what a variant needs, without starting it")
    p_dl.add_argument("key", choices=list(VARIANTS) + list(EXTERNAL_VARIANTS) + ["router"])
    p_mem = sub.add_parser("memory", help="The memory store: status, export, load, viewer, sleep, backfill, import")
    p_mem.add_argument("what", choices=["status", "export", "viewer", "sleep", "backfill", "import-claudeai",
                                        "import-chatgpt", "import-sources", "exclude", "load"])
    p_mem.add_argument("rest", nargs=argparse.REMAINDER,
                       help="export: destination folder; load: an export folder (with --store NEW and optional --mind NAME); exclude: a project path; backfill / import-claudeai / import-chatgpt / import-sources: "
                            "their own options (--help shows them)")
    p_mem.add_argument("--store", default=None, help="another store folder (default: ASMC_STORE_DIR / memory/)")
    # Internal only -- used by start(..., detach=True) to re-exec itself; not
    # meant to be run by hand (though it's harmless if you do: it's exactly
    # the foreground path, just invoked under a different subcommand name).
    p_run = sub.add_parser("_run")
    p_run.add_argument("key", choices=variant_choices)
    p_run.add_argument("n_agents", type=int)
    p_run.add_argument("--no-router", action="store_true")
    p_run.add_argument("--no-memory", action="store_true")
    p_run.add_argument("--lan", action="store_true")
    args = ap.parse_args()

    action = args.action or "start"

    if action == "_run":
        _run_server(args.key, args.n_agents, router_enabled=not args.no_router,
                    memory_enabled=not args.no_memory, lan=args.lan)
        return

    key = getattr(args, "key", None)
    agents = getattr(args, "agents", None)
    detach = getattr(args, "detach", False)
    router_enabled = not getattr(args, "no_router", False)
    memory_enabled = not getattr(args, "no_memory", False)
    lan = getattr(args, "lan", False)
    confirmed = getattr(args, "yes", False)

    if action in ("start", "restart"):
        interactive = key is None and agents is None
        if key is None:
            key = choose_variant()
        key = model_setup.pick_engine(key)
        router_enabled = get_ready(key, router_enabled)
        if key == "auto" or key in remote_apis.REMOTE_VARIANTS or key in EXTERNAL_VARIANTS:
            if agents not in (None, 1):
                sys.exit("Auto-load, remote, and externally-managed variants only support --agents 1.")
            agents = 1
        elif agents is None:
            agents = choose_agents() if interactive else 1
        if interactive and memory_enabled:
            memory_enabled = choose_memory()
        if interactive and not lan:
            lan = choose_lan()
        if action == "restart":
            # Same external variant again -> keep it warm across the restart.
            stop_current(quiet=True, keep_external_key=key if key in EXTERNAL_VARIANTS else None)
        start(key, agents, detach=detach, router_enabled=router_enabled, confirmed=confirmed,
              memory_enabled=memory_enabled, lan=lan)
    elif action == "stop":
        stop_current(keep_warm=getattr(args, "keep_warm", False))
    elif action == "status":
        status()
    elif action == "list":
        list_variants()
    elif action == "download":
        if args.key == "router":
            model_setup._download_files(model_setup.SOURCES["router"], MODELS_DIR)
        else:
            get_ready(args.key, router_enabled=False)
            print(f"'{args.key}' is ready.")
    elif action == "memory":
        memory_command(args.what, args.rest, args.store)


if __name__ == "__main__":
    main()
