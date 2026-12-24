"""Getting a model ready on this machine: the files it needs, and the engine that runs it.

manage.py calls ensure() after you pick a model. Anything missing is named, with its size, and
fetched only after you say yes:

- model files come from their public Hugging Face repos (huggingface_hub, resumable; it is
  installed into this venv first if it isn't there);
- llama.cpp's server is built from source into engines/llama.cpp (with CUDA when nvcc is found);
- Basalt (the qwen4 entry) comes from its signed-off release archive into engines/, after checking
  that this machine can run it: an NVIDIA Blackwell GPU, driver 580+, glibc 2.38+.

What it sets up is written to local_settings.json (machine-specific, not in git), so the next start
finds it. `manage.py download KEY` does the same without starting anything.
"""
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import logging

# huggingface_hub's HTTP client logs every request at INFO through manage.py's root logger.
logging.getLogger("httpx").setLevel(logging.WARNING)

GB = 1000 ** 3

# Where each model's files come from: (Hugging Face repo, file in the repo, folder under the models
# folder it lands in). A file in a repo subfolder keeps that subfolder, as huggingface_hub does.
# Sizes are only for the menu; the real size is asked from Hugging Face before a download.
SOURCES = {
    "r": [("unsloth/Qwen3.6-35B-A3B-GGUF", "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf", "", 22.4)],
    "u": [("llmfan46/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-GGUF",
           "Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-Q4_K_M.gguf", "", 21.8)],
    "s": [("ManniX-ITA/Qwen3.6-27B-A3B-CoderX-MTP-GGUF", "Qwen3.6-27B-A3B-CoderX-Q5_K_M.gguf", "", 18.7)],
    "v": [("unsloth/Qwen3.8-27B-GGUF", "Qwen3.8-27B-UD-Q5_K_M.gguf", "", 19.9),
          ("unsloth/Qwen3.8-27B-GGUF", "mmproj-F16.gguf", "", 0.9)],
    "c": [("nerkyor/Qwen3.8-27B-Coder390-EfficientThink-Opus5.5-GPT6Astra-Grok4.7-DSV4Pro-K3-SFT-RLOO-MTP-DFlash2",
           "GGUF/Qwen3.8-27B-Coder390-EfficientThink-Q4LynnStyle-MTP.gguf", "coder390", 19.6)],
    "router": [("unsloth/Qwen3.5-0.8B-GGUF", "Qwen3.5-0.8B-Q8_0.gguf", "router", 0.8)],
}
# Qwen4 on llama.cpp: Unsloth's GGUF quants (two parts each), largest first, with total sizes in GB.
QWEN4_GGUF_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
QWEN4_GGUF_QUANTS = [("UD-IQ4_XS", 32.0), ("UD-IQ3_XXS", 28.7), ("UD-Q2_K_XL", 27.7), ("UD-IQ2_M", 26.6),
                     ("UD-IQ2_XXS", 23.4), ("UD-IQ1_M", 22.3)]
# Inkling 2 Mini on llama.cpp (one file per quant). The list starts at the middle of Unsloth's range
# (Sean 12-24: "lets grab inklings mid"): UD-Q4_K_M first, smaller ones when that doesn't fit.
INKLING_GGUF_REPO = "unsloth/Inkling-2-Mini-GGUF"
INKLING_GGUF_QUANTS = [("UD-Q4_K_M", 16.6), ("UD-IQ4_XS", 15.7), ("UD-Q3_K_XL", 13.6), ("UD-IQ3_XXS", 11.7),
                       ("UD-Q2_K_XL", 9.1), ("UD-IQ2_XXS", 8.5), ("UD-IQ1_M", 8.0)]
INKLING_ARCH = b"inkling2_loop"          # the GGUF's general.architecture; llama.cpp master has it
QWEN4_PACK_SOURCE = ("jesdga/Qwen4-35B-A3B-Basalt", "Qwen4-35B-A3B-NVFP4.basalt", 34.4)

LLAMA_REPO = "https://github.com/ggml-org/llama.cpp"
BASALT_RELEASE = "https://github.com/jesdga95/basalt/releases/latest/download/release.json"
BASALT_ASSET = "https://github.com/jesdga95/basalt/releases/download/{tag}/{name}"


# --- small helpers ----------------------------------------------------------------------------

def _ask(question, default=True):
    hint = "[Y/n]" if default else "[y/N]"
    try:
        raw = input(f"{question} {hint} > ").strip().lower()
    except EOFError:
        return False
    return default if raw == "" else raw in ("y", "yes")


def _free_bytes(path):
    p = os.path.abspath(path)
    while not os.path.exists(p):
        p = os.path.dirname(p)
    return shutil.disk_usage(p).free


def _room_for(path, need_bytes):
    free = _free_bytes(path)
    if free < need_bytes + 2 * GB:
        print(f"Not enough disk space: this needs {need_bytes / GB:.1f} GB plus a little room, "
              f"and {free / GB:.1f} GB is free where it would go ({os.path.dirname(path) or path}).\n"
              f"Free some space, or set ASMC_AI_MODELS_DIR to a folder on a bigger drive.")
        return False
    return True


def save_setting(base_dir, name, value):
    """Write one setting to local_settings.json (kept out of git) and this process's environment."""
    path = os.path.join(base_dir, "local_settings.json")
    data = {}
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
    data[name] = value
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)
    os.environ[name] = str(value)
    print(f"Saved {name} in local_settings.json.")


def _hf_hub():
    """huggingface_hub, installed into this venv first (after asking) if it isn't there."""
    try:
        import huggingface_hub
        return huggingface_hub
    except ImportError:
        pass
    print("Downloading models needs the huggingface_hub package, which isn't installed in this venv.")
    if not _ask(f"Install it now ({sys.executable} -m pip install huggingface_hub)?"):
        return None
    subprocess.run([sys.executable, "-m", "pip", "install", "huggingface_hub"], check=True)
    import importlib
    importlib.invalidate_caches()
    import huggingface_hub
    return huggingface_hub


def _remote_size(hub, repo, filename):
    try:
        info = hub.HfApi().get_paths_info(repo, [filename])
        if info and getattr(info[0], "size", None):
            return int(info[0].size)
    except Exception as e:  # network trouble: fall back to the table's size
        print(f"(Couldn't ask Hugging Face for the size: {e})")
    return None


def _download_files(items, models_dir):
    """items: (repo, filename, subdir, approx_gb). Downloads the ones not already there."""
    missing = [it for it in items if not os.path.exists(os.path.join(models_dir, it[2], it[1]))]
    if not missing:
        return True
    hub = _hf_hub()
    if hub is None:
        return False
    sizes = []
    for repo, filename, sub, approx in missing:
        sizes.append(_remote_size(hub, repo, filename) or int(approx * GB))
    total = sum(sizes)
    print("Missing model files:")
    for (repo, filename, sub, _), size in zip(missing, sizes):
        print(f"  {os.path.basename(filename)}  {size / GB:.1f} GB  from huggingface.co/{repo}")
    first_dest = os.path.join(models_dir, missing[0][2], missing[0][1])
    if not _room_for(first_dest, total):
        return False
    if not _ask(f"Download {total / GB:.1f} GB into {models_dir} now? (an interrupted download resumes)"):
        return False
    for repo, filename, sub, _ in missing:
        dest_dir = os.path.join(models_dir, sub)
        os.makedirs(dest_dir, exist_ok=True)
        print(f"Downloading {filename} ...")
        hub.hf_hub_download(repo_id=repo, filename=filename, local_dir=dest_dir)
    print("Download finished.")
    return True


# --- llama.cpp --------------------------------------------------------------------------------

def _find_nvcc():
    for p in (shutil.which("nvcc"), "/usr/local/cuda/bin/nvcc"):
        if p and os.path.exists(p):
            return p
    return None


def llama_ready(llama_server):
    return bool(llama_server) and (os.path.isfile(llama_server) or shutil.which(llama_server) is not None)


def llama_supports(llama_server, arch):
    """Whether this llama.cpp build knows a model architecture: its name is in libllama (or the binary,
    for static builds). Unknown layouts count as yes, so a working build is never refused on a guess."""
    path = shutil.which(llama_server) or llama_server
    if not path or not os.path.isfile(path):
        return False
    folder = os.path.dirname(os.path.realpath(path))
    libs = [os.path.join(folder, f) for f in os.listdir(folder) if f.startswith("libllama")]
    for f in libs + [os.path.realpath(path)]:
        tail = b""
        with open(f, "rb") as fh:
            while True:
                chunk = fh.read(1 << 22)
                if not chunk:
                    break
                if arch in tail + chunk:
                    return True
                tail = chunk[-len(arch):]
    return not libs and os.path.getsize(path) < (1 << 20)    # a tiny wrapper script: can't tell


def build_llama(base_dir, update=False):
    """Clone and build llama.cpp's server into engines/llama.cpp (update=True fetches the newest source
    first, for model architectures added since the last build). Returns the binary's path or None."""
    tools = [t for t in ("git", "cmake", "g++") if not shutil.which(t)]
    if tools:
        print(f"Building llama.cpp needs {', '.join(tools)}, which this machine doesn't have. On Ubuntu or Debian:\n"
              f"  sudo apt install -y git cmake build-essential\n"
              f"then start manage.py again.")
        return None
    nvcc = _find_nvcc()
    if nvcc:
        print(f"Found the CUDA compiler ({nvcc}), so llama.cpp will be built for the NVIDIA GPU.")
        if not _ask("Build it now? (about 5-15 minutes)"):
            return None
    else:
        print("No CUDA compiler (nvcc) was found, so llama.cpp can only be built for the CPU, which is far too\n"
              "slow for these models. For the GPU build, install the CUDA toolkit first, e.g. on Ubuntu:\n"
              "  sudo apt install -y nvidia-cuda-toolkit\n"
              "(or NVIDIA's own CUDA packages for the newest GPUs), then start manage.py again.")
        if not _ask("Build the CPU-only version anyway?", default=False):
            return None
    src = os.path.join(base_dir, "engines", "llama.cpp")
    if not os.path.isdir(os.path.join(src, ".git")):
        os.makedirs(os.path.dirname(src), exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", LLAMA_REPO, src], check=True)
    elif update:
        subprocess.run(["git", "-C", src, "fetch", "--depth", "1", "origin"], check=True)
        subprocess.run(["git", "-C", src, "checkout", "--detach", "FETCH_HEAD"], check=True)
    cfg = ["cmake", "-S", src, "-B", os.path.join(src, "build"), "-DCMAKE_BUILD_TYPE=Release",
           "-DLLAMA_CURL=OFF"]
    if nvcc:
        cfg += ["-DGGML_CUDA=ON", f"-DCMAKE_CUDA_COMPILER={nvcc}"]
    subprocess.run(cfg, check=True)
    jobs = str(max(1, (os.cpu_count() or 2) - 1))
    subprocess.run(["cmake", "--build", os.path.join(src, "build"), "--config", "Release",
                    "--target", "llama-server", "-j", jobs], check=True)
    binary = os.path.join(src, "build", "bin", "llama-server")
    if not os.path.isfile(binary):
        print(f"The build finished but {binary} isn't there; see the build output above.")
        return None
    save_setting(base_dir, "LLAMA_SERVER", binary)
    return binary


# --- Basalt -----------------------------------------------------------------------------------

def basalt_can_run():
    """(ok, reason). Basalt runs on NVIDIA Blackwell GPUs only (compute capability 12.x)."""
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
        return False, f"this manager only fetches Basalt's Linux x86-64 release (this is {platform.system()} {platform.machine()})"
    if not shutil.which("nvidia-smi"):
        return False, "no NVIDIA driver found (nvidia-smi is missing)"
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version",
                              "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout
    except Exception as e:
        return False, f"nvidia-smi failed: {e}"
    gpus = [l.split(", ") for l in out.strip().splitlines() if l.strip()]
    good = [g for g in gpus if len(g) >= 3 and float(g[1]) >= 12.0]
    if not good:
        names = "; ".join(f"{g[0]} (compute {g[1]})" for g in gpus)
        return False, (f"Basalt needs an NVIDIA Blackwell GPU (RTX 50-series, compute 12.0) as its main card; this machine "
                       f"has {names}. Older Ada (RTX 40) and Ampere (RTX 30) cards only work as a second helper card next to "
                       f"a Blackwell one, and only for some models")
    driver = int(good[0][2].split(".")[0])
    if driver < 580:
        return False, f"Basalt's release needs NVIDIA driver 580 or newer; this machine has {good[0][2]}"
    libc, ver = platform.libc_ver()
    if libc == "glibc" and tuple(int(x) for x in ver.split(".")[:2]) < (2, 38):
        return False, f"Basalt's release needs glibc 2.38+ (Ubuntu 24.04 or newer); this machine has {ver}"
    return True, f"{good[0][0]}, driver {good[0][2]}"


def _python312():
    for name in ("python3.14", "python3.13", "python3.12", "python3"):
        p = shutil.which(name)
        if not p:
            continue
        v = subprocess.run([p, "-c", "import sys;print(sys.version_info[:2]>=(3,12))"],
                           capture_output=True, text=True).stdout.strip()
        if v == "True":
            return p
    return None


def install_basalt(base_dir):
    """Fetch Basalt's latest Linux release into engines/, check its sha256, give it its venv.
    Returns the path of bin/basalt or None."""
    py = _python312()
    if not py:
        print("Basalt's server needs Python 3.12 or newer, and none was found on this machine.")
        return None
    with urllib.request.urlopen(BASALT_RELEASE, timeout=30) as r:
        rel = json.load(r)
    asset = next(a for a in rel["assets"] if a["platform"] == "linux-x64")
    dest_dir = os.path.join(base_dir, "engines")
    top = os.path.join(dest_dir, asset["name"][: -len(".tar.gz")])
    binary = os.path.join(top, "bin", "basalt")
    if not os.path.isfile(binary):
        print(f"Basalt {rel['tag']} for Linux x86-64: {asset['size'] / 1024 ** 2:.0f} MB, plus its Python packages.")
        if not _ask("Download and install it into engines/ now?"):
            return None
        os.makedirs(dest_dir, exist_ok=True)
        archive = os.path.join(dest_dir, asset["name"])
        url = BASALT_ASSET.format(tag=rel["tag"], name=asset["name"])
        print(f"Downloading {url} ...")
        urllib.request.urlretrieve(url, archive)
        h = hashlib.sha256()
        with open(archive, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != asset["sha256"]:
            os.remove(archive)
            print("The archive's checksum doesn't match the release's; it was deleted. Try again later.")
            return None
        with tarfile.open(archive) as t:
            t.extractall(dest_dir, filter="data")
        os.remove(archive)
    venv = os.path.join(top, ".venv")
    if not os.path.isfile(os.path.join(venv, "bin", "python")):
        print("Setting up Basalt's Python packages ...")
        if shutil.which("uv") and os.path.exists(os.path.join(top, "uv.lock")):
            subprocess.run(["uv", "sync"], cwd=top, check=True)          # the versions uv.lock pins
        else:
            subprocess.run([py, "-m", "venv", venv], check=True)
            req = os.path.join(top, "requirements.txt")
            if os.path.exists(req):
                deps = ["-r", req]
            else:                                                       # pyproject.toml's pinned list
                import tomllib
                with open(os.path.join(top, "pyproject.toml"), "rb") as f:
                    deps = tomllib.load(f)["project"]["dependencies"]
            subprocess.run([os.path.join(venv, "bin", "pip"), "install", *deps], check=True)
    doctor = subprocess.run([binary, "doctor"], cwd=top, capture_output=True, text=True)
    print("Basalt's own check (basalt doctor):")
    print((doctor.stdout + doctor.stderr).rstrip())
    return binary


# --- Qwen4: Basalt on Blackwell, llama.cpp elsewhere ------------------------------------------

def _vram_gb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
        return max(int(x) for x in out.split()) / 1024
    except Exception:
        return 0.0


def _ram_gb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) / 1024 ** 2
    return 0.0


def pick_quant(quants, models_dir=None):
    """The largest quant in `quants` (largest first) that fits this machine's VRAM plus most of its RAM and,
    when models_dir is given, the free disk space there (with 2 GB to spare).
    Returns (quant, size_gb, why); quant is None if even the smallest doesn't fit."""
    memory = _vram_gb() + 0.75 * _ram_gb() - 4
    disk = _free_bytes(models_dir) / GB - 2 if models_dir else float("inf")
    for quant, size in quants:
        if size <= memory and size <= disk:
            bigger = [q for q, sz in quants if sz > size and sz <= memory]
            why = (f"the largest that fits this machine's {_vram_gb():.0f} GB GPU plus {_ram_gb():.0f} GB RAM"
                   if not bigger else
                   f"the largest that fits the {disk + 2:.0f} GB free on disk; with more free space it would take "
                   f"{bigger[0]} (fits the {_vram_gb():.0f} GB GPU plus {_ram_gb():.0f} GB RAM)")
            return quant, size, why
    smallest = quants[-1][1]
    why = (f"even the smallest ({smallest:.0f} GB) needs more than "
           + (f"the {disk + 2:.0f} GB free on disk" if smallest > disk else
              f"this machine's GPU plus RAM can hold"))
    return None, smallest, why


def qwen4_quant(models_dir=None):
    return pick_quant(QWEN4_GGUF_QUANTS, models_dir)


def inkling_quant(models_dir=None):
    return pick_quant(INKLING_GGUF_QUANTS, models_dir)


def inkling_gguf_path(models_dir, quant):
    return os.path.join(models_dir, "inkling-gguf", f"Inkling-2-Mini-{quant}.gguf")


def qwen4_gguf_items(quant):
    folder = os.path.join("qwen4-gguf", quant)
    return [(QWEN4_GGUF_REPO, f"{quant}/Qwen4-35B-A3B-{quant}-0000{i}-of-00002.gguf", "qwen4-gguf", 0)
            for i in (1, 2)]


GGUF_FALLBACK = {"qwen4": ("q4", "Qwen4"), "inkling": ("ik", "Inkling 2 Mini")}


def pick_engine(key):
    """qwen4 and inkling run on Basalt where the GPU is Blackwell, and on llama.cpp (the q4 / ik entries)
    everywhere else."""
    if key not in GGUF_FALLBACK:
        return key
    ok, why = basalt_can_run()
    if ok:
        return key
    other, name = GGUF_FALLBACK[key]
    print(f"Basalt can't run here ({why.split(';')[-1].strip()}), so {name} runs on llama.cpp on this machine.")
    return other


# --- what manage.py calls ---------------------------------------------------------------------

def status(key, mg):
    """A short tag for the menu: '' when ready, else what's missing."""
    if key == "q4":
        if not os.path.exists(mg.VARIANTS["q4"]["model_path"]):
            quant, size, _ = qwen4_quant(mg.MODELS_DIR)
            return f"  [not downloaded, {quant or 'none fits'}, {size:.0f} GB]"
        return "" if llama_ready(mg.LLAMA_SERVER) else "  [needs llama.cpp]"
    if key == "ik":
        if not os.path.exists(mg.VARIANTS["ik"]["model_path"]):
            quant, size, _ = inkling_quant(mg.MODELS_DIR)
            return f"  [not downloaded, {quant or 'none fits'}, {size:.0f} GB]"
        if not llama_ready(mg.LLAMA_SERVER):
            return "  [needs llama.cpp]"
        return "" if llama_supports(mg.LLAMA_SERVER, INKLING_ARCH) else "  [needs a newer llama.cpp]"
    if key in GGUF_FALLBACK and not basalt_can_run()[0]:
        return "  [this GPU isn't RTX 50-series: runs on llama.cpp here]"
    if key in SOURCES:
        missing = [s for s in SOURCES[key] if not os.path.exists(os.path.join(mg.MODELS_DIR, s[2], s[1]))]
        if missing:
            return f"  [not downloaded, {sum(s[3] for s in missing):.0f} GB]"
        if not llama_ready(mg.LLAMA_SERVER):
            return "  [needs llama.cpp]"
        return ""
    if key == "qwen4":
        parts = []
        if not os.path.isfile(mg.QWEN4_BASALT_BIN):
            parts.append("needs Basalt")
        if not os.path.isfile(mg.QWEN4_PACK):
            parts.append(f"not downloaded, {QWEN4_PACK_SOURCE[2]:.0f} GB")
        return f"  [{', '.join(parts)}]" if parts else ""
    if key in mg.EXTERNAL_VARIANTS:
        cfg = mg.EXTERNAL_VARIANTS[key]
        cmd = cfg.get("launch_cmd")
        if cmd and not os.path.isfile(cmd[0]):
            return "  [not set up on this machine]"
        if not cmd and cfg.get("launch_args") and not shutil.which("strata"):
            return "  [not set up on this machine]"
    return ""


def ensure(key, mg, router_enabled):
    """Make `key` runnable, asking before each download or build. Returns (ok, router_enabled)."""
    if key == "q4" and not os.path.exists(mg.VARIANTS["q4"]["model_path"]):
        quant, size, why = qwen4_quant(mg.MODELS_DIR)
        if quant is None:
            print(f"Qwen4 can't be downloaded here: {why}. Free some space, or set ASMC_AI_MODELS_DIR "
                  f"to a folder on a bigger drive.")
            return False, router_enabled
        print(f"Qwen4 on llama.cpp: picked {quant} ({size:.0f} GB), {why}. "
              f"What doesn't fit on the GPU stays in RAM.")
        if not _download_files(qwen4_gguf_items(quant), mg.MODELS_DIR):
            return False, router_enabled
        path = os.path.join(mg.MODELS_DIR, "qwen4-gguf", quant, f"Qwen4-35B-A3B-{quant}-00001-of-00002.gguf")
        save_setting(mg.BASE_DIR, "QWEN4_GGUF", path)
        mg.VARIANTS["q4"]["model_path"] = path
    if key == "ik" and not os.path.exists(mg.VARIANTS["ik"]["model_path"]):
        quant, size, why = inkling_quant(mg.MODELS_DIR)
        if quant is None:
            print(f"Inkling 2 Mini can't be downloaded here: {why}. Free some space, or set ASMC_AI_MODELS_DIR "
                  f"to a folder on a bigger drive.")
            return False, router_enabled
        print(f"Inkling 2 Mini on llama.cpp: picked {quant} ({size:.0f} GB), {why}. "
              f"What doesn't fit on the GPU stays in RAM.")
        name = os.path.basename(inkling_gguf_path(mg.MODELS_DIR, quant))
        if not _download_files([(INKLING_GGUF_REPO, name, "inkling-gguf", size)], mg.MODELS_DIR):
            return False, router_enabled
        path = inkling_gguf_path(mg.MODELS_DIR, quant)
        save_setting(mg.BASE_DIR, "INKLING_GGUF", path)
        mg.VARIANTS["ik"]["model_path"] = path
    if key == "ik":
        if not llama_ready(mg.LLAMA_SERVER):
            binary = build_llama(mg.BASE_DIR)
        elif not llama_supports(mg.LLAMA_SERVER, INKLING_ARCH):
            print("This llama.cpp build is older than its Inkling 2 Mini support, so it needs the newest source "
                  "and a rebuild.")
            binary = build_llama(mg.BASE_DIR, update=True)
        else:
            binary = mg.LLAMA_SERVER
        if not binary:
            return False, router_enabled
        if not llama_supports(binary, INKLING_ARCH):
            print(f"{binary} still doesn't know Inkling 2 Mini's architecture; nothing was started.")
            return False, router_enabled
        mg.LLAMA_SERVER = binary
        return True, router_enabled
    if key == "q4":
        if not llama_ready(mg.LLAMA_SERVER):
            binary = build_llama(mg.BASE_DIR)
            if not binary:
                return False, router_enabled
            mg.LLAMA_SERVER = binary
        return True, router_enabled
    if key in SOURCES:
        if not _download_files(SOURCES[key], mg.MODELS_DIR):
            return False, router_enabled
        if not llama_ready(mg.LLAMA_SERVER):
            print(f"These models run on llama.cpp's server, and it isn't on this machine "
                  f"(looked for '{mg.LLAMA_SERVER}').")
            binary = build_llama(mg.BASE_DIR)
            if not binary:
                return False, router_enabled
            mg.LLAMA_SERVER = binary
    if key in SOURCES or key == "auto":
        if router_enabled and not os.path.exists(mg.ROUTER_MODEL_PATH):
            print(f"{mg.ROUTER_NAME}, which switches models by itself, needs a small 0.8 GB model that isn't here.")
            if not _download_files(SOURCES["router"], mg.MODELS_DIR):
                if key == "auto":
                    return False, router_enabled
                print(f"Going on without {mg.ROUTER_NAME} (same as --no-router).")
                router_enabled = False
        if key == "auto" and not llama_ready(mg.LLAMA_SERVER):
            binary = build_llama(mg.BASE_DIR)
            if not binary:
                return False, router_enabled
            mg.LLAMA_SERVER = binary
        return True, router_enabled
    if key == "qwen4":
        if mg.external_health_ok(key):
            return True, router_enabled
        if not os.path.isfile(mg.QWEN4_BASALT_BIN):
            ok, why = basalt_can_run()
            if not ok:
                print(f"Qwen4 here runs on the Basalt engine, and {why}.\n"
                      f"The llama.cpp models (r, u, s, v, c) run on this machine.")
                if not _ask("Install Basalt anyway, in case a newer release supports this GPU?", default=False):
                    return False, router_enabled
            print(f"Qwen4 runs on the Basalt engine, which isn't on this machine ({why}).")
            binary = install_basalt(mg.BASE_DIR)
            if not binary:
                return False, router_enabled
            save_setting(mg.BASE_DIR, "QWEN4_BASALT_BIN", binary)
        if not os.path.isfile(mg.QWEN4_PACK):
            repo, filename, approx = QWEN4_PACK_SOURCE
            pack_dir = os.path.dirname(mg.QWEN4_PACK)
            if os.path.basename(mg.QWEN4_PACK) != filename:
                pack_dir = os.path.join(mg.MODELS_DIR, "qwen4")
            if not _download_files([(repo, filename, "", approx)], pack_dir):
                return False, router_enabled
            save_setting(mg.BASE_DIR, "QWEN4_PACK", os.path.join(pack_dir, filename))
        return "restart", router_enabled
    if key in mg.EXTERNAL_VARIANTS and status(key, mg):
        print(f"'{key}' runs on an engine that has to be set up by hand on this machine; see the README's\n"
              f"external engines section. Pick one of the llama.cpp models, or qwen4, instead.")
        return False, router_enabled
    return True, router_enabled
