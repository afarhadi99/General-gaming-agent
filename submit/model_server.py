"""Starts the vision model on Kaggle's GPU, next to the notebook that plays: python model_server.py <folder of the player>

It runs as a program of its own, so whatever goes wrong here, the games go on without it. When the model answers, its address is written to
model.json in the player's folder, where harness/model_player.py finds it. Everything it needs is attached to the notebook (there is no internet):
  dfranzen/pennyroyal-v253                               a build of the SGLang server for this GPU, with all its parts (needs Python 3.12)
  dfranzen/intel-qwen3.8-flash-next-w4a16-autoround      the model, Qwen3.8-Flash-Next in 4 bits
  dfranzen/albucino-qwen3-8-flash-next-drafter           a small helper model that makes it two to three times as fast (optional)
  the output of ozertuu/gga-0-414-sglang-cache-builder   the same server already unpacked, which saves several minutes (optional)
The server's settings are the ones these authors worked out and published. The code is ours."""
import json, os, re, shutil, subprocess, sys, threading, time, urllib.error, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
INPUT, HOME = Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input")), Path(os.environ.get("MODEL_HOME", "/tmp/sgl-intel"))      # the unpacked server only works in this folder
PORT, NAME, START = int(os.environ.get("MODEL_PORT", 8001)), "flashnext", time.time()
def say(*a): print(f"[{time.time() - START:5.0f} s]", *a, flush=True)
def run(cmd, **k): r = subprocess.run([str(c) for c in cmd], text=True, capture_output=True, **k); assert r.returncode == 0, f"{cmd[0]} failed: {(r.stderr or r.stdout)[-1500:]}"; return r.stdout
def find(name, inside=None, need=True):
    """The first file or folder of this name among the inputs. Kaggle has moved its folders before, so look rather than trust a path."""
    got = sorted((inside or INPUT).rglob(name), key=lambda p: (len(p.parts), str(p))); assert got or not need, f"{name} is not attached"; return got[0] if got else None
def pythons():
    """Places where a Python 3.12 may be, the usual ones first."""
    return [shutil.which("python3.12"), "/usr/bin/python3.12", "/usr/local/bin/python3.12", "/opt/conda/bin/python3.12", *sorted(Path("/opt/conda/envs").glob("*/bin/python3.12")), *sorted(Path("/root/.local/share/uv/python").glob("cpython-3.12*/bin/python3.12"))]
def is312(exe):
    try: return subprocess.run([str(exe), "-c", "import sys; print(sys.version_info[:2] == (3, 12))"], text=True, capture_output=True, timeout=30).stdout.strip() == "True"
    except (OSError, subprocess.TimeoutExpired): return False

def models():
    """Folders of the big model and of its helper, told apart by what their configs say."""
    big = small = None
    for c in sorted(INPUT.rglob("config.json")):
        try: q = json.loads(c.read_text()).get("quantization_config") or {}
        except (ValueError, OSError): continue
        if not (c.parent / "model.safetensors.index.json").exists(): continue
        if q.get("quant_method") == "auto-round" and q.get("bits") == 4: big = big or c.parent
        elif "mtp_routed_experts" in q.get("config_groups", {}): small = small or c.parent
    assert big, "the model (W4A16 AutoRound) is not attached"; return big, small

def shards(folder):
    """The weight files the server reads, in its order (tools() asks it to sort them)."""
    have = sorted(Path(folder).glob("*.safetensors")); index = Path(folder) / "model.safetensors.index.json"
    try: named = set(json.loads(index.read_text())["weight_map"].values())
    except (OSError, ValueError, KeyError): return have
    return [f for f in have if f.name in named] or have
def loaded(n, log):
    """How many of its n weight files the server has taken in, by its own log."""
    try: return max([int(a) for a, b in re.findall(r"\| (\d+)/(\d+) \[", log.read_text(errors="replace")) if int(b) == n], default=0)
    except OSError: return 0
def memory():
    try: return " | memory free for files: %.0f of %.0f GB" % tuple(int(re.search(k + r":\s+(\d+)", Path("/proc/meminfo").read_text())[1]) / 1e6 for k in ("MemAvailable", "MemTotal"))
    except (OSError, TypeError): return ""

def read_ahead(folders, piece=32 * 2 ** 20, ahead=float(os.environ.get("AHEAD_GB", 45)) * 1e9, log=None, patience=150, readers=32):
    """Reads the weights with several threads, in the background: Kaggle's input folder is slow for one reader, and what was read stays in memory, where the server finds it.
    But the weights are bigger than the memory that is left, so never more than `ahead` bytes before the file the server is at: what is read too early is thrown out again before it is used.
    Many readers, because on some of Kaggle's computers one reader gets ten times less than on others."""
    log = log or HOME / "server.log"; t = time.time(); big = shards(folders[0]); size = [f.stat().st_size for f in big]; files = big + [f for d in folders[1:] if d for f in shards(d)]; done = [0]; on = [True]
    def one(part):
        with open(part[0], "rb", buffering=0) as f: f.seek(part[1]); n = f.readinto(bytearray(piece))
        done[0] += n or 0
    def tell():
        while on[0]:
            time.sleep(60)
            if on[0]: say(f"read ahead {done[0] / 1e9:.0f} GB so far, the server has {loaded(len(big), log)} of {len(big)} files{memory()}")
    def tidy():
        """The server means to throw a file out of memory once it is loaded, but still holds on to it at that moment, so all of them stay and push out what comes next. We do it again when it is two files on."""
        gone, end = 0, time.time() + 1800
        while gone < len(big) and time.time() < end:
            now = loaded(len(big), log)
            for f in big[gone:now if now == len(big) else max(gone, now - 1)]:
                fd = os.open(f, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd); gone += 1
            time.sleep(1)
    threading.Thread(target=tidy, daemon=True).start()
    threading.Thread(target=tell, daemon=True).start()
    try:
        with ThreadPoolExecutor(readers) as pool:
            at, k, moved, free, waiting = 0, 0, time.time(), False, []
            for f in files:
                for o in range(0, f.stat().st_size, piece):
                    while True:
                        waiting = [w for w in waiting if not w.done()]
                        if len(waiting) < 2 * readers and (free or at - sum(size[:k]) < ahead): break
                        time.sleep(.05 if len(waiting) >= 2 * readers else .5); now = loaded(len(big), log)
                        if now != k: k, moved = now, time.time()
                        elif at - sum(size[:k]) >= ahead and time.time() - moved > patience and not waiting: free = True; say("the server says nothing about its files: reading on without waiting for it")
                    waiting.append(pool.submit(one, (f, o))); at += piece if o + piece < f.stat().st_size else f.stat().st_size - o
            [w.result() for w in waiting]
        say(f"read ahead {done[0] / 1e9:.1f} GB in {time.time() - t:.0f} s{memory()}")
    except Exception as e: say("reading ahead failed:", type(e).__name__, e)
    on[0] = False

def last_line(f):
    """The newest line of the server's log, in short."""
    try:
        with open(f, "rb") as q: q.seek(max(0, f.stat().st_size - 4000)); text = q.read().decode(errors="replace")
        return next((l.strip()[-220:] for l in reversed(re.split(r"[\r\n]", text)) if l.strip()), "nothing yet")
    except OSError: return "no log yet"

def install():
    """The server with its own Python. Unpacks a ready-made copy if one is attached, else installs it from the attached parts."""
    HOME.mkdir(parents=True, exist_ok=True); venv = HOME / "venv"; py = venv / "bin/python"
    if (venv / "bin/sglang").is_file() and is312(py): return py
    base = next((p for p in pythons() if p and is312(p)), None); assert base, "no Python 3.12 on this computer: choose an image that has one"
    ready = next(iter(sorted(INPUT.rglob("sgl-intel-prebuilt.tar*"))), None)
    if ready:                                                               # the Python and the driver it was made with belong to another computer: use ours, and take no links to outside from it
        say("unpacking", ready.name); shutil.rmtree(venv, ignore_errors=True); run([base, "-m", "venv", "--without-pip", venv]); run(["tar", *(["-I", "zstd"] if ready.suffix == ".zst" else []), "--exclude=venv/bin/python*", "--exclude=venv/pyvenv.cfg", "--exclude=*/libcuda.so", "-xf", ready, "-C", HOME])
        if (venv / "bin/sglang").is_file() and is312(py): return py
        say("that copy is not complete")
    lock = find("requirements.lock"); wheels = lock.parent / "wheels" if (lock.parent / "wheels").is_dir() else find("wheels"); uv = HOME / "uv"; say("installing from", wheels); shutil.rmtree(venv, ignore_errors=True)
    with zipfile.ZipFile(find("uv-*.whl", wheels)) as z: uv.write_bytes(z.read(next(n for n in z.namelist() if n.endswith("/uv"))))
    uv.chmod(0o755); env = {**os.environ, "UV_OFFLINE": "1", "UV_PYTHON_DOWNLOADS": "never"}; run([uv, "venv", "--python", base, venv], env=env); pip = [uv, "pip", "install", "--python", py, "--no-index", "--find-links", wheels]
    run([*pip, "-r", lock], env=env); run([*pip, "--reinstall", "--no-deps", find("sglang-*.whl", wheels)], env=env); return py

def tools(py):
    """The GPU compiler that comes with the server, with the links its linker looks for, and the environment to run in."""
    cu = next(iter(sorted((HOME / "venv").glob("lib/python*/site-packages/nvidia/cu13"))), None); assert cu, "the GPU compiler is missing from the server's parts"
    if not (cu / "lib64").exists(): (cu / "lib64").symlink_to("lib")
    for f in (cu / "lib").glob("*.so.*"):
        link = f.with_name(re.sub(r"\.so\..*$", ".so", f.name))
        if not link.exists(): link.unlink(missing_ok=True); link.symlink_to(f.name)
    if not (cu / "lib/libcuda.so").exists():
        d = next((p for q in ("/usr/local/nvidia/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/local/nvidia/lib") for p in sorted(Path(q).glob("libcuda.so*"))), None); assert d, "no GPU driver: is the accelerator set to RTX Pro 6000?"
        (cu / "lib/libcuda.so").unlink(missing_ok=True); (cu / "lib/libcuda.so").symlink_to(d.resolve())
    cache = HOME / "cache"; env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}; cxx = next((c for c in ("g++-15", "g++-14", "g++-13", "g++-12", "g++-11", "g++") if shutil.which(c)), "g++")
    env.update({k: "1" for k in ("PYTHONNOUSERSITE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE", "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN", "SGLANG_ENABLE_SM120_LOWM_BF16_GEMM")})
    env.update({k: "0" for k in ("SGLANG_SM120_ONLINE_MXFP8", "SGLANG_SM120_LOWM_FP8_WEIGHT", "SGLANG_SM120_LM_HEAD_FP8", "NUMPY_MADVISE_HUGEPAGE")}); env.update({k: "8" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "MAX_JOBS", "CMAKE_BUILD_PARALLEL_LEVEL", "FLASHINFER_NINJA_JOBS", "TORCHINDUCTOR_COMPILE_THREADS")})
    for k, sub in dict(HF_HOME="huggingface", TORCH_HOME="torch", CUDA_CACHE_PATH="cuda", TORCHINDUCTOR_CACHE_DIR="torchinductor", TRITON_CACHE_DIR="triton", FLASHINFER_WORKSPACE_BASE="flashinfer", SGLANG_CACHE_DIR="sglang", SGLANG_JIT_CACHE_DIR="sglang/jit").items(): (cache / sub).mkdir(parents=True, exist_ok=True); env[k] = str(cache / sub)
    env.update(XDG_CACHE_HOME=str(cache), CUDA_HOME=str(cu), CUDACXX=str(cu / "bin/nvcc"), PATH=f"{cu}/bin:{HOME}/venv/bin:{env.get('PATH', '')}", LD_LIBRARY_PATH=f"{cu}/lib64:{cu}/lib:{env.get('LD_LIBRARY_PATH', '')}", CC=cxx.replace("g++", "gcc"), CXX=cxx, CUDAHOSTCXX=cxx, TORCH_CUDA_ARCH_LIST="12.0",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", FLASHINFER_NVCC_THREADS="2", SGLANG_MAMBA_CONV_DTYPE="bfloat16", SGLANG_NUMA_BIND_V2="false", SGLANG_SORT_WEIGHT_FILES="0", SGLANG_MM_PREPROCESS_DEVICE="cpu", TOKENIZERS_PARALLELISM="false")
    return env

def helper(small, big):
    """The helper model's config names its parts in a way this server does not know. The inputs can't be changed, so make a folder of links beside a corrected config."""
    c = json.loads((small / "config.json").read_text()); part = r"mtp\.layers\.0\.mlp\.experts"; c["quantization_config"]["config_groups"]["mtp_routed_experts"]["targets"] = [rf"re:^{part}\.[0-9]+\.(gate_proj|up_proj|down_proj)$"]; c["quantization_config"]["ignore"] = [rf"re:^(?!{part}(?:\.|$)).*"]
    out = HOME / "helper"; shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True); (out / "config.json").write_text(json.dumps(c))
    for f in [*small.glob("*.safetensors*"), *(big / n for n in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "preprocessor_config.json", "generation_config.json"))]:
        if f.is_file(): (out / f.name).symlink_to(f.resolve())
    return out

def command(big, small):
    a = [HOME / "venv/bin/sglang", "serve", "--model-path", big, "--served-model-name", NAME, "--host", "127.0.0.1", "--port", PORT, "--trust-remote-code", "--load-format", "safetensors", "--model-loader-extra-config", '{"enable_multithread_load":false}', "--weight-loader-prefetch-checkpoints", "--weight-loader-drop-cache-after-load",
         "--tensor-parallel-size", 1, "--dtype", "bfloat16", "--quantization", "auto-round", "--kv-cache-dtype", "fp8_e4m3", "--mem-fraction-static", .94, "--context-length", 32768, "--page-size", 64, "--max-running-requests", 2, "--chunked-prefill-size", 8192, "--max-prefill-tokens", 16384, "--cuda-graph-max-bs-decode", 2, "--cuda-graph-bs-decode", 1, 2,
         "--mamba-ssm-dtype", "bfloat16", "--max-mamba-cache-size", 16, "--mamba-radix-cache-strategy", "extra_buffer", "--mamba-track-interval", 64, "--mamba-backend", "flashinfer", "--linear-attn-decode-backend", "flashinfer", "--linear-attn-prefill-backend", "flashinfer", "--moe-runner-backend", "auto", "--ple-offload-embedding", "--gdn-mtp-cache-mode", "none",
         "--mm-feature-transport", "cpu", "--image-processor-backend", "pil", "--reasoning-parser", "qwen3", "--schedule-policy", "lpm", "--watchdog-timeout", 1800]
    if (big / "chat_template.jinja").is_file(): a += ["--chat-template", big / "chat_template.jinja"]
    if small: a += ["--speculative-algorithm", "NEXTN", "--speculative-num-steps", 3, "--speculative-eagle-topk", 1, "--speculative-num-draft-tokens", 4, "--speculative-draft-model-path", small, "--speculative-draft-model-quantization", "compressed-tensors", "--speculative-moe-runner-backend", "auto", "--speculative-draft-kv-cache-dtype", "fp8_e4m3", "--speculative-accept-threshold-single", 1.0, "--speculative-accept-threshold-acc", 1.0]
    return [str(q) for q in a]

def warm(url):
    """One real question with a picture of the usual size, so that the first game does not pay for the first use. True if a proper answer came."""
    import cv2, numpy as np, base64
    pic = base64.b64encode(cv2.imencode(".jpg", np.full((640, 1024, 3), 60, np.uint8))[1]).decode(); q = {"model": NAME, "max_tokens": 4, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}, "messages": [{"role": "system", "content": "Answer with one word."}, {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + pic}}, {"type": "text", "text": "Say ok."}]}]}
    with urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(q).encode(), {"Content-Type": "application/json"}), timeout=180) as r: return bool(json.loads(r.read())["choices"][0]["message"])

def main(player):
    big, small = models(); say("model", big, "| helper", small); threading.Thread(target=read_ahead, args=([big, small],), daemon=True).start(); py = install(); env = tools(py); cmd = command(big, helper(small, big) if small else None); url = f"http://127.0.0.1:{PORT}"; told = player / "model.json"
    for attempt in range(3):
        told.unlink(missing_ok=True); say("starting the server, attempt", attempt + 1); p = subprocess.Popen(cmd, env=env, stdout=open(HOME / "server.log", "ab"), stderr=subprocess.STDOUT); up = False; told_at, knocks = time.time(), 0
        while p.poll() is None:
            if not up:
                try:
                    with urllib.request.urlopen(url + "/v1/models", timeout=3) as r: there = r.status == 200
                    if there:
                        knocks += 1
                        try: up = warm(url)
                        except Exception as e:                              # it is there and does not answer: that must be seen
                            if knocks < 4 or knocks % 30 == 0: say(f"the server is there, but question {knocks} failed: {type(e).__name__} {e}", e.read()[:300] if isinstance(e, urllib.error.HTTPError) else "")
                except Exception: pass
                if time.time() - told_at > 60: told_at = time.time(); say("still waiting. The server's log says:", last_line(HOME / "server.log"))
                if up: told.with_suffix(".new").write_text(json.dumps({"url": url, "name": NAME})); told.with_suffix(".new").replace(told); say("the model answers")
            time.sleep(2)
        say(f"the server stopped with code {p.returncode}. Its last words:\n" + (HOME / "server.log").read_text(errors="replace")[-3000:]); time.sleep(5)
    told.unlink(missing_ok=True); say("giving up on the model: the skills play alone")

if __name__ == "__main__":
    try: main(Path(sys.argv[1]))
    except Exception as e: say("no model:", type(e).__name__, e)
