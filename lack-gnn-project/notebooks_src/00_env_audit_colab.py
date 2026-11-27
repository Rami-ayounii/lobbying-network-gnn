# %% [markdown]
# # 00 — Environment audit (LACK GNN project, Phase 0, Google Colab)
#
# **How to run:** Runtime → Change runtime type → *CPU* is fine for this notebook
# (a GPU runtime also works and records GPU details). Then Runtime → Run all.
# When asked, allow Google Drive access — outputs are saved to
# `MyDrive/lack-gnn-project/` because Colab's local disk is wiped when the session ends.
#
# Records Python, PyTorch, CUDA/GPU, RAM, disk, internet reachability of the official LACK
# source, and whether `rdflib` / `torch_geometric` (`RGCNConv`) work **without replacing
# the preinstalled torch/CUDA stack**. No credentials are read or printed.

# %%
from google.colab import drive
drive.mount("/content/drive")

import os
PROJECT = "/content/drive/MyDrive/lack-gnn-project"
for sub in ["data/raw", "data/processed", "data/splits", "artifacts/checkpoints",
            "artifacts/metrics", "artifacts/figures", "logs"]:
    os.makedirs(f"{PROJECT}/{sub}", exist_ok=True)
print("Project folder:", PROJECT)

# %%
import json, platform, shutil, subprocess, sys, time, importlib
from datetime import datetime, timezone

REPORT = {"platform_name": "google-colab",
          "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
REPORT["python"] = sys.version.split()[0]
REPORT["platform"] = platform.platform()
REPORT["cpu_count"] = os.cpu_count()
print("Python:", sys.version)
print("Platform:", platform.platform(), "| CPUs:", os.cpu_count())

# %%
def meminfo():
    info = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            info[k] = int(v.strip().split()[0])  # kB
    return info

mi = meminfo()
REPORT["ram_total_gb"] = round(mi["MemTotal"] / 1024**2, 2)
REPORT["ram_available_gb"] = round(mi["MemAvailable"] / 1024**2, 2)
for p in ["/content", PROJECT]:
    du = shutil.disk_usage(p)
    REPORT[f"disk_free_gb[{p}]"] = round(du.free / 1024**3, 2)
    REPORT[f"disk_total_gb[{p}]"] = round(du.total / 1024**3, 2)
print(json.dumps({k: v for k, v in REPORT.items() if "ram" in k or "disk" in k}, indent=1))

# %%
import torch
REPORT["torch"] = torch.__version__
REPORT["torch_cuda_build"] = torch.version.cuda
REPORT["cuda_available"] = torch.cuda.is_available()
REPORT["gpus"] = []
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        REPORT["gpus"].append({"name": p.name, "vram_gb": round(p.total_memory / 1024**3, 2)})
print("torch", torch.__version__, "| CUDA build", torch.version.cuda,
      "| cuda available", torch.cuda.is_available(), "|", REPORT["gpus"])
try:
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30).stdout)
except Exception as e:
    print("nvidia-smi unavailable:", type(e).__name__)

# %%
def version_of(mod):
    try:
        m = importlib.import_module(mod)
        return getattr(m, "__version__", "present (no __version__)")
    except Exception:
        return None

PKGS = ["numpy", "pandas", "scipy", "sklearn", "networkx", "matplotlib", "pyarrow",
        "rdflib", "torch_geometric", "torch_scatter", "torch_sparse", "pyg_lib"]
REPORT["preinstalled"] = {p: version_of(p) for p in PKGS}
print(json.dumps(REPORT["preinstalled"], indent=1))

# %%
import urllib.request
URLS = {
    "lack_download_page": "https://climatesense-project.eu/lack/download.html",
    "pypi": "https://pypi.org/simple/rdflib/",
}
REPORT["internet"] = {}
for name, url in URLS.items():
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "lack-gnn-research-notebook"})
        with urllib.request.urlopen(req, timeout=20) as r:
            REPORT["internet"][name] = {"status": r.status}
    except Exception as e:
        REPORT["internet"][name] = {"error": f"{type(e).__name__}: {e}"}
print(json.dumps(REPORT["internet"], indent=1))

# %%
# Install only what is missing; torch_geometric is pure-Python and does not pin torch.
missing = [p for p in ["rdflib", "torch_geometric"] if REPORT["preinstalled"].get(p) is None]
if missing:
    t0 = time.time()
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + missing,
                       capture_output=True, text=True)
    print(r.stdout[-2000:], r.stderr[-2000:])
    REPORT["pip_install_rc"] = r.returncode
    REPORT["pip_install_seconds"] = round(time.time() - t0, 1)
importlib.invalidate_caches()
REPORT["installed_this_session"] = {p: version_of(p) for p in ["rdflib", "torch_geometric"]}
REPORT["torch_after_install"] = importlib.import_module("torch").__version__
assert REPORT["torch_after_install"] == REPORT["torch"], "torch version changed — stop!"
print(REPORT["installed_this_session"], "| torch unchanged:", REPORT["torch_after_install"])

# %%
# Smoke test: rdflib parses Turtle; RGCNConv forward/backward
import rdflib
g = rdflib.Graph().parse(data="""
@prefix ex: <http://example.org/> .
ex:a ex:memberOf ex:b . ex:b ex:fundedBy ex:c .
""", format="turtle")
assert len(g) == 2

from torch_geometric.nn import RGCNConv
dev = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.randn(5, 8, device=dev, requires_grad=True)
edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], device=dev)
edge_type = torch.tensor([0, 1, 0, 1], device=dev)
conv = RGCNConv(8, 4, num_relations=2, num_bases=2).to(dev)
out = conv(x, edge_index, edge_type)
out.sum().backward()
REPORT["smoke_test"] = {"rdflib_parse": True, "rgcnconv_forward_backward": True,
                        "device": dev, "out_shape": list(out.shape)}
print(REPORT["smoke_test"])

# %%
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
out_path = f"{PROJECT}/logs/env_report_{'gpu' if torch.cuda.is_available() else 'cpu'}_{stamp}.json"
with open(out_path, "w") as f:
    json.dump(REPORT, f, indent=2)
print("Saved:", out_path)
print(json.dumps(REPORT, indent=2))
