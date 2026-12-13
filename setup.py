import json
import os
import subprocess
import sys
from pathlib import Path

def run(cmd, env=None):
    print(f"[Hi3D Setup] Running: {' '.join(cmd)}", flush=True)
    subprocess.check_call(cmd, env=env)

def resolve_ext_dir() -> Path:
    if len(sys.argv) > 1:
        arg1 = sys.argv[1].strip()
        if arg1.startswith("{"):
            try:
                payload = json.loads(arg1)
                if payload.get("ext_dir"):
                    return Path(payload["ext_dir"])
            except Exception:
                pass
        for i, arg in enumerate(sys.argv):
            if arg == "--ext-dir" and i + 1 < len(sys.argv):
                return Path(sys.argv[i + 1])
    return Path(os.path.abspath(__file__)).parent

def main():
    ext_dir = resolve_ext_dir()
    venv_dir = ext_dir / "venv"

    if not venv_dir.exists():
        run([sys.executable, "-m", "venv", str(venv_dir)])

    if os.name == "nt":
        py = str(venv_dir / "Scripts" / "python.exe")
    else:
        py = str(venv_dir / "bin" / "python")

    run([py, "-m", "pip", "install", "--upgrade", "pip", "wheel", "setuptools"])

    torch_index = "/".join(["https:/", "download.pytorch.org", "whl", "cu124"])
    hi3d_repo = "/".join(["git+https:/", "github.com", "hi3d-official", "Hi3Dv1.0.git"])

    run([
        py, "-m", "pip", "install",
        "torch", "torchvision",
        "--index-url", torch_index,
    ])

    run([
        py, "-m", "pip", "install",
        "transformers>=4.46.0",
        "diffusers",
        "accelerate",
        "huggingface_hub",
        "safetensors",
        "omegaconf",
        "einops",
        "timm",
        "trimesh",
        "pillow",
        "numpy",
        "scipy",
        "pyfqmr",
        "nvidia-cuda-nvrtc-cu12",
        "nvidia-cuda-runtime-cu12",
        "spconv-cu124",
        "triton-windows",
    ])

    run([
        py, "-m", "pip", "install",
        "--ignore-requires-python",
        "--no-deps",
        hi3d_repo,
    ])

    print("[Hi3D Setup] Completed successfully.", flush=True)

if __name__ == "__main__":
    main()
