"""
GPU Diagnostic Script for BidComply
====================================
Run with:
    python scripts/check_gpu.py

Checks:
  1. PyTorch CUDA availability & device info
  2. config.TORCH_DEVICE resolution (respects FORCE_CPU)
  3. sentence-transformers device selection
  4. EasyOCR GPU flag
  5. Quick tensor smoke-test (CPU and optionally CUDA)
"""
import sys
import os

# Ensure project root is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

print("=" * 60)
print("BidComply GPU Diagnostic")
print("=" * 60)

# ── 1. PyTorch ─────────────────────────────────────────────────
try:
    import torch
    print(f"\n[PyTorch]  version       : {torch.__version__}")
    print(f"[PyTorch]  CUDA available : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            vram = props.total_memory / (1024 ** 3)
            print(f"[PyTorch]  GPU {i}           : {props.name}  |  VRAM={vram:.1f} GB  |  CUDA {props.major}.{props.minor}")
        # Smoke-test: create a tensor on CUDA
        t = torch.tensor([1.0, 2.0, 3.0], device="cuda")
        print(f"[PyTorch]  CUDA tensor OK : {t}")
    else:
        print("[PyTorch]  No CUDA device detected — CPU-only mode.")
except ImportError:
    print("[PyTorch]  NOT INSTALLED")

# ── 2. Config device resolution ────────────────────────────────
try:
    from procedures.app_config import config
    print(f"\n[Config]   FORCE_CPU     : {config._force_cpu}")
    print(f"[Config]   TORCH_DEVICE  : {config.TORCH_DEVICE}")
except Exception as e:
    print(f"[Config]   ERROR: {e}")

# ── 3. SentenceTransformers ────────────────────────────────────
try:
    from sentence_transformers import SentenceTransformer
    from procedures.app_config import config
    model = SentenceTransformer("all-MiniLM-L6-v2", device=config.TORCH_DEVICE)
    emb = model.encode("GPU diagnostic test")
    print(f"\n[SentenceTransformers]  device={config.TORCH_DEVICE}  embedding_dim={len(emb)}")
except Exception as e:
    print(f"\n[SentenceTransformers]  ERROR: {e}")

# ── 4. EasyOCR ────────────────────────────────────────────────
try:
    from procedures.app_config import config
    gpu_flag = config.TORCH_DEVICE == "cuda"
    import easyocr
    reader = easyocr.Reader(["en"], gpu=gpu_flag)
    print(f"\n[EasyOCR]   GPU flag={gpu_flag}  — initialized OK")
except Exception as e:
    print(f"\n[EasyOCR]   ERROR: {e}")

print("\n" + "=" * 60)
print("Diagnostic complete.")
print("=" * 60)
