"""Verify the published Coder V2 pair offline. No execution of generated code."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

CODER = Path(__file__).resolve().parents[1] / "LateBind-Coder-V2"
ARCHIVE = CODER / "s4000"


def verify(folder, manifest):
    entries = (folder / manifest).read_text(encoding="utf-8").splitlines()
    for line in entries:
        expected, rel = line.split(maxsplit=1)
        file = folder / rel
        with file.open("rb") as src:
            digest = hashlib.sha256()
            for chunk in iter(lambda: src.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {file}")
    print(f"{manifest} OK ({len(entries)})", flush=True)


def run(*args):
    subprocess.run([sys.executable, "-u", *args], cwd=CODER, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--bench", action="store_true", help="3 warmups + 16 timed paired FP32 updates on fresh models")
    args = parser.parse_args()
    import torch
    device = args.device
    print("Python", sys.version.split()[0], "torch", torch.__version__,
          "target", device, "torch CUDA", torch.version.cuda, flush=True)
    if device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA unavailable. Check the driver and torch build. No CPU fallback.")
        print(torch.cuda.get_device_name(), "capability", torch.cuda.get_device_capability(),
              "built architectures", torch.cuda.get_arch_list(), flush=True)
        torch.backends.cuda.matmul.allow_tf32 = False
        x = torch.ones((128, 128), device=device, dtype=torch.float32)
        if not (x @ x == 128).all().item():
            raise RuntimeError("CUDA FP32 matmul failed")
        torch.cuda.synchronize()
    torch.set_num_threads(3)
    verify(ARCHIVE, "SHA256SUMS")
    run("prepare.py")
    verify(CODER, "data.sha256")
    run("s4000/restore.py")
    print("CPU cache and causality checks on randomly initialized models", flush=True)
    run("check.py")
    os.chdir(CODER)
    sys.path.insert(0, str(CODER))
    from dataset import Codec
    from infer import greedy
    from model import Model, N_PARAMS
    codec = Codec()
    example = {"task": "Use a loop to sum squares for elements of nums that are positive.",
               "sig": "def solve(nums):"}
    print(example["task"], flush=True)
    with zipfile.ZipFile(ARCHIVE / "weights.zip") as archive, torch.inference_mode():
        if codec.v != json.loads(archive.read("vocab.json")):
            raise ValueError("The two vocabularies differ.")
        for kind in ("late", "transformer"):
            net = Model(kind)
            weights = torch.load(io.BytesIO(archive.read(kind + ".pt")),
                                 map_location="cpu", weights_only=True)
            net.load_state_dict(weights, strict=True)
            if sum(p.numel() for p in net.parameters()) != N_PARAMS or N_PARAMS != 7137920:
                raise ValueError("Parameter count mismatch")
            if not all(torch.isfinite(p).all().item() for p in net.parameters()):
                raise ValueError(f"Non-finite weights in {kind}")
            net.to(device).eval()
            seq, done = greedy(net, [codec.prompt(example)])[0]
            print(kind, N_PARAMS, "EOS" if done else "limit", flush=True)
            print(example["sig"] + "\n" + codec.dec(seq), flush=True)
            del weights, net
    if args.bench:
        out = tempfile.mkdtemp(prefix=f"bench-{device}-", dir=CODER)
        print("Throwaway FP32 training, output:", out, flush=True)
        run("train.py", "bench", "--device", device, "--precision", "fp32",
            "--batch-tokens", "2048", "--steps", "16", "--out", out)
        stats = json.loads((Path(out) / "summary.json").read_text())
        if stats["steps"] != 16 or not stats["measured"] or not stats["pair_progress_tokens_s"]:
            raise RuntimeError("Incomplete benchmark")
    print("PREFLIGHT_OK", device, "bench" if args.bench else "inference", flush=True)


if __name__ == "__main__":
    main()
