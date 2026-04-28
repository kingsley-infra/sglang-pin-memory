"""
Launch sglang serve with all model weights in CPU pinned memory (zero HBM).

Uses cudaHostRegister + UVA to back model parameters with CPU pinned memory
directly at weight-loading time — no global CUDA allocator replacement needed.

Usage:
    python scripts/serve_pinned.py --model-path <model> [other sglang serve args...]
"""
import multiprocessing
import sys

if __name__ == "__main__" and multiprocessing.current_process().name == "MainProcess":
    from sglang.multimodal_gen.runtime.launch_server import dispatch_launch
    from sglang.multimodal_gen.runtime.server_args import prepare_server_args

    server_args = prepare_server_args(sys.argv[1:])
    server_args.use_pinned_weights = True
    dispatch_launch(server_args)
