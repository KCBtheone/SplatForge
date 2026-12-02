"""Prepare aligned Depth Anything 3 inputs for Studio's ambisur-tnt recipe."""

import argparse
from pathlib import Path

from ..._paths import output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare",))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--images", default="images")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--weights", default="depth-anything/DA3NESTED-GIANT-LARGE")
    args = parser.parse_args()

    import torch
    from .prepare import prepare

    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        parser.error(f"{device} is unavailable. Use a CUDA-enabled PyTorch environment or --device cpu.")
    prepare(args.source.expanduser(), output_path(args.output), args.weights, device, images=args.images)


if __name__ == "__main__":
    main()
