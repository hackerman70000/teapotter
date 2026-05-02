# teapotter

Neural flow fields that deform 3D meshes (bunny, dragon, armadillo) into the
Utah Teapot. One MLP per source object, trained with SO(3) rotation and scale
augmentation for input-invariant output. Evaluated with IoU, Dice and Chamfer
Distance.

![Armadillo deformation: source mesh morphing into a teapot through 3 intermediate steps](output/deformation_armadillo.png)
_Armadillo mesh deformed into a teapot at t=0, 0.25, 0.50, 0.75, 1.0_

## Setup

Requires [uv](https://docs.astral.sh/uv/). Runs on macOS (MPS) and Linux (CUDA).

```bash
uv sync
```

## Usage

```bash
uv run python scripts/train_all.py --epochs 3000
uv run python scripts/train_all.py --epochs 3000 --mesh-name bunny
uv run python scripts/evaluate_all.py
```
