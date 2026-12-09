# SEMF-Net reproduction

A reproducible implementation of the SEMF-Net hyperspectral/multispectral
image fusion paper, together with an approximate data-generation protocol and a
training/evaluation pipeline.

## Overview

The network fuses a low-resolution hyperspectral image (LR-HSI) with a
high-resolution multispectral image (HR-MSI) to reconstruct a high-resolution
hyperspectral cube. The repository contains:

| Path | Purpose |
|---|---|
| `method.py` | SEMF-Net model used by the training scripts |
| `Models.py` | building blocks (SEME, PTNFormer, DSA, SEE, DAIF) |
| `model/transformer.py` | transformer components |
| `prepare_simulated_data.py` | builds HR-HSI / LR-HSI / HR-MSI triples |
| `simulated_dataset.py` | HDF5 dataset loader |
| `train_paper.py` | paper-style training entry point |
| `reproduction_preflight.py` | read-only data and forward-pass checks |
| `final_compare.py` | compares the model with bicubic and PCA baselines |
| `final_benchmark.py` | fixed-protocol benchmark and ablations |
| `data_simulation_notes.md` | data layout and approximation notes |
| `TRAINING_GUIDE.md` | parameters, resume, AMP and validation details |

The generated spectral response functions are approximate: the paper does not
publish the Nikon D700, WorldView-2 and IKONOS-2 response matrices. Results
from this repository must be reported as an approximate reproduction, not as
the paper's original numbers.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data layout

Place the raw files under `raw_data/organized/` using the layout described in
`data_simulation_notes.md`, then generate the simulated dataset:

```bash
python prepare_simulated_data.py
```

The generated cubes are written below `simulated_v1/` and are intentionally not
tracked by Git.

## Quick start

Check that the data and a forward pass are usable:

```bash
python reproduction_preflight.py
python train_paper.py --dataset harvard --out runs/harvard_smoke --check-only
```

Start a small training run:

```bash
python train_paper.py --dataset harvard --out runs/harvard_smoke \
  --epochs 2 --samples 32 --batch-size 2 --device cuda
```

Run a paper-scale configuration:

```bash
python train_paper.py --dataset harvard --out runs/harvard_s1 \
  --epochs 3000 --samples 800 --batch-size 32 --seed 1 --device cuda --amp
```

Use `--dataset houston` or `--dataset paviau` for the other scenes. Each run
writes `config.json`, `split.json`, `epochs.csv`, `last.pt` and `best.pt` to its
output directory.

Resume from the last complete epoch:

```bash
python train_paper.py --dataset harvard --out runs/harvard_s1 \
  --resume runs/harvard_s1/last.pt \
  --epochs 3000 --samples 800 --batch-size 32 --seed 1 --device cuda
```

## Evaluation

`final_compare.py` evaluates the trained model and the interpolation baselines
on a fixed Houston scene. `final_benchmark.py` runs the fixed-protocol
comparison and the lightweight CNN ablations. Both scripts expect the data and
checkpoints to be present locally; see `TRAINING_GUIDE.md` for the expected
files and metric definitions.

The older `evaluate_houston_synthetic.py` follows an earlier data and
checkpoint protocol and is not compatible with new runs.

## Status

The repository contains the full implementation, data-generation code and
training/evaluation entry points. It does not ship the paper's raw datasets,
the full training logs, or a claim of reproducing the paper's metrics. The
supplied Houston file is not the complete paper HIF scene, PaviaU has 102
bands in the available file, and the WV3 network path is not implemented.

## License

MIT. See [LICENSE](LICENSE).
