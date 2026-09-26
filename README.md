# SEMF-Net reproduction

This repository contains a reproducible implementation and an approximate data-generation protocol for the SEMF-Net HSI/MSI fusion paper. The public repository intentionally does not contain raw datasets or checkpoints. Keep those files outside Git or provide them through a Kaggle Dataset/private artifact.

## What is included

- `prepare_simulated_data.py`: builds HR-HSI/LR-HSI/HR-MSI triples from local raw files.
- `simulated_dataset.py`: HDF5 dataset loader.
- `train_paper.py`: paper-style Harvard/Houston/PaviaU training entry point.
- `TRAINING_GUIDE.md`: parameters, resume, AMP and validation instructions.
- `reproduction_preflight.py`: read-only data and forward checks.

The generated SRFs are explicitly approximate because the paper does not publish the Nikon D700, WorldView-2 and IKONOS-2 response matrices. The generated results must be reported as an approximate reproduction, not as the paper's original numeric benchmark.

## Kaggle workflow

1. Create a Kaggle Dataset containing the raw files under `raw_data/organized/` with the same layout documented in `data_simulation_notes.md`.
2. Create a Kaggle Notebook with GPU enabled (P100/T4). Clone this repository:

```python
!git clone https://github.com/SerenaLina/SEME-NET-reproduce-.git /kaggle/working/SEME-NET-reproduce-
%cd /kaggle/working/SEME-NET-reproduce-
!pip install -r requirements.txt -q
```

3. Attach the raw-data Kaggle Dataset. Copy it into the expected path, adjusting the dataset mount name:

```python
!mkdir -p raw_data/organized
!cp -r /kaggle/input/<your-dataset-name>/organized/* raw_data/organized/
!python prepare_simulated_data.py
!python reproduction_preflight.py
```

4. Run a smoke check before training:

```python
!python train_paper.py --dataset harvard --out runs/harvard_smoke --check-only
```

5. Start training. Keep each dataset in a separate output directory:

```python
!python -u train_paper.py --dataset harvard --out runs/harvard_s1 --epochs 3000 --samples 800 --batch-size 4 --seed 1 --device cuda --amp
```

For Houston and PaviaU replace `--dataset` and the output directory. Start with batch size 2 or 4 on an 8 GB GPU. `last.pt`, `best.pt`, `config.json`, `split.json` and `epochs.csv` are written to the run directory.

6. Persist the run as a Kaggle output or Dataset. To push small metadata/logs back to GitHub, copy only those files to a local clone, then:

```bash
git add runs/<run>/config.json runs/<run>/split.json runs/<run>/epochs.csv
git commit -m "Add <dataset> training log"
git push origin main
```

Do not push raw data, HDF5 files or `.pth` checkpoints to ordinary GitHub. Use a Kaggle Dataset, Git LFS, or a release artifact for those files.

## Limitations

The supplied Houston raw file is not the complete paper HIF scene; PaviaU has 102 bands in the available file; WV3 needs a separate 4×/8-band network path and its full 9000-pair training set is unavailable. These limitations are recorded in `data_simulation_notes.md` and the generated manifest.
