"""Inventory and prepare the available SEMF-Net source data.

This script deliberately does not overwrite raw files.  It creates manifests and
dataset metadata, and performs only the physically defined simulated degradation
for Harvard/PaviaU when a response matrix is supplied.  Houston is reported as
incompatible because the supplied file is a classification cube, not the paired
HIF data expected by the paper code.
"""
from pathlib import Path
import argparse, json, zipfile, h5py
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw_data" / "organized"
OUT = ROOT / "data_manifest"

def mat_keys(path):
    try: return list(loadmat(path, variable_names=None).keys())
    except Exception:
        with h5py.File(path) as f: return list(f.keys())

def inspect():
    OUT.mkdir(exist_ok=True)
    report = {"root": str(RAW), "datasets": {}}
    hv = RAW / "Harvard" / "CZ_hsdb"
    report["datasets"]["Harvard"] = {
        "status": "raw_HSI_available_requires_MSI_simulation",
        "images": sorted(p.name for p in hv.glob("*.mat") if p.name != "calib.txt"),
        "calibration": (hv / "calib.txt").exists(),
        "variables": ["ref", "lbl"],
    }
    for name, file, gt in [("Houston", "Houston18.mat", "Houston18_7gt.mat"),
                            ("PaviaU", "paviaU.mat", "paviaU_7gt.mat")]:
        p = RAW / name / file
        g = RAW / name / gt
        report["datasets"][name] = {"data": str(p), "label": str(g),
            "data_variables": mat_keys(p), "label_variables": mat_keys(g),
            "status": "INCOMPATIBLE_WITH_SEMF_CODE" if name == "Houston" else "raw_HSI_only"}
    wv = RAW / "WV3"
    report["datasets"]["WV3"] = {
        "status": "paired_validation_and_test_available_training_not_found",
        "h5": sorted(p.name for p in wv.glob("*.h5")),
        "mat_test": len(list(wv.glob("Test*.mat"))),
        "expected_training_samples_in_paper": 9000,
    }
    (OUT / "inventory.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--inspect", action="store_true")
    args = ap.parse_args(); inspect()
