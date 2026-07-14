import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from xgboost import XGBRegressor


FEATURES = [
    "Turbine_ID_encoded", "Wind speed (m/s)",
    "Density adjusted wind speed (m/s)", "Wind direction (°)",
    "Nacelle position (°)", "Turbine Power setpoint (kW)",
    "Available Capacity for Production (kW)",
    "Front bearing temperature (°C)", "Rear bearing temperature (°C)",
    "Stator temperature 1 (°C)", "Nacelle temperature (°C)",
    "Transformer temperature (°C)", "Gear oil temperature (°C)",
    "Rotor speed (RPM)", "Generator RPM (RPM)", "Gearbox speed (RPM)",
    "Blade angle (pitch position) A (°)",
    "Blade angle (pitch position) B (°)",
    "Blade angle (pitch position) C (°)", "Yaw bearing angle (°)",
    "Grid voltage (V)", "Grid current (A)", "Grid frequency (Hz)",
    "Drive train acceleration (mm/ss)",
    "Tower Acceleration X (mm/ss)", "Tower Acceleration y (mm/ss)",
    "sin_hour", "cos_hour", "sin_dayofyear", "cos_dayofyear",
]
TARGET = "Power (kW)"
TURBINE = "Turbine_ID"
LOOKBACK = 24


class FastKANLayer(nn.Module):
    def __init__(self, in_features, out_features, num_centers, dropout=0.1):
        super().__init__()
        self.register_buffer("centers", torch.linspace(-3.0, 3.0, num_centers))
        self.gamma = nn.Parameter(torch.ones(1))
        self.base = nn.Linear(in_features, out_features)
        self.spline = nn.Linear(in_features * num_centers, out_features)
        self.norm = nn.LayerNorm(out_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        base = self.base(x)
        rbf = torch.exp(-self.gamma.abs() * (x.unsqueeze(-1) - self.centers) ** 2)
        spline = self.spline(rbf.reshape(x.shape[0], -1))
        return self.dropout(torch.relu(self.norm(base + spline)))


class GRUFastKANUQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(30, 128, num_layers=2, batch_first=True, dropout=0.1)
        self.kan = nn.Sequential(
            FastKANLayer(128, 128, 16), FastKANLayer(128, 64, 16)
        )
        self.mean_head = nn.Linear(64, 1)
        self.logvar_head = nn.Linear(64, 1)

    def forward(self, x):
        seq, _ = self.gru(x)
        h = self.kan(seq[:, -1, :])
        return self.mean_head(h), torch.clamp(self.logvar_head(h), -8.0, 5.0)


class XGBFastKANUQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.kan1 = FastKANLayer(720, 128, 20)
        self.kan2 = FastKANLayer(128, 64, 20)
        self.correction_head = nn.Linear(64, 1)
        self.logvar_head = nn.Linear(64, 1)

    def forward(self, x, base):
        h = self.kan2(self.kan1(x))
        return base + self.correction_head(h), torch.clamp(self.logvar_head(h), -8.0, 5.0)


def sample_global_indices(total, train_n, val_n, test_n, rng):
    train_end = int(total * 0.70)
    val_end = int(total * 0.85)
    specs = {
        "train": (0, train_end, train_n),
        "val": (train_end, val_end, val_n),
        "test": (val_end, total, test_n),
    }
    return {
        key: np.sort(rng.choice(np.arange(lo, hi), size=min(n, hi - lo), replace=False))
        for key, (lo, hi, n) in specs.items()
    }


def materialize(df, indices, x_scaler):
    groups = []
    cumulative = [0]
    for _, g in df.groupby(TURBINE, sort=False):
        g = g.reset_index(drop=True)
        groups.append(g)
        cumulative.append(cumulative[-1] + len(g) - LOOKBACK)
    cumulative = np.asarray(cumulative)
    x = np.empty((len(indices), LOOKBACK, len(FEATURES)), np.float32)
    y = np.empty((len(indices),), np.float32)
    for j, global_idx in enumerate(indices):
        gi = int(np.searchsorted(cumulative, global_idx, side="right") - 1)
        local = int(global_idx - cumulative[gi])
        g = groups[gi]
        x[j] = g[FEATURES].iloc[local:local + LOOKBACK].to_numpy(np.float32)
        y[j] = np.float32(g[TARGET].iloc[local + LOOKBACK])
    shape = x.shape
    x = x_scaler.transform(x.reshape(-1, shape[-1])).reshape(shape).astype(np.float32)
    return x, y


def torch_predict_gru(model, x, batch=128):
    means, logvars = [], []
    model.eval()
    with torch.inference_mode():
        for i in range(0, len(x), batch):
            m, lv = model(torch.from_numpy(x[i:i + batch]))
            means.append(m.numpy().ravel())
            logvars.append(lv.numpy().ravel())
    return np.concatenate(means).astype(np.float32), np.concatenate(logvars).astype(np.float32)


def torch_predict_xgb(model, x_flat, base, batch=32):
    means, logvars = [], []
    model.eval()
    with torch.inference_mode():
        for i in range(0, len(x_flat), batch):
            xb = torch.from_numpy(x_flat[i:i + batch])
            bb = torch.from_numpy(base[i:i + batch, None].astype(np.float32))
            m, lv = model(xb, bb)
            means.append(m.numpy().ravel())
            logvars.append(lv.numpy().ravel())
    return np.concatenate(means).astype(np.float32), np.concatenate(logvars).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-samples", type=int, default=12000)
    ap.add_argument("--val-samples", type=int, default=2500)
    ap.add_argument("--test-samples", type=int, default=3500)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    models = Path(args.models)

    df = pd.read_csv(args.dataset)
    df[TURBINE] = df[TURBINE].astype(str)
    df = df.drop_duplicates().replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=[TARGET]).reset_index(drop=True)
    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    df["Turbine_ID_encoded"] = pd.factorize(df[TURBINE])[0]

    x_scaler = joblib.load(models / "x_scaler.pkl")
    y_scaler = joblib.load(models / "y_scaler.pkl")
    total = sum(len(g) - LOOKBACK for _, g in df.groupby(TURBINE, sort=False))
    split_indices = sample_global_indices(
        total, args.train_samples, args.val_samples, args.test_samples,
        np.random.default_rng(42),
    )

    gru = GRUFastKANUQ()
    gru.load_state_dict(torch.load(models / "gru_fastkan_uq_forecaster.pt", map_location="cpu", weights_only=True), strict=True)
    xgb_kan = XGBFastKANUQ()
    xgb_kan.load_state_dict(torch.load(models / "xgboost_fastkan_uq.pt", map_location="cpu", weights_only=True), strict=True)
    xgb = XGBRegressor()
    xgb.load_model(models / "xgboost_forecaster.json")

    for split, indices in split_indices.items():
        print(f"Materializing {split}: {len(indices)} samples", flush=True)
        x_seq, y_kw = materialize(df, indices, x_scaler)
        x_flat = x_seq.reshape(len(x_seq), -1).astype(np.float32)
        gru_mean, gru_logvar = torch_predict_gru(gru, x_seq)
        base = xgb.predict(x_flat).astype(np.float32)
        xgb_mean, xgb_logvar = torch_predict_xgb(xgb_kan, x_flat, base)
        y_scaled = y_scaler.transform(y_kw[:, None]).ravel().astype(np.float32)
        np.savez_compressed(
            out / f"{split}.npz", x=x_flat, y_scaled=y_scaled, y_kw=y_kw,
            gru_mean=gru_mean, gru_logvar=gru_logvar,
            xgb_mean=xgb_mean, xgb_logvar=xgb_logvar,
        )

    schema = {
        "features": FEATURES, "lookback": LOOKBACK, "input_dim": 720,
        "teacher_outputs": ["mean_scaled", "log_variance_scaled"],
        "split_protocol": "Notebook-compatible global chronological 70/15/15 split; deterministic random subsample within each split",
        "uncertainty_note": "Teacher targets use dropout-disabled inference and therefore distill the predictive mean path and aleatoric variance head, not MC-dropout epistemic variance.",
        "x_mean": np.asarray(x_scaler.mean_).tolist(),
        "x_scale": np.asarray(x_scaler.scale_).tolist(),
        "y_mean": float(y_scaler.mean_[0]), "y_scale": float(y_scaler.scale_[0]),
    }
    (out / "schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    print("Teacher targets exported", flush=True)


if __name__ == "__main__":
    main()
