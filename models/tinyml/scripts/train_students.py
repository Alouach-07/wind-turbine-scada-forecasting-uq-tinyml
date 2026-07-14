import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf


def write_c_array(path, symbol, data):
    lines = [", ".join(str(b) for b in data[i:i + 16]) for i in range(0, len(data), 16)]
    body = ",\n".join(lines)
    path.write_text(
        "#pragma once\n#include <cstddef>\n#include <cstdint>\n\n"
        f"alignas(16) const unsigned char {symbol}[] = {{\n{body}\n}};\n"
        f"const unsigned int {symbol}_len = {len(data)};\n", encoding="utf-8"
    )


def metrics(a, b):
    a, b = np.asarray(a), np.asarray(b)
    mae = float(np.mean(np.abs(a - b)))
    rmse = float(np.sqrt(np.mean((a - b) ** 2)))
    corr = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else 0.0
    return {"mae": mae, "rmse": rmse, "correlation": corr}


def load_split(root, split, prefix, target_center=None, target_scale=None):
    d = np.load(root / f"{split}.npz")
    x = d["x"].astype(np.float32)
    raw = np.stack([d[f"{prefix}_mean"], d[f"{prefix}_logvar"]], axis=1).astype(np.float32)
    if target_center is None:
        target_center = raw.mean(0)
        target_scale = np.maximum(raw.std(0), 1e-6)
    z = (raw - target_center) / target_scale
    return x, raw, z.astype(np.float32), target_center, target_scale, d["y_scaled"]


def representative(x):
    for i in range(min(1000, len(x))):
        yield [x[i:i + 1]]


def tflite_predict(model_bytes, x):
    interpreter = tf.lite.Interpreter(model_content=model_bytes)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    ins, inz = inp["quantization"]
    outs, outz = out["quantization"]
    values = []
    for i in range(len(x)):
        q = np.clip(np.rint(x[i:i + 1] / ins + inz), -128, 127).astype(np.int8)
        interpreter.set_tensor(inp["index"], q)
        interpreter.invoke()
        qo = interpreter.get_tensor(out["index"])
        values.append((qo.astype(np.float32) - outz) * outs)
    return np.concatenate(values, axis=0), {
        "input_scale": float(ins), "input_zero_point": int(inz),
        "output_scale": float(outs), "output_zero_point": int(outz),
    }


def build_model(input_dim, hidden1, hidden2):
    inputs = tf.keras.Input(shape=(input_dim,), name="scada_window")
    x = tf.keras.layers.Dense(hidden1, activation="relu", name="dense_1")(inputs)
    x = tf.keras.layers.Dense(hidden2, activation="relu", name="dense_2")(x)
    outputs = tf.keras.layers.Dense(2, name="mean_logvar")(x)
    return tf.keras.Model(inputs, outputs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", choices=["xgb", "gru"], required=True)
    ap.add_argument("--hidden1", type=int, default=96)
    ap.add_argument("--hidden2", type=int, default=48)
    ap.add_argument("--epochs", type=int, default=35)
    args = ap.parse_args()
    tf.keras.utils.set_random_seed(42)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)

    root, out = Path(args.targets), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    schema = json.loads((root / "schema.json").read_text(encoding="utf-8"))
    xtr, rawtr, ztr, center, scale, ytr = load_split(root, "train", args.prefix)
    xv, rawv, zv, _, _, yv = load_split(root, "val", args.prefix, center, scale)
    xt, rawt, zt, _, _, yt = load_split(root, "test", args.prefix, center, scale)

    model = build_model(xtr.shape[1], args.hidden1, args.hidden2)
    model.compile(optimizer=tf.keras.optimizers.Adam(8e-4), loss="mse", metrics=["mae"])
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=3, factor=0.4, min_lr=1e-5),
    ]
    history = model.fit(xtr, ztr, validation_data=(xv, zv), epochs=args.epochs,
                        batch_size=256, callbacks=callbacks, verbose=2)
    float_z = model.predict(xt, batch_size=512, verbose=0)
    float_raw = float_z * scale + center

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: representative(xtr)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    tflite = converter.convert()
    (out / "model_int8.tflite").write_bytes(tflite)
    write_c_array(out / "model_data.h", f"g_{args.prefix}_fastkan_uq_student", tflite)
    int8_z, quant = tflite_predict(tflite, xt)
    int8_raw = int8_z * scale + center

    y_mean, y_scale = schema["y_mean"], schema["y_scale"]
    teacher_mean_kw = rawt[:, 0] * y_scale + y_mean
    float_mean_kw = float_raw[:, 0] * y_scale + y_mean
    int8_mean_kw = int8_raw[:, 0] * y_scale + y_mean
    teacher_sigma_kw = np.exp(0.5 * rawt[:, 1]) * y_scale
    float_sigma_kw = np.exp(0.5 * np.clip(float_raw[:, 1], -8, 5)) * y_scale
    int8_sigma_kw = np.exp(0.5 * np.clip(int8_raw[:, 1], -8, 5)) * y_scale
    actual_kw = yt * y_scale + y_mean

    report = {
        "student_name": f"{args.prefix.upper()} + FastKAN-UQ TinyML distilled student",
        "conversion_type": "knowledge distillation; not a direct operator conversion",
        "student_architecture": f"Dense({args.hidden1})-ReLU-Dense({args.hidden2})-ReLU-Dense(2)",
        "input_dim": int(xtr.shape[1]), "output_semantics": ["teacher mean (scaled)", "teacher log-variance (scaled)"],
        "tflite_size_bytes": len(tflite), "epochs_ran": len(history.history["loss"]),
        "teacher_to_float_mean_kw": metrics(teacher_mean_kw, float_mean_kw),
        "teacher_to_int8_mean_kw": metrics(teacher_mean_kw, int8_mean_kw),
        "teacher_to_float_sigma_kw": metrics(teacher_sigma_kw, float_sigma_kw),
        "teacher_to_int8_sigma_kw": metrics(teacher_sigma_kw, int8_sigma_kw),
        "actual_to_teacher_mean_kw": metrics(actual_kw, teacher_mean_kw),
        "actual_to_int8_mean_kw": metrics(actual_kw, int8_mean_kw),
        "quantization": quant,
        "target_center": center.tolist(), "target_scale": scale.tolist(),
        "y_mean": y_mean, "y_scale": y_scale,
        "limitations": [
            "The student approximates teacher behavior and is not numerically identical to XGBoost, GRU, or FastKAN.",
            "Uncertainty targets distill the aleatoric log-variance head with dropout disabled; MC-dropout epistemic variance is not embedded.",
            "Physical-board latency, RAM, and energy measurements are not included.",
        ],
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    firmware = {
        "input_features": schema["features"], "lookback": schema["lookback"],
        "flatten_order": "time-major: 24 consecutive rows, 30 features per row",
        "x_mean": schema["x_mean"], "x_scale": schema["x_scale"],
        "target_center": center.tolist(), "target_scale": scale.tolist(),
        "y_mean": y_mean, "y_scale": y_scale, **quant,
    }
    (out / "firmware_metadata.json").write_text(json.dumps(firmware, indent=2), encoding="utf-8")
    model.save(out / "student_float.keras")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
