"""Train the SortSmart classifier on train + validation only. Run prepare.py first."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "3")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import keras
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from sklearn.metrics import f1_score

from prepare import NAMES, OUT, RAW, ROOT, SEED, read_rows

MODELS = ROOT / "models"
RESULTS = ROOT / "results"
BATCH = 8
SIZE = (224, 224)
DROPOUT = 0.30
WARMUP = dict(epochs=30, lr=0.001, batch=64, patience=5)
FINETUNE = dict(epochs=8, lr=0.00002, batch=BATCH, patience=3)
LOSS = "sparse_categorical_crossentropy"
VIEWS = 4
WEIGHTS = "mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5"
WEIGHT_HASH = "f8aff69536bd77a692c594f559c798c19bf7f3f36668fc9fa00b21c6aab4797c"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def labels(rows):
    return np.asarray([NAMES.index(row[1]) for row in rows], dtype=np.int32)


def images(rows):
    # Same orientation, channels, interpolation and pixel range as backend.inference.
    pixels = []
    for path, _, _ in rows:
        with Image.open(RAW / path) as src:
            pixels.append(np.asarray(ImageOps.exif_transpose(src).convert("RGB"), dtype=np.uint8))
    return tf.image.resize(np.stack(pixels), SIZE, method="bilinear")


def batches(n, size):
    for start in range(0, n, size):
        yield slice(start, min(start + size, n))


def epoch_loss(batch_losses, batch_sizes):
    """The epoch's training loss: the mean over every example, i.e. each batch's mean loss weighted by its size.
    Keras 3's train_on_batch() returns only that batch's own loss, so the last value alone is not the epoch's
    loss (the last batch can hold just a few photos)."""
    sizes = np.asarray(batch_sizes, dtype=np.float64)
    return float(np.dot(np.asarray(batch_losses, dtype=np.float64), sizes) / sizes.sum())


def make_backbone():
    path = Path(os.environ.get("KERAS_HOME", str(Path.home() / ".keras"))) / "models" / WEIGHTS
    if path.is_file() and sha(path) != WEIGHT_HASH:
        raise ValueError("Unexpected checksum for MobileNetV2 initialization")
    base = keras.applications.MobileNetV2(include_top=False, weights="imagenet", input_shape=(*SIZE, 3),
                                          pooling="avg")
    if path.is_file() and sha(path) != WEIGHT_HASH:
        raise ValueError("The downloaded MobileNetV2 weights differ from the training run")
    base.trainable = False
    raw = keras.Input((*SIZE, 3), name="rgb_0_to_255")
    scaled = keras.layers.Rescaling(1 / 127.5, offset=-1, name="mobilenet_scaling")(raw)
    encoded = base(scaled, training=False)
    return base, keras.Model(raw, encoded, name="features")


def fit():
    start = time.perf_counter()
    keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    rng = np.random.default_rng(SEED)
    rows, val_rows = read_rows("train"), read_rows("validation")
    assert not set(r[2] for r in rows).intersection(r[2] for r in val_rows)
    y, vy = labels(rows), labels(val_rows)
    counts = np.bincount(y)
    weights = np.sqrt(len(y) / (len(NAMES) * counts))
    weights = (weights / weights[y].mean()).astype(np.float32)
    print(f"Seed {SEED}, train {len(rows)}, validation {len(val_rows)}, batch {BATCH}", flush=True)
    base, features = make_backbone()
    augment = keras.Sequential([
        keras.layers.RandomFlip("horizontal", seed=SEED),
        keras.layers.RandomRotation(0.055, fill_mode="reflect", seed=SEED + 1),
        keras.layers.RandomZoom((-0.10, 0.05), fill_mode="reflect", seed=SEED + 2),
    ], name="training_only")
    drop = keras.layers.Dropout(DROPOUT, seed=SEED)
    output = keras.layers.Dense(len(NAMES), activation="softmax", name="material")
    head_in = keras.Input((1280,))
    head = keras.Model(head_in, output(drop(head_in)))
    full = keras.Model(features.input, output(drop(features.output)), name="sortsmart_mobilenetv2")

    @tf.function(input_signature=[tf.TensorSpec((None, *SIZE, 3), tf.float32)])
    def encode(x):
        return features(x, training=False)

    def cache(items, views):
        # Reuse frozen features in memory while fitting the small output layer.
        arrays = np.empty((views, len(items), 1280), dtype=np.float32)
        for s in batches(len(items), BATCH):
            x = images(items[s])
            for i in range(views):
                arrays[i, s] = encode(x if i == 0 else augment(x, training=True)).numpy()
            if s.stop % 320 == 0 or s.stop == len(items):
                print(f"Encoded {s.stop}/{len(items)} x {views} views, {time.perf_counter()-start:.0f}s", flush=True)
        return arrays.reshape(-1, 1280)

    train_x, val_x = cache(rows, VIEWS), cache(val_rows, 1)
    repeated_y = np.tile(y, VIEWS)
    best = None
    history = []

    def stage(name, network, params):
        nonlocal best
        network.compile(optimizer=keras.optimizers.Adam(learning_rate=params["lr"]), loss=LOSS, jit_compile=False)
        best_local, stale = -1.0, 0
        trainable = int(sum(np.prod(w.shape) for w in network.trainable_weights))
        for epoch in range(1, params["epochs"] + 1):
            network.reset_metrics()
            target = repeated_y if name == "head" else y
            order = rng.permutation(len(target))
            losses, sizes = [], []
            for s in batches(len(order), params["batch"]):
                pick = order[s]
                if name == "head":
                    x = train_x[pick]
                else:
                    x = augment(images([rows[j] for j in pick]), training=True)
                losses.append(float(network.train_on_batch(x, target[pick], sample_weight=weights[target[pick]])))
                sizes.append(len(pick))
            # Weighted, augmented and with dropout active, so it is not directly comparable to val_loss.
            loss = epoch_loss(losses, sizes)
            if name == "head":
                prob = head(val_x, training=False).numpy()
            else:
                prob = np.concatenate([network(images(val_rows[s]), training=False).numpy()
                                       for s in batches(len(val_rows), BATCH)])
            pred = prob.argmax(axis=1)
            score = float(f1_score(vy, pred, average="macro", zero_division=0))
            accuracy = float(np.mean(pred == vy))
            logloss = float(-np.log(np.clip(prob[np.arange(len(vy)), vy], 1e-7, 1)).mean())
            assert np.isfinite([loss, score, logloss]).all()
            report = dict(stage=name, epoch=epoch, trainable_parameters=trainable, train_loss=loss,
                          val_macro_f1=score, val_accuracy=accuracy, val_loss=logloss)
            history.append(report)
            print(f"{name} epoch {epoch:02d} loss {loss:.4f} val acc {accuracy:.4f} macro F1 {score:.4f} "
                  f"({time.perf_counter()-start:.0f}s)", flush=True)
            if best is None or (score, -logloss) > (best["val_macro_f1"], -best["val_loss"]):
                best = report.copy()
                # Build an uncompiled graph so the serving artifact has no training optimizer state.
                serving = keras.Model(full.input, full.output, name="sortsmart_mobilenetv2")
                serving.save(MODELS / "waste_classifier.keras")
                reference = {}
                for name_ in NAMES:
                    # Training photos as fixed probes, independent of held-out evaluation.
                    probes = [r for r in rows if r[1] == name_][:2]
                    for row, values in zip(probes, serving(images(probes), training=False).numpy()):
                        reference[Path(row[0]).name] = dict(zip(NAMES, map(float, values)))
                meta = dict(version="trashnet-mnv2-v1", class_names=NAMES, input_size=SIZE,
                            preprocessing="inside_model", stand_in=False, seed=SEED, best=best,
                            model_sha256=sha(MODELS / "waste_classifier.keras"), reference_predictions=reference)
                write_json(MODELS / "classifier_meta.json", meta)
            if score > best_local:
                best_local, stale = score, 0
            else:
                stale += 1
            if stale >= params["patience"]:
                break

    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    stage("head", head, WARMUP)
    full.load_weights(MODELS / "waste_classifier.keras")
    # Keep batch normalization frozen and use only the last two residual blocks and final convolution.
    base.trainable = True
    opened = False
    for layer in base.layers:
        opened = opened or layer.name == "block_15_expand"
        layer.trainable = opened and not isinstance(layer, keras.layers.BatchNormalization)
    assert opened and base.trainable_weights
    stage("fine_tune", full, FINETUNE)
    report = dict(seed=SEED, tensorflow=tf.__version__, keras=keras.__version__,
                  imagenet_sha256=WEIGHT_HASH, loss=LOSS, optimizer="Adam", head=WARMUP, fine_tune=FINETUNE,
                  views=VIEWS, dropout=DROPOUT, class_weights=dict(zip(NAMES, map(float, weights))),
                  total_parameters=full.count_params(), train_size=len(rows), validation_size=len(val_rows),
                  manifest_sha256={k: sha(OUT / (k + ".csv")) for k in ("train", "validation")},
                  selected=best, history=history, elapsed_seconds=round(time.perf_counter() - start, 2))
    write_json(RESULTS / "classifier_training.json", report)
    print("Selected with validation only:", best, flush=True)


if __name__ == "__main__":
    fit()
