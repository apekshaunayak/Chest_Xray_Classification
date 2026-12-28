"""Train a DenseNet121 3-class Chest X-ray classifier (COVID, NORMAL, PNEUMONIA).

Uses the existing frozen, patient/group-based splits under results/splits/:
  - results/splits/train.csv
  - results/splits/validation.csv
  - results/splits/test.csv

IMPORTANT DISCLOSURE:
The existing test set (results/splits/test.csv) was already evaluated during
MobileNetV2 development, so test results below do NOT represent a strictly
untouched final test evaluation. Model selection uses validation loss only.

Two-stage transfer learning (optimized for CPU):
  Stage 1: Frozen DenseNet121 backbone (ImageNet weights). Precomputes
           1,024-d pooled features once (clean + augmented train pass) and
           trains the regularized classification head rapidly.
  Stage 2: End-to-end fine-tuning of conv5 (denseblock4, 80 non-BN layers;
           all BatchNormalization layers frozen) with live training-only
           augmentation, label smoothing, low learning rate, ReduceLROnPlateau,
           EarlyStopping, and ModelCheckpoint.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import os
import random
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# -------------------- Configuration --------------------
SEED = 42
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
CLASSES = ["covid", "normal", "pneumonia"]
CLASS_LABELS = ["COVID", "NORMAL", "PNEUMONIA"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)

LABEL_SMOOTHING = 0.05

STAGE1_EPOCHS = 25
STAGE1_LR = 1e-3
STAGE1_PATIENCE = 5
STAGE1_AUG_PASSES = 1  # 1 clean pass + 1 augmented pass for cached head warm-up

STAGE2_EPOCHS = 8
STAGE2_LR = 5e-5
STAGE2_PATIENCE = 3

# ImageNet channel stats used by tf.keras.applications.densenet.preprocess_input
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_VARIANCE = [0.229 ** 2, 0.224 ** 2, 0.225 ** 2]

BASE_DIR = Path(__file__).resolve().parent.parent
SPLITS_DIR = BASE_DIR / "results" / "splits"
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"

TRAIN_CSV = SPLITS_DIR / "train.csv"
VAL_CSV = SPLITS_DIR / "validation.csv"
TEST_CSV = SPLITS_DIR / "test.csv"

BEST_MODEL_PATH = MODELS_DIR / "best_densenet121_model.keras"
HISTORY_CSV_PATH = RESULTS_DIR / "densenet121_training_history.csv"
CURVES_PNG_PATH = RESULTS_DIR / "densenet121_accuracy_loss.png"
CM_PNG_PATH = RESULTS_DIR / "densenet121_confusion_matrix.png"
CM_CSV_PATH = RESULTS_DIR / "densenet121_confusion_matrix.csv"
REPORT_TXT_PATH = RESULTS_DIR / "densenet121_classification_report.txt"
SUMMARY_TXT_PATH = RESULTS_DIR / "densenet121_training_summary.txt"


def set_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def read_split_csv(csv_path):
    paths, labels, patient_ids = [], [], []
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            img_path = row["Image Path"].strip()
            cls_name = row["Class"].strip().lower()
            if cls_name not in CLASS_TO_IDX:
                raise ValueError(f"Unknown class '{cls_name}' in {csv_path}")
            paths.append(img_path)
            labels.append(CLASS_TO_IDX[cls_name])
            patient_ids.append(row["Patient ID"].strip())
    return paths, np.array(labels, dtype=np.int32), patient_ids


def _load_one_image(path):
    with Image.open(path) as img:
        img = img.convert("RGB").resize(IMG_SIZE, Image.BILINEAR)
        return np.asarray(img, dtype=np.uint8)


def load_images_to_array(paths, split_name):
    t0 = time.time()
    max_workers = min(8, os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        arrays = list(pool.map(_load_one_image, paths))
    data = np.stack(arrays, axis=0)
    print(f"Loaded {split_name}: shape={data.shape}, dtype={data.dtype} in {time.time() - t0:.1f}s")
    return data


def make_augmenter():
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal", seed=SEED),
            layers.RandomRotation(0.05, fill_mode="nearest", seed=SEED),
            layers.RandomZoom(0.08, fill_mode="nearest", seed=SEED),
            layers.RandomTranslation(0.04, 0.04, fill_mode="nearest", seed=SEED),
        ],
        name="train_augmentation",
    )


def build_tf_dataset(images, labels_onehot, training=False, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices((images, labels_onehot))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(images), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(BATCH_SIZE)
    if training:
        augmenter = make_augmenter()
        ds = ds.map(
            lambda x, y: (augmenter(tf.cast(x, tf.float32), training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    else:
        ds = ds.map(
            lambda x, y: (tf.cast(x, tf.float32), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    return ds.prefetch(tf.data.AUTOTUNE)


def build_full_model():
    """Build end-to-end DenseNet121 model accepting raw RGB [0, 255] images."""
    inputs = keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name="input_image")
    # Exact equivalent of tf.keras.applications.densenet.preprocess_input (max abs diff ~2.4e-7)
    x = layers.Rescaling(scale=1.0 / 255.0, name="densenet_rescale")(inputs)
    x = layers.Normalization(
        axis=-1,
        mean=IMAGENET_MEAN,
        variance=IMAGENET_VARIANCE,
        name="densenet_normalize",
    )(x)

    base_model = keras.applications.DenseNet121(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(0.4, name="head_dropout_1")(x)
    x = layers.Dense(256, activation="relu", name="head_dense_256")(x)
    x = layers.Dropout(0.3, name="head_dropout_2")(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="densenet121_chest_xray")
    feature_extractor = keras.Model(
        inputs=inputs,
        outputs=model.get_layer("global_avg_pool").output,
        name="densenet121_feature_extractor",
    )
    return model, base_model, feature_extractor


def build_head_only(feature_dim):
    inp = keras.Input(shape=(feature_dim,), name="cached_features")
    x = layers.Dropout(0.4, name="head_dropout_1")(inp)
    x = layers.Dense(256, activation="relu", name="head_dense_256")(x)
    x = layers.Dropout(0.3, name="head_dropout_2")(x)
    out = layers.Dense(NUM_CLASSES, activation="softmax", name="predictions")(x)
    return keras.Model(inp, out, name="densenet121_head_only")


def compute_confusion_matrix(y_true, y_pred, num_classes=NUM_CLASSES):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def compute_unsmoothed_logloss(y_true_idx, y_probs):
    eps = 1e-7
    probs = np.clip(y_probs[np.arange(len(y_true_idx)), y_true_idx], eps, 1.0)
    return float(-np.mean(np.log(probs)))


def normal_to_covid_breakdown(y_true, y_pred, patient_ids):
    counts = {}
    totals = {}
    for t, p, pid in zip(y_true, y_pred, patient_ids):
        if int(t) != CLASS_TO_IDX["normal"]:
            continue
        if pid.startswith("OTHER_NORMAL2-IM-"):
            src = "OTHER_NORMAL2-IM"
        elif pid.startswith("OTHER_IM-"):
            src = "OTHER_IM"
        elif pid.startswith("NIH_"):
            src = "NIH"
        else:
            src = "OTHER"
        totals[src] = totals.get(src, 0) + 1
        if int(p) == CLASS_TO_IDX["covid"]:
            counts[src] = counts.get(src, 0) + 1
    lines = []
    for src in sorted(totals):
        n_err = counts.get(src, 0)
        n_tot = totals[src]
        lines.append(f"  {src:<18}: {n_err:3d} / {n_tot:3d} ({100.0 * n_err / n_tot:.2f}%)")
    return "\n".join(lines)


def format_report_section(title, cm, smooth_loss, unsmoothed_loss, acc, y_true, y_pred, patient_ids):
    lines = [
        title,
        "=" * len(title),
        f"Samples                : {int(cm.sum())}",
        f"Loss (label_smooth={LABEL_SMOOTHING}) : {smooth_loss:.4f}",
        f"Log-loss (unsmoothed)  : {unsmoothed_loss:.4f}",
        f"Accuracy               : {acc:.4f} ({acc * 100:.2f}%)",
        "",
        f"{'Class':<12} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>10}",
        "-" * 56,
    ]
    precisions, recalls, f1s, supports = [], [], [], []
    for i, label in enumerate(CLASS_LABELS):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        sup = cm[i, :].sum()
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        supports.append(sup)
        lines.append(f"{label:<12} {prec:10.4f} {rec:10.4f} {f1:10.4f} {int(sup):10d}")

    total = float(sum(supports))
    macro_p, macro_r, macro_f1 = np.mean(precisions), np.mean(recalls), np.mean(f1s)
    w_p = sum(p * s for p, s in zip(precisions, supports)) / total
    w_r = sum(r * s for r, s in zip(recalls, supports)) / total
    w_f1 = sum(f * s for f, s in zip(f1s, supports)) / total

    lines += [
        "-" * 56,
        f"{'Macro Avg':<12} {macro_p:10.4f} {macro_r:10.4f} {macro_f1:10.4f} {int(total):10d}",
        f"{'Weighted Avg':<12} {w_p:10.4f} {w_r:10.4f} {w_f1:10.4f} {int(total):10d}",
        "",
        "CONFUSION MATRIX (rows = True, cols = Predicted)",
        "-" * 56,
        f"{'True \\ Pred':<12} " + " ".join(f"{lbl:>10}" for lbl in CLASS_LABELS),
    ]
    for i, lbl in enumerate(CLASS_LABELS):
        lines.append(f"{lbl:<12} " + " ".join(f"{int(cm[i, j]):10d}" for j in range(NUM_CLASSES)))

    lines += [
        "",
        "NORMAL -> COVID MISCLASSIFICATION BY SOURCE",
        normal_to_covid_breakdown(y_true, y_pred, patient_ids),
    ]
    return "\n".join(lines) + "\n"


def _get_font(size=14, bold=False):
    candidates = [
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\DejaVuSans-Bold.ttf" if bold else r"C:\Windows\Fonts\DejaVuSans.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def save_training_curves_png(history_rows, stage1_len, out_path):
    w, h = 1480, 640
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    title_font = _get_font(22, bold=True)
    sub_font = _get_font(18, bold=True)
    label_font = _get_font(13, bold=False)

    title = "DenseNet121 Training History (Accuracy & Loss)"
    tb = draw.textbbox((0, 0), title, font=title_font)
    draw.text(((w - (tb[2] - tb[0])) // 2, 18), title, fill=(20, 20, 20), font=title_font)

    n = len(history_rows)
    panels = [
        ("Accuracy", "accuracy", "val_accuracy", (65, 92, 705, 550)),
        ("Loss (label_smoothing=0.05)", "loss", "val_loss", (795, 92, 1435, 550)),
    ]
    train_color = (31, 119, 180)
    val_color = (214, 39, 40)

    for ptitle, k_train, k_val, (x0, y0, x1, y1) in panels:
        sb = draw.textbbox((0, 0), ptitle, font=sub_font)
        draw.text((x0 + (x1 - x0 - (sb[2] - sb[0])) // 2, y0 - 32), ptitle, fill=(30, 30, 30), font=sub_font)
        draw.rectangle([x0, y0, x1, y1], outline=(80, 80, 80), width=2)

        vals = [r[k_train] for r in history_rows] + [r[k_val] for r in history_rows]
        if k_train == "accuracy":
            ymin, ymax = max(0.0, min(vals) - 0.05), min(1.0, max(vals) + 0.03)
        else:
            ymin, ymax = 0.0, max(vals) * 1.1
        if ymax <= ymin:
            ymax = ymin + 1.0

        def to_xy(ep_idx, val):
            px = x0 + 18 + (x1 - x0 - 36) * (ep_idx / max(1, n - 1))
            py = y1 - 18 - (y1 - y0 - 36) * ((val - ymin) / (ymax - ymin))
            return px, py

        for t in range(6):
            frac = t / 5.0
            gv = ymin + frac * (ymax - ymin)
            gy = int(y1 - 18 - (y1 - y0 - 36) * frac)
            draw.line([(x0 + 1, gy), (x1 - 1, gy)], fill=(230, 230, 230), width=1)
            draw.text((x0 - 48, gy - 8), f"{gv:.2f}", fill=(60, 60, 60), font=label_font)

        step = 1 if n <= 20 else 2
        for idx, r in enumerate(history_rows):
            if idx % step == 0 or idx == n - 1:
                px, _ = to_xy(idx, ymin)
                eb = draw.textbbox((0, 0), str(r["epoch"]), font=label_font)
                draw.text((int(px) - (eb[2] - eb[0]) // 2, y1 + 8), str(r["epoch"]), fill=(60, 60, 60), font=label_font)
        draw.text(((x0 + x1) // 2 - 20, y1 + 32), "Epoch", fill=(40, 40, 40), font=label_font)

        if 0 < stage1_len < n:
            bx, _ = to_xy(stage1_len - 0.5, ymin)
            for yy in range(y0 + 5, y1 - 5, 10):
                draw.line([(bx, yy), (bx, min(yy + 5, y1 - 5))], fill=(120, 120, 120), width=2)
            draw.text((int(bx) - 108, y0 + 8), "Stage 2 fine-tune", fill=(90, 90, 90), font=label_font)

        for key, color in ((k_train, train_color), (k_val, val_color)):
            pts = [to_xy(i, r[key]) for i, r in enumerate(history_rows)]
            if len(pts) >= 2:
                draw.line(pts, fill=color, width=3)
            for px, py in pts:
                draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=color)

        lx, ly = (x1 - 150, y1 - 66) if k_train == "accuracy" else (x1 - 150, y0 + 12)
        draw.rectangle([lx, ly, lx + 138, ly + 52], fill=(255, 255, 255), outline=(180, 180, 180))
        draw.line([(lx + 10, ly + 15), (lx + 34, ly + 15)], fill=train_color, width=3)
        draw.text((lx + 42, ly + 7), "Train", fill=(30, 30, 30), font=label_font)
        draw.line([(lx + 10, ly + 37), (lx + 34, ly + 37)], fill=val_color, width=3)
        draw.text((lx + 42, ly + 29), "Validation", fill=(30, 30, 30), font=label_font)

    img.save(out_path)


def save_confusion_matrix_png(cm, out_path):
    w, h = 820, 690
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    title_font = _get_font(22, bold=True)
    header_font = _get_font(16, bold=True)
    cell_font = _get_font(24, bold=True)
    sub_font = _get_font(14, bold=False)

    title = "DenseNet121 Test Confusion Matrix"
    tb = draw.textbbox((0, 0), title, font=title_font)
    draw.text(((w - (tb[2] - tb[0])) // 2, 24), title, fill=(20, 20, 20), font=title_font)

    gx0, gy0, cell = 230, 100, 160
    max_val = max(1, int(cm.max()))

    for r in range(3):
        row_sum = max(1, int(cm[r].sum()))
        for c in range(3):
            val = int(cm[r, c])
            ratio = val / max_val
            x0, y0 = gx0 + c * cell, gy0 + r * cell
            draw.rectangle(
                [x0, y0, x0 + cell, y0 + cell],
                fill=(int(242 - 205 * ratio), int(246 - 170 * ratio), int(252 - 90 * ratio)),
                outline=(140, 140, 140),
                width=2,
            )
            txt_color = (255, 255, 255) if ratio > 0.55 else (20, 20, 20)
            ct, pt = str(val), f"({100.0 * val / row_sum:.1f}%)"
            cb = draw.textbbox((0, 0), ct, font=cell_font)
            pb = draw.textbbox((0, 0), pt, font=sub_font)
            draw.text((x0 + (cell - (cb[2] - cb[0])) // 2, y0 + cell // 2 - 24), ct, fill=txt_color, font=cell_font)
            draw.text((x0 + (cell - (pb[2] - pb[0])) // 2, y0 + cell // 2 + 10), pt, fill=txt_color, font=sub_font)

    for i, label in enumerate(CLASS_LABELS):
        lb = draw.textbbox((0, 0), label, font=header_font)
        draw.text((gx0 + i * cell + (cell - (lb[2] - lb[0])) // 2, gy0 + 3 * cell + 16), label, fill=(25, 25, 25), font=header_font)
        draw.text((gx0 - (lb[2] - lb[0]) - 18, gy0 + i * cell + cell // 2 - 10), label, fill=(25, 25, 25), font=header_font)

    xb = draw.textbbox((0, 0), "Predicted Label", font=header_font)
    draw.text((gx0 + (3 * cell - (xb[2] - xb[0])) // 2, gy0 + 3 * cell + 52), "Predicted Label", fill=(20, 20, 20), font=header_font)
    draw.text((24, gy0 + int(1.5 * cell) - 18), "True\nLabel", fill=(20, 20, 20), font=header_font)

    img.save(out_path)


def main():
    start_time = time.time()
    set_seeds(SEED)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    gpus = tf.config.list_physical_devices("GPU")
    device_summary = f"GPUs: {len(gpus)} ({gpus})" if gpus else "CPU only (no TensorFlow GPU available)"
    print(f"TensorFlow {tf.__version__} | Keras {keras.__version__} | {device_summary}")

    # Load frozen split manifests
    train_paths, train_labels, train_pids = read_split_csv(TRAIN_CSV)
    val_paths, val_labels, val_pids = read_split_csv(VAL_CSV)
    test_paths, test_labels, test_pids = read_split_csv(TEST_CSV)

    train_oh = keras.utils.to_categorical(train_labels, num_classes=NUM_CLASSES).astype(np.float32)
    val_oh = keras.utils.to_categorical(val_labels, num_classes=NUM_CLASSES).astype(np.float32)
    test_oh = keras.utils.to_categorical(test_labels, num_classes=NUM_CLASSES).astype(np.float32)

    print(f"Split sizes -> train: {len(train_paths)}, validation: {len(val_paths)}, test: {len(test_paths)}")

    # Pre-load resized RGB images into memory
    train_imgs = load_images_to_array(train_paths, "train")
    val_imgs = load_images_to_array(val_paths, "validation")

    # Build full end-to-end model and frozen feature extractor
    full_model, base_model, feature_extractor = build_full_model()
    print(f"Full DenseNet121 model built: total params={full_model.count_params():,}")

    # -------------------- Stage 1: Frozen Backbone (Cached Feature Head Training) --------------------
    print("\n=== Stage 1: Precomputing frozen DenseNet121 features (CPU speedup) ===")
    t_feat = time.time()
    val_eval_ds = build_tf_dataset(val_imgs, val_oh, training=False, shuffle=False)
    val_feats = feature_extractor.predict(val_eval_ds, verbose=2)

    clean_train_ds = build_tf_dataset(train_imgs, train_oh, training=False, shuffle=False)
    feat_list = [feature_extractor.predict(clean_train_ds, verbose=2)]
    label_list = [train_oh]

    for p in range(STAGE1_AUG_PASSES):
        print(f"Extracting augmented training pass {p + 1}/{STAGE1_AUG_PASSES}...")
        aug_ds = build_tf_dataset(train_imgs, train_oh, training=True, shuffle=False)
        feat_list.append(feature_extractor.predict(aug_ds, verbose=2))
        label_list.append(train_oh)

    train_feats = np.concatenate(feat_list, axis=0)
    train_feat_labels = np.concatenate(label_list, axis=0)
    print(f"Feature extraction completed in {(time.time() - t_feat) / 60:.2f} min | train_feats={train_feats.shape}, val_feats={val_feats.shape}")

    print(f"\n=== Stage 1: Training classification head (up to {STAGE1_EPOCHS} epochs, lr={STAGE1_LR}) ===")
    head_model = build_head_only(train_feats.shape[1])
    head_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=STAGE1_LR),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
        metrics=["accuracy"],
    )
    h1 = head_model.fit(
        train_feats,
        train_feat_labels,
        validation_data=(val_feats, val_oh),
        batch_size=64,
        epochs=STAGE1_EPOCHS,
        shuffle=True,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                mode="min",
                patience=STAGE1_PATIENCE,
                restore_best_weights=True,
                verbose=1,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                mode="min",
                factor=0.5,
                patience=2,
                min_lr=1e-5,
                verbose=1,
            ),
        ],
        verbose=2,
    )

    history_rows = []
    stage1_len = len(h1.history["loss"])
    for i in range(stage1_len):
        history_rows.append({
            "epoch": i + 1,
            "stage": "stage1_frozen",
            "loss": float(h1.history["loss"][i]),
            "accuracy": float(h1.history["accuracy"][i]),
            "val_loss": float(h1.history["val_loss"][i]),
            "val_accuracy": float(h1.history["val_accuracy"][i]),
        })

    # Copy trained head weights back into full end-to-end model and save checkpoint
    for layer_name in ("head_dense_256", "predictions"):
        full_model.get_layer(layer_name).set_weights(head_model.get_layer(layer_name).get_weights())

    full_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=STAGE2_LR),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
        metrics=["accuracy"],
    )
    s1_check_loss, s1_check_acc = full_model.evaluate(val_eval_ds, verbose=0)
    full_model.save(str(BEST_MODEL_PATH))
    best_s1_val_loss = float(s1_check_loss)
    best_s1_val_acc = float(s1_check_acc)
    print(f"Stage 1 finished: epochs={stage1_len}, verified full-model val_loss={best_s1_val_loss:.4f}, val_accuracy={best_s1_val_acc:.4f}")
    del train_feats, train_feat_labels, feat_list, val_feats, head_model

    # -------------------- Stage 2: Fine-Tuning conv5 (denseblock4) --------------------
    print(f"\n=== Stage 2: Fine-tuning conv5 (denseblock4) non-BN layers (up to {STAGE2_EPOCHS} epochs, lr={STAGE2_LR}) ===")
    base_model.trainable = True
    unfrozen_count = 0
    for layer in base_model.layers:
        if isinstance(layer, layers.BatchNormalization) or not layer.name.startswith("conv5"):
            layer.trainable = False
        else:
            layer.trainable = True
            unfrozen_count += 1
    print(f"Unfrozen non-BN layers in DenseNet121 conv5: {unfrozen_count}")

    full_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=STAGE2_LR),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
        metrics=["accuracy"],
    )

    train_aug_ds = build_tf_dataset(train_imgs, train_oh, training=True, shuffle=True)
    h2 = full_model.fit(
        train_aug_ds,
        validation_data=val_eval_ds,
        epochs=STAGE2_EPOCHS,
        callbacks=[
            keras.callbacks.ModelCheckpoint(
                filepath=str(BEST_MODEL_PATH),
                monitor="val_loss",
                mode="min",
                save_best_only=True,
                initial_value_threshold=best_s1_val_loss,
                verbose=1,
            ),
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                mode="min",
                patience=STAGE2_PATIENCE,
                restore_best_weights=True,
                verbose=1,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                mode="min",
                factor=0.5,
                patience=2,
                min_lr=1e-6,
                verbose=1,
            ),
        ],
        verbose=2,
    )
    stage2_len = len(h2.history["loss"])
    for i in range(stage2_len):
        history_rows.append({
            "epoch": stage1_len + i + 1,
            "stage": "stage2_finetune",
            "loss": float(h2.history["loss"][i]),
            "accuracy": float(h2.history["accuracy"][i]),
            "val_loss": float(h2.history["val_loss"][i]),
            "val_accuracy": float(h2.history["val_accuracy"][i]),
        })
    best_s2_val_loss = min(h2.history["val_loss"])
    best_s2_val_acc = max(h2.history["val_accuracy"])
    print(f"Stage 2 finished: epochs={stage2_len}, best val_loss={best_s2_val_loss:.4f}, best val_accuracy={best_s2_val_acc:.4f}")

    # Save training history CSV and curves plot
    with HISTORY_CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "stage", "loss", "accuracy", "val_loss", "val_accuracy"])
        writer.writeheader()
        writer.writerows(history_rows)
    save_training_curves_png(history_rows, stage1_len, CURVES_PNG_PATH)

    # Free train images before loading test set
    del train_imgs, train_aug_ds

    # -------------------- Evaluation (Best Checkpoint selected by val_loss) --------------------
    print("\n=== Loading best checkpoint (selected by validation loss) ===")
    best_model = keras.models.load_model(str(BEST_MODEL_PATH))

    val_loss, val_acc = best_model.evaluate(val_eval_ds, verbose=2)
    val_probs = best_model.predict(val_eval_ds, verbose=0)
    val_pred = np.argmax(val_probs, axis=1)
    val_cm = compute_confusion_matrix(val_labels, val_pred)
    val_logloss = compute_unsmoothed_logloss(val_labels, val_probs)
    val_report = format_report_section(
        "DENSENET121 VALIDATION SET REPORT (model selection split)",
        val_cm, float(val_loss), val_logloss, float(val_acc), val_labels, val_pred, val_pids,
    )
    del val_imgs, val_eval_ds

    print("\n=== Evaluating best checkpoint on existing test set ===")
    test_imgs = load_images_to_array(test_paths, "test")
    test_ds = build_tf_dataset(test_imgs, test_oh, training=False, shuffle=False)
    test_loss, test_acc = best_model.evaluate(test_ds, verbose=2)
    test_probs = best_model.predict(test_ds, verbose=0)
    test_pred = np.argmax(test_probs, axis=1)
    test_cm = compute_confusion_matrix(test_labels, test_pred)
    test_logloss = compute_unsmoothed_logloss(test_labels, test_probs)

    # Save test confusion matrix CSV and PNG
    with CM_CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["True \\ Pred"] + CLASS_LABELS)
        for i, lbl in enumerate(CLASS_LABELS):
            writer.writerow([lbl] + [int(v) for v in test_cm[i]])
    save_confusion_matrix_png(test_cm, CM_PNG_PATH)

    disclosure = (
        "DISCLOSURE: The existing test set (results/splits/test.csv) was previously\n"
        "evaluated during MobileNetV2 development. Therefore, these test metrics do NOT\n"
        "represent a strictly untouched final hold-out evaluation. Model selection used\n"
        "validation loss only.\n"
    )
    test_report = format_report_section(
        "DENSENET121 TEST SET CLASSIFICATION REPORT",
        test_cm, float(test_loss), test_logloss, float(test_acc), test_labels, test_pred, test_pids,
    )
    full_report = disclosure + "\n" + test_report + "\n" + val_report
    REPORT_TXT_PATH.write_text(full_report, encoding="utf-8")
    print("\n" + full_report)

    best_row = min(history_rows, key=lambda r: r["val_loss"])
    elapsed = time.time() - start_time

    summary_lines = [
        "DENSENET121 TRAINING CONFIGURATION & SUMMARY",
        "============================================",
        f"Seed                     : {SEED}",
        f"TensorFlow / Keras       : {tf.__version__} / {keras.__version__}",
        f"Compute device           : {device_summary}",
        f"Architecture             : DenseNet121 (ImageNet weights, include_top=False)",
        f"Classification head      : GAP -> Dropout(0.4) -> Dense(256, relu) -> Dropout(0.3) -> Dense(3, softmax)",
        f"Input size / channels    : {IMG_SIZE[0]}x{IMG_SIZE[1]} RGB (grayscale converted to 3-channel RGB)",
        f"Preprocessing            : Rescaling(1/255) -> ImageNet Normalization(mean={IMAGENET_MEAN}, std=[0.229,0.224,0.225])",
        f"                           [matches densenet.preprocess_input, max abs diff ~2.4e-7]",
        f"Training augmentation    : RandomFlip(H), RandomRotation(0.05), RandomZoom(0.08), RandomTranslation(0.04)",
        f"Loss function            : CategoricalCrossentropy(label_smoothing={LABEL_SMOOTHING})",
        f"Batch size               : {BATCH_SIZE} (Stage 1 cached head: 64)",
        f"Class mapping            : {CLASS_TO_IDX}",
        f"Splits used              : train={len(train_paths)}, validation={len(val_paths)}, test={len(test_paths)}",
        f"Stage 1 (frozen, cached) : 1 clean + {STAGE1_AUG_PASSES} aug feature pass, head {stage1_len}/{STAGE1_EPOCHS} ep, Adam lr={STAGE1_LR}, verified val_loss={best_s1_val_loss:.4f}, val_acc={best_s1_val_acc:.4f}",
        f"Stage 2 (conv5 finetune) : {stage2_len}/{STAGE2_EPOCHS} ep, {unfrozen_count} non-BN conv5 layers unfrozen, Adam lr={STAGE2_LR}, best val_loss={best_s2_val_loss:.4f}, best val_acc={best_s2_val_acc:.4f}",
        f"Best saved checkpoint    : epoch {best_row['epoch']} ({best_row['stage']}), val_loss={best_row['val_loss']:.4f}, val_accuracy={best_row['val_accuracy']:.4f}",
        f"Final val (best ckpt)    : smooth_loss={float(val_loss):.4f}, log_loss={val_logloss:.4f}, acc={float(val_acc):.4f} ({float(val_acc) * 100:.2f}%)",
        f"Final test (best ckpt)   : smooth_loss={float(test_loss):.4f}, log_loss={test_logloss:.4f}, acc={float(test_acc):.4f} ({float(test_acc) * 100:.2f}%)",
        f"Total runtime            : {elapsed / 60:.2f} minutes",
        "",
        "DISCLOSURES & LIMITATIONS",
        "-------------------------",
        "1. The existing test set was already evaluated during MobileNetV2 development;",
        "   do NOT treat these test metrics as an untouched final hold-out evaluation.",
        "   Model selection used validation loss only.",
        "2. COVID patient IDs are unavailable; COVID images are grouped only by perceptual",
        "   similarity (similar_images_report.txt), so COVID patient-level separation",
        "   cannot be guaranteed.",
        "",
        "SAVED ARTIFACTS",
        "---------------",
        f"Model                 : {BEST_MODEL_PATH}",
        f"Training history CSV  : {HISTORY_CSV_PATH}",
        f"Accuracy/Loss curves  : {CURVES_PNG_PATH}",
        f"Confusion matrix CSV  : {CM_CSV_PATH}",
        f"Confusion matrix PNG  : {CM_PNG_PATH}",
        f"Classification report : {REPORT_TXT_PATH}",
        f"Training summary      : {SUMMARY_TXT_PATH}",
    ]
    SUMMARY_TXT_PATH.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(f"Summary saved to: {SUMMARY_TXT_PATH}")
    print(f"Total runtime: {elapsed / 60:.2f} minutes")


if __name__ == "__main__":
    main()
