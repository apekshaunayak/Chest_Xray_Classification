"""Train a MobileNetV2 3-class Chest X-ray classifier (COVID, NORMAL, PNEUMONIA).

Uses the existing frozen, patient/group-based splits under results/splits/:
  - results/splits/train.csv
  - results/splits/validation.csv
  - results/splits/test.csv  (used ONLY for final evaluation)

Two-stage transfer learning:
  Stage 1: Frozen MobileNetV2 backbone (ImageNet weights), train classification head.
  Stage 2: Fine-tune the top 30 non-BatchNormalization layers with a low learning rate.

NOTE: Uses Pillow for plots so no extra packages (matplotlib/scikit-learn) are needed.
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

STAGE1_EPOCHS = 10
STAGE1_LR = 1e-3
STAGE1_PATIENCE = 3

STAGE2_EPOCHS = 8
STAGE2_LR = 1e-5
STAGE2_PATIENCE = 3
UNFREEZE_TOP_LAYERS = 30

BASE_DIR = Path(__file__).resolve().parent.parent
SPLITS_DIR = BASE_DIR / "results" / "splits"
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"

TRAIN_CSV = SPLITS_DIR / "train.csv"
VAL_CSV = SPLITS_DIR / "validation.csv"
TEST_CSV = SPLITS_DIR / "test.csv"

BEST_MODEL_PATH = MODELS_DIR / "best_mobilenetv2_model.keras"
HISTORY_CSV_PATH = RESULTS_DIR / "mobilenetv2_training_history.csv"
CURVES_PNG_PATH = RESULTS_DIR / "mobilenetv2_accuracy_loss.png"
CM_PNG_PATH = RESULTS_DIR / "mobilenetv2_confusion_matrix.png"
CM_CSV_PATH = RESULTS_DIR / "mobilenetv2_confusion_matrix.csv"
REPORT_TXT_PATH = RESULTS_DIR / "mobilenetv2_classification_report.txt"
SUMMARY_TXT_PATH = RESULTS_DIR / "mobilenetv2_training_summary.txt"


def set_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def read_split_csv(csv_path):
    paths, labels = [], []
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            img_path = row["Image Path"].strip()
            cls_name = row["Class"].strip().lower()
            if cls_name not in CLASS_TO_IDX:
                raise ValueError(f"Unknown class '{cls_name}' in {csv_path}")
            paths.append(img_path)
            labels.append(CLASS_TO_IDX[cls_name])
    return paths, np.array(labels, dtype=np.int32)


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


def build_tf_dataset(images, labels, training=False):
    ds = tf.data.Dataset.from_tensor_slices((images, labels))
    if training:
        ds = ds.shuffle(buffer_size=len(images), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(BATCH_SIZE)
    if training:
        # Augmentation is applied ONLY to training images (never validation or test).
        augmenter = keras.Sequential(
            [
                layers.RandomFlip("horizontal", seed=SEED),
                layers.RandomRotation(0.05, fill_mode="nearest", seed=SEED),
                layers.RandomZoom(0.08, fill_mode="nearest", seed=SEED),
                layers.RandomTranslation(0.04, 0.04, fill_mode="nearest", seed=SEED),
            ],
            name="train_augmentation",
        )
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


def build_model():
    inputs = keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name="input_image")
    # Equivalent to tf.keras.applications.mobilenet_v2.preprocess_input ([0, 255] -> [-1, 1])
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="mobilenetv2_preprocess")(inputs)

    base_model = keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(0.3, name="head_dropout")(x)
    outputs = layers.Dense(len(CLASSES), activation="softmax", name="predictions")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="mobilenetv2_chest_xray")
    return model, base_model


def compute_confusion_matrix(y_true, y_pred, num_classes=3):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def format_classification_report(cm, test_loss, test_acc):
    lines = [
        "MOBILENETV2 TEST SET CLASSIFICATION REPORT",
        "==========================================",
        f"Test samples : {int(cm.sum())}",
        f"Test loss    : {test_loss:.4f}",
        f"Test accuracy: {test_acc:.4f} ({test_acc * 100:.2f}%)",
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
        lines.append(f"{lbl:<12} " + " ".join(f"{int(cm[i, j]):10d}" for j in range(len(CLASS_LABELS))))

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
    w, h = 1400, 620
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    title_font = _get_font(22, bold=True)
    sub_font = _get_font(18, bold=True)
    label_font = _get_font(14, bold=False)

    draw.text((w // 2 - 220, 18), "MobileNetV2 Training History (Accuracy & Loss)", fill=(20, 20, 20), font=title_font)

    epochs = [r["epoch"] for r in history_rows]
    panels = [
        ("Accuracy", "accuracy", "val_accuracy", (50, 90, 660, 540)),
        ("Loss", "loss", "val_loss", (740, 90, 1350, 540)),
    ]
    train_color = (31, 119, 180)
    val_color = (214, 39, 40)

    for title, k_train, k_val, (x0, y0, x1, y1) in panels:
        draw.text((x0 + 250, y0 - 32), title, fill=(30, 30, 30), font=sub_font)
        draw.rectangle([x0, y0, x1, y1], outline=(80, 80, 80), width=2)

        vals = [r[k_train] for r in history_rows] + [r[k_val] for r in history_rows]
        if k_train == "accuracy":
            ymin, ymax = max(0.0, min(vals) - 0.05), min(1.0, max(vals) + 0.03)
        else:
            ymin, ymax = 0.0, max(vals) * 1.1
        if ymax <= ymin:
            ymax = ymin + 1.0

        def to_xy(ep_idx, val):
            px = x0 + 15 + (x1 - x0 - 30) * (ep_idx / max(1, len(epochs) - 1))
            py = y1 - 15 - (y1 - y0 - 30) * ((val - ymin) / (ymax - ymin))
            return px, py

        # Horizontal grid lines
        for t in range(6):
            frac = t / 5.0
            gv = ymin + frac * (ymax - ymin)
            gy = int(y1 - 15 - (y1 - y0 - 30) * frac)
            draw.line([(x0 + 1, gy), (x1 - 1, gy)], fill=(230, 230, 230), width=1)
            draw.text((x0 - 48, gy - 8), f"{gv:.2f}", fill=(60, 60, 60), font=label_font)

        # Epoch ticks
        for idx, ep in enumerate(epochs):
            px, _ = to_xy(idx, ymin)
            draw.text((int(px) - 5, y1 + 8), str(ep), fill=(60, 60, 60), font=label_font)
        draw.text(((x0 + x1) // 2 - 22, y1 + 32), "Epoch", fill=(40, 40, 40), font=label_font)

        # Stage boundary marker
        if 0 < stage1_len < len(epochs):
            bx, _ = to_xy(stage1_len - 0.5, ymin)
            for yy in range(y0 + 5, y1 - 5, 10):
                draw.line([(bx, yy), (bx, min(yy + 5, y1 - 5))], fill=(120, 120, 120), width=2)
            draw.text((int(bx) - 108, y0 + 8), "Fine-tuning start", fill=(90, 90, 90), font=label_font)

        # Plot lines and points
        for key, color in ((k_train, train_color), (k_val, val_color)):
            pts = [to_xy(i, r[key]) for i, r in enumerate(history_rows)]
            if len(pts) >= 2:
                draw.line(pts, fill=color, width=3)
            for px, py in pts:
                draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=color)

        # Legend (bottom-right for accuracy, top-right for loss? Place cleanly inside lower-left / upper-right away from data)
        if k_train == "accuracy":
            lx, ly = x1 - 150, y1 - 66
        else:
            lx, ly = x1 - 150, y0 + 12
        draw.rectangle([lx, ly, lx + 140, ly + 52], fill=(255, 255, 255), outline=(180, 180, 180))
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

    tb = draw.textbbox((0, 0), "MobileNetV2 Test Confusion Matrix", font=title_font)
    draw.text(((w - (tb[2] - tb[0])) // 2, 24), "MobileNetV2 Test Confusion Matrix", fill=(20, 20, 20), font=title_font)

    gx0, gy0 = 230, 100
    cell = 160
    max_val = max(1, int(cm.max()))

    for r in range(3):
        row_sum = max(1, int(cm[r].sum()))
        for c in range(3):
            val = int(cm[r, c])
            ratio = val / max_val
            red = int(242 - 205 * ratio)
            green = int(246 - 170 * ratio)
            blue = int(252 - 90 * ratio)
            x0, y0 = gx0 + c * cell, gy0 + r * cell
            x1, y1 = x0 + cell, y0 + cell
            draw.rectangle([x0, y0, x1, y1], fill=(red, green, blue), outline=(140, 140, 140), width=2)

            txt_color = (255, 255, 255) if ratio > 0.55 else (20, 20, 20)
            count_txt = str(val)
            pct_txt = f"({100.0 * val / row_sum:.1f}%)"
            cb = draw.textbbox((0, 0), count_txt, font=cell_font)
            pb = draw.textbbox((0, 0), pct_txt, font=sub_font)
            draw.text((x0 + (cell - (cb[2] - cb[0])) // 2, y0 + cell // 2 - 24), count_txt, fill=txt_color, font=cell_font)
            draw.text((x0 + (cell - (pb[2] - pb[0])) // 2, y0 + cell // 2 + 10), pct_txt, fill=txt_color, font=sub_font)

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
    train_paths, train_labels = read_split_csv(TRAIN_CSV)
    val_paths, val_labels = read_split_csv(VAL_CSV)
    test_paths, test_labels = read_split_csv(TEST_CSV)

    print(f"Split sizes -> train: {len(train_paths)}, validation: {len(val_paths)}, test: {len(test_paths)}")

    # Pre-load resized RGB images into memory to speed up CPU training
    train_imgs = load_images_to_array(train_paths, "train")
    val_imgs = load_images_to_array(val_paths, "validation")

    train_ds = build_tf_dataset(train_imgs, train_labels, training=True)
    val_ds = build_tf_dataset(val_imgs, val_labels, training=False)

    # Build model
    model, base_model = build_model()
    print(f"Model built: total params={model.count_params():,}")

    history_rows = []

    # -------------------- Stage 1: Frozen Backbone --------------------
    print(f"\n=== Stage 1: Frozen MobileNetV2 head training (up to {STAGE1_EPOCHS} epochs, lr={STAGE1_LR}) ===")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=STAGE1_LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    s1_callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(BEST_MODEL_PATH),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=STAGE1_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    h1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=STAGE1_EPOCHS,
        callbacks=s1_callbacks,
        verbose=2,
    )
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
    best_s1_val_loss = min(h1.history["val_loss"])
    best_s1_val_acc = max(h1.history["val_accuracy"])
    print(f"Stage 1 finished: epochs={stage1_len}, best val_loss={best_s1_val_loss:.4f}, best val_accuracy={best_s1_val_acc:.4f}")

    # -------------------- Stage 2: Fine-Tuning --------------------
    print(f"\n=== Stage 2: Fine-tuning top {UNFREEZE_TOP_LAYERS} non-BN layers (up to {STAGE2_EPOCHS} epochs, lr={STAGE2_LR}) ===")
    # Restore best Stage 1 weights before fine-tuning
    model = keras.models.load_model(str(BEST_MODEL_PATH))
    base_model = next(layer for layer in model.layers if isinstance(layer, keras.Model))
    base_model.trainable = True
    unfrozen_count = 0
    for layer in reversed(base_model.layers):
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
        elif unfrozen_count < UNFREEZE_TOP_LAYERS:
            layer.trainable = True
            unfrozen_count += 1
        else:
            layer.trainable = False

    print(f"Unfrozen non-BN layers in MobileNetV2: {unfrozen_count}")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=STAGE2_LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    s2_callbacks = [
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
    ]

    h2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=STAGE2_EPOCHS,
        callbacks=s2_callbacks,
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

    # Free train/val image arrays before loading test set
    del train_imgs, val_imgs, train_ds, val_ds

    # -------------------- Final Evaluation on Held-Out Test Set --------------------
    print("\n=== Final Evaluation on Held-Out Test Set ===")
    best_model = keras.models.load_model(str(BEST_MODEL_PATH))
    test_imgs = load_images_to_array(test_paths, "test")
    test_ds = build_tf_dataset(test_imgs, test_labels, training=False)

    test_loss, test_acc = best_model.evaluate(test_ds, verbose=2)
    y_probs = best_model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)

    cm = compute_confusion_matrix(test_labels, y_pred, num_classes=len(CLASSES))

    # Save confusion matrix CSV and PNG
    with CM_CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["True \\ Pred"] + CLASS_LABELS)
        for i, lbl in enumerate(CLASS_LABELS):
            writer.writerow([lbl] + [int(v) for v in cm[i]])
    save_confusion_matrix_png(cm, CM_PNG_PATH)

    # Save classification report
    report_text = format_classification_report(cm, float(test_loss), float(test_acc))
    REPORT_TXT_PATH.write_text(report_text, encoding="utf-8")
    print("\n" + report_text)

    # Best overall epoch info
    best_row = min(history_rows, key=lambda r: r["val_loss"])
    elapsed = time.time() - start_time

    summary_lines = [
        "MOBILENETV2 TRAINING CONFIGURATION & SUMMARY",
        "============================================",
        f"Seed                     : {SEED}",
        f"TensorFlow / Keras       : {tf.__version__} / {keras.__version__}",
        f"Compute device           : {device_summary}",
        f"Architecture             : MobileNetV2 (ImageNet weights, include_top=False)",
        f"Classification head      : GlobalAveragePooling2D -> Dropout(0.3) -> Dense(3, softmax)",
        f"Input size / channels    : {IMG_SIZE[0]}x{IMG_SIZE[1]} RGB (grayscale converted to 3-channel RGB)",
        f"Preprocessing            : Rescaling(1/127.5, offset=-1.0) [exact MobileNetV2 preprocess_input]",
        f"Training augmentation    : RandomFlip(H), RandomRotation(0.05), RandomZoom(0.08), RandomTranslation(0.04)",
        f"Batch size               : {BATCH_SIZE}",
        f"Loss function            : sparse_categorical_crossentropy",
        f"Class mapping            : {CLASS_TO_IDX}",
        f"Splits used              : train={len(train_paths)}, validation={len(val_paths)}, test={len(test_paths)}",
        f"Stage 1 (frozen)         : {stage1_len}/{STAGE1_EPOCHS} epochs, Adam lr={STAGE1_LR}, patience={STAGE1_PATIENCE}, best val_loss={best_s1_val_loss:.4f}, best val_acc={best_s1_val_acc:.4f}",
        f"Stage 2 (fine-tune)      : {stage2_len}/{STAGE2_EPOCHS} epochs, top {unfrozen_count} non-BN layers unfrozen, Adam lr={STAGE2_LR}, patience={STAGE2_PATIENCE}, best val_loss={best_s2_val_loss:.4f}, best val_acc={best_s2_val_acc:.4f}",
        f"Best saved checkpoint    : epoch {best_row['epoch']} ({best_row['stage']}), val_loss={best_row['val_loss']:.4f}, val_accuracy={best_row['val_accuracy']:.4f}",
        f"Final test loss          : {float(test_loss):.4f}",
        f"Final test accuracy      : {float(test_acc):.4f} ({float(test_acc) * 100:.2f}%)",
        f"Total runtime            : {elapsed / 60:.2f} minutes",
        "",
        "DATA LIMITATION",
        "---------------",
        "NORMAL and PNEUMONIA are grouped by Patient ID (no shared patients across splits).",
        "COVID patient IDs are unavailable; COVID images are grouped only by perceptual",
        "similarity (similar_images_report.txt), so COVID patient-level separation cannot",
        "be guaranteed.",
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
