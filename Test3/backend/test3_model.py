"""Train and evaluate a separate Test 3 CNN with resumable fold checkpoints."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

TEST3_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = TEST3_ROOT / "data" / "processed" / "test3" / "test3_dataset.npz"
DEFAULT_RESULTS = TEST3_ROOT / "data" / "processed" / "test3"
DEFAULT_MODEL = TEST3_ROOT / "models" / "test3_real_vs_artificial.keras"


def _tensorflow():
    try:
        import tensorflow as tf
    except Exception as exc:
        raise RuntimeError("TensorFlow is required. Install requirements.txt in this project environment.") from exc
    return tf


def build_test3_model(channel_count: int):
    """Build a fresh 20×20 CNN; no Test 1 model or weights are loaded."""
    tf = _tensorflow()
    layers = tf.keras.layers
    model = tf.keras.Sequential(name="test3_real_vs_artificial")
    model.add(layers.Input(shape=(20, 20, channel_count), name="input_tensor"))
    for stage in range(1, 4):
        model.add(layers.Conv2D(32, (3, 3), padding="same", activation="relu", name=f"conv{stage}"))
        model.add(layers.MaxPooling2D((2, 2), padding="same", name=f"pool{stage}"))
    model.add(layers.Flatten(name="flatten"))
    model.add(layers.Dense(512, activation="relu", name="dense_512"))
    model.add(layers.Dense(64, activation="relu", name="dense_64"))
    model.add(layers.Dense(1, activation="sigmoid", name="classification_output"))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy"), tf.keras.metrics.AUC(name="auc")],
    )
    return model


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def _epoch_checkpoint_callback(tf, checkpoint_prefix: Path, fingerprint: str):
    """Save to alternating files so an interrupted write leaves one older checkpoint."""
    class EpochCheckpoint(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            slot = "A" if epoch % 2 == 0 else "B"
            weights_path = checkpoint_prefix.with_name(checkpoint_prefix.name + f"_{slot}.weights.h5")
            state_path = checkpoint_prefix.with_name(checkpoint_prefix.name + f"_{slot}.json")
            self.model.save_weights(weights_path)
            _atomic_json(state_path, {
                "fingerprint": fingerprint,
                "completed_epochs": int(epoch + 1),
            })

    return EpochCheckpoint()


def _resume_epoch(model, checkpoint_prefix: Path, fingerprint: str) -> int:
    """Restore the newest readable checkpoint for this exact configuration."""
    candidates = []
    for slot in ("A", "B"):
        weights_path = checkpoint_prefix.with_name(checkpoint_prefix.name + f"_{slot}.weights.h5")
        state_path = checkpoint_prefix.with_name(checkpoint_prefix.name + f"_{slot}.json")
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state.get("fingerprint") == fingerprint and weights_path.exists():
                candidates.append((int(state.get("completed_epochs", 0)), weights_path))
        except (OSError, ValueError):
            continue
    for completed_epochs, weights_path in sorted(candidates, reverse=True):
        try:
            model.load_weights(weights_path)
            return completed_epochs
        except Exception:
            continue
    return 0


def _metrics(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    predicted = (probabilities >= 0.5).astype(np.int64)
    auc = float(roc_auc_score(y_true, probabilities)) if len(np.unique(y_true)) == 2 else None

    print("accuracy", float(accuracy_score(y_true, predicted)),
            "precision", float(precision_score(y_true, predicted, zero_division=0)),
            "recall", float(recall_score(y_true, predicted, zero_division=0)),
            "f1_score", float(f1_score(y_true, predicted, zero_division=0)),
            "roc_auc", auc,
            "confusion_matrix", confusion_matrix(y_true, predicted, labels=[0, 1]).tolist(),
            "sample_count", int(len(y_true)))
    
    return {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1_score": float(f1_score(y_true, predicted, zero_division=0)),
        "roc_auc": auc,
        "confusion_matrix": confusion_matrix(y_true, predicted, labels=[0, 1]).tolist(),
        "sample_count": int(len(y_true)),
    }


def _class_weights(y: np.ndarray) -> dict[int, float]:
    counts = np.bincount(y.astype(int), minlength=2)
    total = int(counts.sum())
    return {label: total / (2 * int(count)) for label, count in enumerate(counts) if count}


def _fingerprint(X: np.ndarray, y: np.ndarray, groups: np.ndarray, config: dict) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(X).tobytes())
    digest.update(y.tobytes())
    digest.update(groups.astype(str).tobytes())
    digest.update(json.dumps(config, sort_keys=True).encode("utf-8"))
    return digest.hexdigest()[:20]


def _plot_artifacts(y_true: np.ndarray, probabilities: np.ndarray, history_csv: Path, output_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import RocCurveDisplay

    confusion = confusion_matrix(y_true, (probabilities >= 0.5).astype(int), labels=[0, 1])
    figure, axis = plt.subplots(figsize=(5, 4))
    image = axis.imshow(confusion, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set_xticks([0, 1], ["Artificial", "Real"])
    axis.set_yticks([0, 1], ["Artificial", "Real"])
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_title("Test 3 held-out confusion matrix")
    for row in range(2):
        for column in range(2):
            axis.text(column, row, str(int(confusion[row, column])), ha="center", va="center")
    figure.tight_layout()
    figure.savefig(output_dir / "test3_confusion_matrix.png", dpi=160)
    plt.close(figure)

    if len(np.unique(y_true)) == 2:
        figure, axis = plt.subplots(figsize=(5, 4))
        RocCurveDisplay.from_predictions(y_true, probabilities, ax=axis)
        axis.set_title("Test 3 held-out ROC curve")
        figure.tight_layout()
        figure.savefig(output_dir / "test3_roc_curve.png", dpi=160)
        plt.close(figure)

    if history_csv.exists():
        with history_csv.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if rows:
            epochs = [int(row["epoch"]) for row in rows]
            figure, axis = plt.subplots(figsize=(7, 4))
            for key in ("loss", "val_loss"):
                if key in rows[0]:
                    axis.plot(epochs, [float(row[key]) for row in rows], label=key.replace("_", " "))
            axis.set_xlabel("Epoch")
            axis.set_ylabel("Binary cross-entropy")
            axis.set_title("Test 3 training and validation loss")
            axis.legend()
            figure.tight_layout()
            figure.savefig(output_dir / "test3_training_loss.png", dpi=160)
            plt.close(figure)


def train_test3(
    dataset_path: Path = DEFAULT_DATASET,
    model_path: Path = DEFAULT_MODEL,
    output_dir: Path = DEFAULT_RESULTS,
    *,
    folds: int = 10,
    epochs: int = 80,
    batch_size: int = 8,
    patience: int = 10,
    seed: int = 42,
    verbose: int = 0,
) -> dict:
    """Run group-aware CV, train a final fresh model, and test once.

    Fold metrics are written after each fold. Keras BackupAndRestore saves
    epoch-level training state for an interrupted fold and final training.
    """
    tf = _tensorflow()
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Test 3 dataset does not exist: {dataset_path}")
    with np.load(dataset_path, allow_pickle=False) as data:
        X = np.asarray(data["X"], dtype=np.float32)
        y = np.asarray(data["y"], dtype=np.int64)
        groups = np.asarray(data["groups"], dtype=str)
        splits = np.asarray(data["splits"], dtype=str)
        channel_names = data["channel_names"].astype(str).tolist()

    if X.ndim != 4 or X.shape[1:3] != (20, 20) or X.shape[-1] != len(channel_names):
        raise ValueError(f"Unexpected Test 3 input shape: {X.shape}; channels={channel_names}")
    if not np.isfinite(X).all() or set(np.unique(y)) != {0, 1}:
        raise ValueError("Test 3 data must contain finite matrices and both binary labels.")
    train_mask = splits == "train"
    validation_mask = splits == "validation"
    test_mask = splits == "test"
    if not all(mask.any() for mask in (train_mask, validation_mask, test_mask)):
        raise ValueError("Train, validation, and test splits must all contain samples.")
    for name, mask in (("train", train_mask), ("validation", validation_mask), ("test", test_mask)):
        if len(np.unique(y[mask])) != 2:
            raise ValueError(f"Split {name} must contain both labels.")
    if (set(groups[train_mask]) & set(groups[validation_mask]) or
            set(groups[train_mask]) & set(groups[test_mask]) or
            set(groups[validation_mask]) & set(groups[test_mask])):
        raise ValueError("Source-pair group leakage detected across train/validation/test.")

    config = {
        "channels": channel_names, "folds": folds, "epochs": epochs,
        "batch_size": batch_size, "patience": patience, "seed": seed,
        "input_shape": list(X.shape[1:]),
    }
    fingerprint = _fingerprint(X[train_mask], y[train_mask], groups[train_mask], config)
    cv_path = output_dir / "test3_cv_checkpoint.json"
    if cv_path.exists():
        saved = json.loads(cv_path.read_text(encoding="utf-8"))
        fold_results = saved.get("fold_results", []) if saved.get("fingerprint") == fingerprint else []
    else:
        fold_results = []
    completed_folds = {int(row["fold"]) for row in fold_results}
    group_count = len(set(groups[train_mask].tolist()))
    actual_folds = min(folds, group_count)
    if actual_folds < 2:
        raise ValueError(f"10-fold CV needs at least two independent pair groups; found {group_count}.")
    splitter = StratifiedGroupKFold(n_splits=actual_folds, shuffle=True, random_state=seed)
    print(f"Test 3 CV: {actual_folds} folds, {group_count} source-pair groups.", flush=True)
    train_X = X[train_mask]
    train_y = y[train_mask]
    train_groups = groups[train_mask]
    for fold_number, (fit_idx, validation_idx) in enumerate(splitter.split(train_X, train_y, train_groups), start=1):
        if fold_number in completed_folds:
            print(f"Fold {fold_number}/{actual_folds}: already checkpointed; reusing metrics.", flush=True)
            continue
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed + fold_number)
        model = build_test3_model(X.shape[-1])
        checkpoint_prefix = output_dir / f"test3_cv_{fingerprint}_fold_{fold_number:02d}"
        resume_epoch = _resume_epoch(model, checkpoint_prefix, fingerprint)
        callbacks = [
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
            _epoch_checkpoint_callback(tf, checkpoint_prefix, fingerprint),
        ]
        print(f"Starting fold {fold_number}/{actual_folds} at epoch {resume_epoch + 1}.", flush=True)
        history = None
        if resume_epoch < epochs:
            history = model.fit(
                train_X[fit_idx], train_y[fit_idx],
                validation_data=(train_X[validation_idx], train_y[validation_idx]),
                initial_epoch=resume_epoch, epochs=epochs, batch_size=batch_size, verbose=verbose,
                class_weight=_class_weights(train_y[fit_idx]), callbacks=callbacks,
            )
        probabilities = model.predict(train_X[validation_idx], verbose=0).reshape(-1)
        result = _metrics(train_y[validation_idx], probabilities)
        result.update({
            "fold": fold_number,
            "train_samples": int(len(fit_idx)),
            "validation_samples": int(len(validation_idx)),
            "train_groups": int(len(set(train_groups[fit_idx].tolist()))),
            "validation_groups": int(len(set(train_groups[validation_idx].tolist()))),
            "epochs_ran": int(resume_epoch + len(history.history.get("loss", []))) if history else resume_epoch,
        })
        fold_results.append(result)
        fold_results.sort(key=lambda row: int(row["fold"]))
        _atomic_json(cv_path, {
            "fingerprint": fingerprint,
            "folds": actual_folds,
            "seed": seed,
            "fold_results": fold_results,
        })
        auc = "n/a" if result["roc_auc"] is None else f"{result['roc_auc']:.4f}"
        print(
            f"Completed fold {fold_number}/{actual_folds}: accuracy={result['accuracy']:.4f}, "
            f"precision={result['precision']:.4f}, recall={result['recall']:.4f}, "
            f"F1={result['f1_score']:.4f}, ROC-AUC={auc}.", flush=True
        )
        del model

    fold_csv = output_dir / "test3_fold_metrics.csv"
    if fold_results:
        columns = list(fold_results[0])
        with fold_csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(fold_results)
    aggregate = {}
    for metric in ("accuracy", "precision", "recall", "f1_score", "roc_auc"):
        values = [row[metric] for row in fold_results if row.get(metric) is not None]
        aggregate[metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        } if values else None

    final_fingerprint = _fingerprint(X[train_mask], y[train_mask], groups[train_mask], {**config, "final": True})
    marker_path = output_dir / f"test3_final_complete_{final_fingerprint}.json"
    final_checkpoint_prefix = output_dir / f"test3_final_{final_fingerprint}"
    history_path = output_dir / "test3_training_history.csv"
    final_done = marker_path.exists() and model_path.exists()
    if not final_done:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)
        model = build_test3_model(X.shape[-1])
        resume_epoch = _resume_epoch(model, final_checkpoint_prefix, final_fingerprint)
        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(
                str(model_path), monitor="val_loss", save_best_only=True, mode="min", verbose=0
            ),
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
            tf.keras.callbacks.CSVLogger(str(history_path), append=resume_epoch > 0),
            _epoch_checkpoint_callback(tf, final_checkpoint_prefix, final_fingerprint),
        ]
        print(f"Training final Test 3 model from epoch {resume_epoch + 1} (separate from Test 1).", flush=True)
        if resume_epoch < epochs:
            model.fit(
                X[train_mask], y[train_mask],
                validation_data=(X[validation_mask], y[validation_mask]),
                initial_epoch=resume_epoch, epochs=epochs, batch_size=batch_size, verbose=verbose,
                class_weight=_class_weights(y[train_mask]), callbacks=callbacks,
            )
        if not model_path.exists():
            model.save(model_path)
        _atomic_json(marker_path, {"complete": True, "fingerprint": final_fingerprint})
    else:
        print("Final Test 3 model is already checkpointed; reusing it.", flush=True)

    final_model = tf.keras.models.load_model(model_path)
    test_probabilities = final_model.predict(X[test_mask], verbose=0).reshape(-1)
    test_metrics = _metrics(y[test_mask], test_probabilities)
    result = {
        "task": "real antibody-antigen pair vs artificial mismatched pair",
        "architecture": "Three Conv2D(32, 3x3) + MaxPooling2D stages, Flatten, Dense(512), Dense(64), Dense(1 sigmoid); fresh initialization for every fold.",
        "input_shape": list(X.shape[1:]),
        "feature_channels": channel_names,
        "cv_method": "10-fold StratifiedGroupKFold on training data; each group is a disjoint block of two source complexes and four examples.",
        "cv_folds": actual_folds,
        "cv_fold_results": fold_results,
        "cv_mean_and_std": aggregate,
        "held_out_test_metrics": test_metrics,
        "split_counts": {
            name: {"total": int(np.sum(splits == name)), "real": int(np.sum((splits == name) & (y == 1))),
                  "mismatched": int(np.sum((splits == name) & (y == 0)))}
            for name in ("train", "validation", "test")
        },
        "confusion_matrix_order": ["artificially mismatched", "real"],
        "model_path": str(model_path),
        "selected_by": "minimum validation loss with early stopping",
        "reference_test3_scores_from_paper_not_model_results": {
            "accuracy": 0.5374, "precision": 0.5387, "recall": 0.6807,
            "f1_score": 0.5795, "roc_auc": 0.5069,
        },
        "test_labels": y[test_mask].astype(int).tolist(),
        "test_probabilities": test_probabilities.astype(float).tolist(),
    }
    _atomic_json(output_dir / "test3_metrics.json", result)
    _plot_artifacts(y[test_mask], test_probabilities, history_path, output_dir)
    print(
        "Held-out Test 3 evaluation: "
        f"accuracy={test_metrics['accuracy']:.4f}, precision={test_metrics['precision']:.4f}, "
        f"recall={test_metrics['recall']:.4f}, F1={test_metrics['f1_score']:.4f}, "
        f"ROC-AUC={test_metrics['roc_auc']:.4f}.", flush=True
    )
    return result


