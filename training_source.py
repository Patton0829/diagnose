"""Portable training adapter from the full diagnose package."""
from __future__ import annotations

import ast
import json
from pathlib import Path

from artifacts import append_log, load_labels, publish_model

ROOT = Path(__file__).resolve().parent
SCRIPTS = {"attention": '对应大论文第三章/双向注意力机制.py'}


class PortableSource(ast.NodeTransformer):
    """Adapt paths, class count and run parameters; preserve learning formulas."""
    def __init__(self, paths, classes, epochs, checkpoint, method):
        self.paths = paths
        self.classes = classes
        self.epochs = epochs
        self.checkpoint = checkpoint
        self.method = method

    def visit_Assign(self, node):
        node = self.generic_visit(node)
        for target in node.targets:
            if not isinstance(target, ast.Name):
                continue
            if target.id in self.paths:
                node.value = ast.Constant(str(self.paths[target.id]))
            elif target.id == "epochs" and isinstance(node.value, ast.Constant):
                if self.epochs is not None and isinstance(node.value.value, int):
                    node.value = ast.Constant(min(node.value.value, self.epochs))
        return node

    def visit_ClassDef(self, node):
        node = self.generic_visit(node)
        # Keras passes name/trainable/dtype when restoring custom attention layers.
        if node.name.endswith("Attention"):
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    if item.args.kwarg is None:
                        item.args.kwarg = ast.arg(arg="kwargs")
                        for call in ast.walk(item):
                            if (
                                isinstance(call, ast.Call)
                                and isinstance(call.func, ast.Attribute)
                                and call.func.attr == "__init__"
                                and isinstance(call.func.value, ast.Call)
                                and isinstance(call.func.value.func, ast.Name)
                                and call.func.value.func.id == "super"
                            ):
                                call.keywords.append(ast.keyword(
                                    arg=None, value=ast.Name(id="kwargs", ctx=ast.Load())
                                ))
        return node

    def visit_Expr(self, node):
        call = node.value
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
            if isinstance(call.func.value, ast.Name) and call.func.value.id == "model" and call.func.attr == "save":
                return None  # The runner publishes the model and its metadata together.
        return self.generic_visit(node)

    def visit_Call(self, node):
        node = self.generic_visit(node)
        name = (
            node.func.id if isinstance(node.func, ast.Name)
            else node.func.attr if isinstance(node.func, ast.Attribute) else ""
        )
        if name == "Dense" and any(
            kw.arg == "activation" and isinstance(kw.value, ast.Constant)
            and kw.value.value == "softmax" for kw in node.keywords
        ) and node.args:
            node.args[0] = ast.Constant(len(self.classes))
        if name == "SelfAttention" and self.method in ("channel", "spatial"):
            node.func = ast.Name(
                id="ChannelAttention" if self.method == "channel" else "SpatialAttention",
                ctx=ast.Load(),
            )
            if self.method == "spatial":
                node.args = []; node.keywords = []
        if name == "load_model" and node.args and self.checkpoint:
            node.args[0] = ast.Constant(str(self.checkpoint))
        if name == "flow_from_directory" and isinstance(node.func, ast.Attribute):
            node.args.insert(0, node.func.value)
            node.func = ast.Name(id="_flow_directory", ctx=ast.Load())
        if name == "fit" and isinstance(node.func, ast.Attribute):
            node.args.insert(0, node.func.value)
            node.func = ast.Name(id="_logged_fit", ctx=ast.Load())
        if self.epochs is not None:
            for keyword in node.keywords:
                if keyword.arg == "epochs" and isinstance(keyword.value, ast.Constant):
                    if isinstance(keyword.value.value, int):
                        keyword.value = ast.Constant(
                            min(keyword.value.value, self.epochs)
                        )
        return node


def attention_custom_objects():
    path = ROOT / "original" / SCRIPTS["attention"]
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    tree.body = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef))]
    tree = ast.fix_missing_locations(PortableSource({}, [], None, None, "attention").visit(tree))
    namespace = {"__name__": "original_attention_layers"}
    exec(compile(tree, str(path), "exec"), namespace)
    return {"BidirectionalAttention": namespace["BidirectionalAttention"]}


def run_source(method, classes, source, target, output, args, artifacts, checkpoint=None):
    import numpy as np
    import tensorflow as tf
    from sklearn.metrics import (
        accuracy_score, classification_report, confusion_matrix, f1_score, recall_score
    )
    import matplotlib.pyplot as plt
    import seaborn as sns

    output.mkdir(parents=True, exist_ok=True)
    data_path = source if method in ("attention", "topdown") else target
    paths = {
        "data_dir": data_path, "source_data_dir": source,
        "target_data_dir": target, "target_data_path": target,
        "train_data_dir": target, "output_dir": output,
    }
    raw = ROOT / "original" / SCRIPTS[method]
    transformer = PortableSource(
        paths, classes, args.epochs, checkpoint, method
    )
    tree = ast.fix_missing_locations(transformer.visit(
        ast.parse(raw.read_text(encoding="utf-8-sig"), filename=str(raw))
    ))
    # Save the exact adapted source for reproducibility and transparent changes.
    (output / "executed_source.py").write_text(ast.unparse(tree), encoding="utf-8")
    stage = {"fit_index": 0}

    class Progress(tf.keras.callbacks.Callback):
        def __init__(self, fit_index):
            super().__init__()
            self.fit_index = fit_index
            self.curves = {"accuracy": {}, "loss": {}}

        def on_epoch_end(self, epoch, logs=None):
            with (output / "training.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({
                    "fit_index": self.fit_index, "epoch": epoch + 1,
                    **{key: float(value) for key, value in (logs or {}).items()},
                }) + "\n")
            for metric, filename in (("accuracy", "acc_data.json"), ("loss", "loss_data.json")):
                curve = self.curves[metric]
                curve[str(epoch + 1)] = float(logs[metric])
                pending = output / f".{filename}.tmp"
                pending.write_text(json.dumps(curve, allow_nan=False) + "\n", encoding="utf-8")
                pending.replace(output / filename)
            append_log(output, f"Epoch {epoch + 1}/{args.epochs} - loss: {logs['loss']:.4f}"
                       f" - accuracy: {logs['accuracy']:.4f} - val_loss: {logs['val_loss']:.4f}"
                       f" - val_accuracy: {logs['val_accuracy']:.4f}")

    def logged_fit(model, *fit_args, **fit_kwargs):
        stage["fit_index"] += 1
        callbacks = list(fit_kwargs.pop("callbacks", []) or [])
        callbacks.append(Progress(stage["fit_index"]))
        return model.fit(*fit_args, callbacks=callbacks, **fit_kwargs)

    def flow_directory(datagen, *flow_args, **flow_kwargs):
        flow_kwargs["classes"] = classes
        flow_kwargs["batch_size"] = args.batch_size
        generator = datagen.flow_from_directory(*flow_args, **flow_kwargs)
        if args.max_per_class:
            selected = []
            for label in range(len(classes)):
                selected.extend(np.flatnonzero(
                    generator.classes == label
                )[:args.max_per_class].tolist())
            selected = np.asarray(sorted(selected), dtype=int)
            generator._filepaths = [generator.filepaths[i] for i in selected]
            generator.filenames = [generator.filenames[i] for i in selected]
            generator.classes = generator.classes[selected]
            generator.n = len(selected); generator.samples = len(selected)
            generator.index_array = None
        return generator

    namespace = {
        "__name__": "__main__", "__file__": str(raw),
        "_flow_directory": flow_directory, "_logged_fit": logged_fit,
        "accuracy_score": accuracy_score, "classification_report": classification_report,
        "confusion_matrix": confusion_matrix, "f1_score": f1_score,
        "recall_score": recall_score, "plt": plt, "sns": sns,
    }
    exec(compile(tree, str(raw), "exec"), namespace)
    if "model" not in namespace:
        for number in plt.get_fignums():
            plt.figure(number).savefig(
                output / f"figure_{number:02d}.png", dpi=150, bbox_inches="tight"
            )
        return None
    model = namespace["model"]
    labels = load_labels(source.parent / f"{source.name}_labels.json")
    publish_model(artifacts, "diagnose", classes, labels, model.save)
    candidates = (
        "validation_generator_target", "target_val_gen",
        "validation_target_generator", "validation_generator",
        "train_generator",
    )
    validation = next(
        (namespace[key] for key in candidates if key in namespace), None
    )
    if validation is not None:
        from results import export_predictions
        export_predictions(model, validation, classes, labels, artifacts)
