"""Diagnose Maoming validation images or external PNGs with a saved model."""

import os
from pathlib import Path

from PIL import Image

from artifacts import run_prediction
from results import IMAGE_SIZE, maoming_records, predict_images
from training_source import ROOT, attention_custom_objects


def load_validation(classes):
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    directory = ROOT / "data/images/maoming"
    # Match the original attention training script's per-class validation split.
    generator = ImageDataGenerator(validation_split=0.3).flow_from_directory(
        directory, target_size=(IMAGE_SIZE, IMAGE_SIZE), classes=classes,
        subset="validation", shuffle=False,
    )
    paths = [Path(name) for name in generator.filepaths]
    return directory, paths, maoming_records(directory, paths)


def load_predictor(model_path):
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    model = tf.keras.models.load_model(model_path, custom_objects=attention_custom_objects(), compile=False)
    return lambda pixels: predict_images(model, pixels)


if __name__ == "__main__":
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    run_prediction(
        "diagnose", IMAGE_SIZE, load_predictor, load_validation,
        color="RGB", resample=Image.Resampling.NEAREST,
    )
