"""Export diagnosis rows with their source sample identifiers."""

import csv
from pathlib import Path

import numpy as np
from PIL import Image

from artifacts import load_image, write_predictions
from training_source import ROOT


IMAGE_SIZE = 150


def predict_images(model, pixels):
    batches = [model(pixels[start:start + 32], training=False).numpy()
               for start in range(0, len(pixels), 32)]
    return np.concatenate(batches)


def maoming_records(directory, paths):
    with (ROOT / 'data/images/maoming_index.csv').open(encoding='utf-8-sig', newline='') as handle:
        index = {row['image']: row for row in csv.DictReader(handle)}
    records = []
    for path in paths:
        image = path.relative_to(directory).as_posix()
        item = index[image]
        records.append({
            'sample_id': f'maoming:{image}',
            'image': f'data/images/maoming/{image}',
            'raw_file': item['raw_file'],
            'raw_sample_index': int(item['sample_index']),
        })
    return records


def export_predictions(model, generator, classes, labels, output):
    paths = [Path(name) for name in generator.filepaths]
    records = maoming_records(Path(generator.directory), paths)
    pixels = np.asarray([load_image(path, IMAGE_SIZE, 'RGB', Image.Resampling.NEAREST) for path in paths]) / 255.0
    write_predictions(output, records, predict_images(model, pixels), classes, labels,
                      algorithm='diagnose', split='validation', truth=np.asarray(generator.classes, dtype=int))
