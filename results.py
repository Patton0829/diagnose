"""Export image-based predictions and retain the source waveform identifiers."""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, recall_score

from training_source import ROOT


def export_predictions(model, generator, classes, output):
    image_root = ROOT / 'data' / 'images'
    with (image_root / 'maoming_index.csv').open(encoding='utf-8-sig') as handle:
        index = {row['image']: row for row in csv.DictReader(handle)}
    labels = {
        row['class_name']: row
        for row in json.loads((image_root / 'maoming_labels.json').read_text(encoding='utf-8'))
    }
    directory = Path(generator.directory)
    paths = [Path(name) for name in generator.filepaths]
    probability_batches = []
    for start in range(0, len(paths), 32):
        batch = []
        for path in paths[start:start + 32]:
            with Image.open(path) as image:
                batch.append(np.asarray(image.convert('RGB'), dtype=np.float32) / 255.0)
        probability_batches.append(model(np.asarray(batch), training=False).numpy())
    probabilities = np.concatenate(probability_batches)
    predictions = probabilities.argmax(axis=1)
    truth = np.asarray(generator.classes, dtype=int)

    rows = []
    for i, path in enumerate(paths):
        image = path.relative_to(directory).as_posix()
        item = index[image]
        predicted_name, true_name = classes[predictions[i]], classes[truth[i]]
        label = labels[predicted_name]
        rows.append({
            'sample_id': f'maoming:{image}',
            'image': f'data/images/maoming/{image}',
            'raw_file': item['raw_file'],
            'raw_sample_index': int(item['sample_index']),
            'predicted_class': predicted_name,
            'predicted_fault_type': label['fault_type'],
            'predicted_direction': label['direction'],
            'is_fault': label['is_fault'],
            'confidence': float(probabilities[i, predictions[i]]),
            'true_class': true_name,
            'correct': bool(predictions[i] == truth[i]),
        })
    with (output / 'predictions.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    faults = [row for row in rows if row['is_fault'] is True]
    with (output / 'fault_records.jsonl').open('w', encoding='utf-8') as handle:
        for row in faults:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    summary = {
        'sample_count': len(rows),
        'predicted_fault_count': len(faults),
        'accuracy': float(accuracy_score(truth, predictions)),
        'f1_macro': float(f1_score(truth, predictions, average='macro', zero_division=0)),
        'recall_macro': float(recall_score(truth, predictions, average='macro', zero_division=0)),
        'class_indices': {name: i for i, name in enumerate(classes)},
        'raw_waveforms_included': False,
    }
    (output / 'diagnosis_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
    )
