"""Train the bundled Maoming bidirectional-attention model."""
import argparse
import json
import os
from pathlib import Path

from artifacts import append_log, output_directory, output_lock, staged_artifacts, start_training_output
from training_source import ROOT, run_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not 1 <= args.epochs <= 100 or args.batch_size < 1:
        parser.error('--epochs must be in 1–100 and --batch-size must be positive')
    args.max_per_class = None

    os.environ.setdefault('MPLBACKEND', 'Agg')
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(args.seed)
    images = ROOT / 'data' / 'images' / 'maoming'
    classes = sorted(folder.name for folder in images.iterdir() if folder.is_dir())
    output = output_directory(args.output)
    with output_lock(output):
        start_training_output(output)
        config = {'method': 'attention', 'domain': 'maoming', 'classes': classes,
                  'epochs': args.epochs, 'batch_size': args.batch_size, 'seed': args.seed}
        (output / 'run_config.json').write_text(
            json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
        )
        start = f'[run] diagnose; attention; epochs={args.epochs}; output={output}'
        append_log(output, start)
        print(start, flush=True)
        with staged_artifacts(output, 'model', 'diagnosis') as staged:
            run_source('attention', classes, images, images, output, args, staged)
        done = f'[done] {output}'
        append_log(output, done)
        print(done, flush=True)


if __name__ == '__main__':
    main()
