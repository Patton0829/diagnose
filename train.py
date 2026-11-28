"""Train the bundled Maoming bidirectional-attention model."""
import argparse
import json
import os
from pathlib import Path
from tempfile import mkdtemp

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
    if args.output is None:
        output_root = ROOT / 'outputs'
        output_root.mkdir(exist_ok=True)
        output = Path(mkdtemp(prefix='maoming-', dir=output_root))
    else:
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=True)
    try:
        (output / 'training.jsonl').touch(exist_ok=False)
    except FileExistsError:
        parser.error(f'output already contains a training run: {output}')

    config = {'method': 'attention', 'domain': 'maoming', 'classes': classes,
              'epochs': args.epochs, 'batch_size': args.batch_size, 'seed': args.seed}
    (output / 'run_config.json').write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
    )
    print(f'[run] attention; epochs={args.epochs}; output={output}', flush=True)
    run_source('attention', classes, images, images, output, args)
    print(f'[done] {output}', flush=True)


if __name__ == '__main__':
    main()
