"""Creación del dataset de espectrogramas y de las particiones train/validación.

Extraído de Clasificacion.ipynb:
  1. Genera espectrogramas PNG a partir de los audios WAV (opcional, se omite
     si ya existen) aplicando el filtro de calidad de helpers/audio_quality.csv.
  2. Muestrea hasta `effective_max` imágenes por clase, particiona en
     train/validación (estratificado, 80/20) y guarda los splits como PNG en
     CNN1/train/{clase} y CNN1/validation/{clase} para cargarlos con
     torchvision.datasets.ImageFolder.

Uso:
    python creacion_dataset.py
    python creacion_dataset.py --solo-espectrogramas
    python creacion_dataset.py --solo-splits
    python creacion_dataset.py --regenerar
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import librosa
import librosa.display
from PIL import Image
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from configuraciones import (
    CLEAN_CSV_PATH, IMG_SIZE, LANGUAGES, SPLIT_BASE_DIR, SPECTROGRAM_DIRS,
    SPLIT_SEED, TRAIN_DIR, USE_CLEAN_FILTER, VAL_DIR, WAV_SOURCE_DIRS, SR,
)


# ============ GENERACIÓN DE ESPECTROGRAMAS ============
def create_spectrogram(audio_file, image_file, sr=SR):
    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

    y, _ = librosa.load(audio_file, sr=sr)
    ms = librosa.feature.melspectrogram(y=y, sr=sr)
    log_ms = librosa.power_to_db(ms, ref=np.max)
    librosa.display.specshow(log_ms, sr=sr)

    fig.savefig(image_file)
    plt.close(fig)


def load_exclude_files():
    """Utiliza la calidad de audio_quality.csv para filtrar archivos sospechosos de ruido."""
    if not USE_CLEAN_FILTER:
        return set()
    if os.path.exists(CLEAN_CSV_PATH):
        df_q = pd.read_csv(CLEAN_CSV_PATH)
        exclude = set(df_q[df_q['suspect_noise'] == True]['file'])
        print(f"Loaded {CLEAN_CSV_PATH}: excluding {len(exclude)} noise-suspect files")
        return exclude
    print(f"Warning: {CLEAN_CSV_PATH} not found. Run helpers/clean_dataset.py first.")
    return set()


def create_pngs_from_wavs(input_path, output_path, exclude_files):
    os.makedirs(output_path, exist_ok=True)
    skipped = 0
    for fname in os.listdir(input_path):
        input_file = os.path.join(input_path, fname)
        if not os.path.isfile(input_file) or not fname.lower().endswith('.wav'):
            continue
        if fname in exclude_files:
            skipped += 1
            continue
        output_file = os.path.join(output_path, fname.replace('.wav', '.png'))
        create_spectrogram(input_file, output_file)
    if skipped:
        print(f"  Skipped {skipped} noise-suspect files in {os.path.basename(output_path)}")


def generate_spectrograms(force=False):
    exclude_files = load_exclude_files()

    all_exist = all(
        os.path.exists(dst) and any(f.endswith('.png') for f in os.listdir(dst))
        for _, dst in WAV_SOURCE_DIRS
    )
    if all_exist and not force:
        print('Spectrogram PNGs already exist. Skipping generation.')
        return
    if force:
        print('Forcing spectrogram generation...')
    else:
        print('Spectrogram PNGs not found. Generating from WAV files...')
    for src, dst in WAV_SOURCE_DIRS:
        print(f'  {src} -> {dst}')
        create_pngs_from_wavs(src, dst, exclude_files)
    print('Done generating spectrograms.')


# ============ CARGA / MUESTREO / PARTICIONADO ============
def resize_pil(path, target_size=IMG_SIZE):
    """Carga un PNG y lo redimensiona igual que la libreta (interpolación NEAREST)."""
    img = Image.open(path).convert('RGB')
    return img.resize(target_size, Image.NEAREST)


def build_splits():
    """Replica la carga y partición de la libreta y guarda los splits como PNG."""
    available_per_class = [
        len([f for f in os.listdir(spec_dir) if f.lower().endswith('.png')])
        for spec_dir in SPECTROGRAM_DIRS
    ]
    effective_max = min(available_per_class)
    print(f"Images per class: {dict(zip(LANGUAGES, available_per_class))}")
    print(f"Using effective_max = {effective_max} (min across classes)")

    file_paths, labels = [], []
    for idx, (lang, spec_dir) in enumerate(zip(LANGUAGES, SPECTROGRAM_DIRS)):
        files = np.array([f for f in os.listdir(spec_dir) if f.lower().endswith('.png')])
        rng = np.random.default_rng(SPLIT_SEED)
        picks = rng.choice(files, size=min(effective_max, len(files)), replace=False)
        print(f"Sampled {len(picks)} images for {lang} (label={idx})")
        file_paths.extend(os.path.join(spec_dir, f) for f in picks)
        labels.extend([idx] * len(picks))

    paths = np.array(file_paths)
    y = np.array(labels)
    print(f"\nTotal: {len(paths)} images, labels={np.unique(y, return_counts=True)}")

    x_train, x_val, y_train, y_val = train_test_split(
        paths, y, stratify=y, test_size=0.20, random_state=SPLIT_SEED
    )
    print(f"Train: {len(x_train)} | Validation: {len(x_val)}")
    print(f"Train class distribution: {np.bincount(y_train)}")
    print(f"Val class distribution:   {np.bincount(y_val)}")

    for src_paths, target_root, split_name in [
        (x_train, TRAIN_DIR, 'train'),
        (x_val, VAL_DIR, 'validation'),
    ]:
        print(f"Saving {split_name} split to {target_root}")
        for i, (path, label) in enumerate(zip(src_paths, y_train if split_name == 'train' else y_val)):
            class_dir = os.path.join(target_root, str(label))
            os.makedirs(class_dir, exist_ok=True)
            img = resize_pil(path)
            img.save(os.path.join(class_dir, f'image_{i}.png'))
    print("Splits saved.")
    print(f"  Train: {len(x_train)} images")
    print(f"  Val:   {len(x_val)} images")

    metadata = {
        'languages': LANGUAGES,
        'effective_max': effective_max,
        'train_images': len(x_train),
        'val_images': len(x_val),
        'split_seed': SPLIT_SEED,
    }
    os.makedirs(SPLIT_BASE_DIR, exist_ok=True)
    metadata_path = os.path.join(SPLIT_BASE_DIR, 'metadata.json')
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"Metadata guardada en: {metadata_path}")


def main():
    parser = argparse.ArgumentParser(description='Crea espectrogramas y splits del dataset.')
    parser.add_argument('--solo-espectrogramas', action='store_true',
                        help='Solo genera los espectrogramas, no los splits.')
    parser.add_argument('--solo-splits', action='store_true',
                        help='Solo construye los splits desde los espectrogramas existentes.')
    parser.add_argument('--regenerar', action='store_true',
                        help='Regenera los espectrogramas aunque ya existan.')
    args = parser.parse_args()

    if args.solo_splits:
        build_splits()
        return
    generate_spectrograms(force=args.regenerar)
    if not args.solo_espectrogramas:
        build_splits()


if __name__ == '__main__':
    main()