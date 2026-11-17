"""Dataset Digits 0–3: split stratificato 80/10/10 e normalizzazione L2."""

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

DATA_DIRECTORY = Path(__file__).resolve().parent


def prepare_data(directory=DATA_DIRECTORY):
    """Prepara e salva i 64 pixel di ciascuna immagine, senza riduzione dimensionale.

    I dati originali sono inclusi in scikit-learn. La normalizzazione è per
    immagine e non apprende parametri dai dati. Gli split sono stratificati.
    La funzione sovrascrive soltanto digits4.npz e metadata.json.

    Args:
        directory (str | Path): Cartella in cui salvare dati e metadati.

    Returns:
        dict: Metadati con dimensioni, split, provenienza e checksum SHA-256.

    Raises:
        ValueError: Se una immagine ha norma nulla.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    original = load_digits()
    source_ids = np.flatnonzero(original.target < 4)
    labels = original.target[source_ids]
    pixels = original.data[source_ids].astype(np.float64)
    norms = np.linalg.norm(pixels, axis=1)
    if np.any(norms == 0):
        raise ValueError('Amplitude encoding non definito per immagini a norma zero.')

    indices = np.arange(len(labels))
    train, remaining = train_test_split(
        indices, test_size=0.20, random_state=17, stratify=labels
    )
    validation, test = train_test_split(
        remaining, test_size=0.50, random_state=18, stratify=labels[remaining]
    )
    split = np.empty(len(labels), dtype=np.int64)
    split[train], split[validation], split[test] = 0, 1, 2
    path = directory / 'digits4.npz'
    np.savez_compressed(
        path, x=pixels / norms[:, None], y=labels, split=split,
        images=original.images[source_ids], source_id=source_ids, pixel_norm=norms
    )
    metadata = {
        'dataset': 'scikit-learn Digits, cifre 0/1/2/3',
        'source': 'https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html',
        'input_features': 64, 'image_shape': [8, 8], 'qubits': 6,
        'split_fractions': [0.8, 0.1, 0.1],
        'split_counts': np.bincount(split).tolist(), 'split_seeds': [17, 18],
        'class_counts_by_split': [np.bincount(labels[split == i], minlength=4).tolist() for i in range(3)],
        'preprocessing': 'Tutti i 64 pixel per righe, divisi per la norma L2 della singola immagine. Nessuna PCA.',
        'normalization_note': 'Il fattore di luminosita globale viene rimosso per tutte le architetture; pixel_norm non e un input.',
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    (directory / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return metadata


def load_data(directory=DATA_DIRECTORY):
    """Carica e verifica dati locali già preparati.

    Args:
        directory (str | Path): Cartella contenente digits4.npz e metadata.json.

    Returns:
        tuple[dict, dict]: Array del dataset e metadati. split vale 0 per train,
        1 per validation e 2 per test; x ha forma (720, 64).

    Raises:
        ValueError: Se checksum, normalizzazione, indici o dimensioni non coincidono.
        FileNotFoundError: Se i file non sono presenti.
    """
    directory = Path(directory)
    metadata = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
    path = directory / 'digits4.npz'
    if hashlib.sha256(path.read_bytes()).hexdigest() != metadata['sha256']:
        raise ValueError('Checksum del dataset non corrispondente ai metadati.')
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    if data['x'].shape != (len(data['y']), 64) or not np.isfinite(data['x']).all():
        raise ValueError('Input non valido: attesi tutti i 64 pixel finiti per immagine.')
    if not np.allclose(np.linalg.norm(data['x'], axis=1), 1):
        raise ValueError('Le ampiezze devono avere norma L2 unitaria.')
    if len(np.unique(data['source_id'])) != len(data['y']):
        raise ValueError('Sono presenti esempi duplicati.')
    if not np.array_equal(np.bincount(data['split']), metadata['split_counts']):
        raise ValueError('Split non coerenti con i metadati.')
    return data, metadata


if __name__ == '__main__':
    print(json.dumps(prepare_data(), indent=2))
