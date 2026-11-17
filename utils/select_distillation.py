"""Pilot riproducibile: seleziona alpha e temperatura sul solo validation set."""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from data.dataset import load_data
from utils.evaluation import classification_metrics
from utils.models import ClassicalClassifier, QuantumClassifier
from utils.training import train_model


def main():
    """Confronta nove configurazioni KD per teacher su due inizializzazioni.

    La selezione massimizza l'accuracy media di validation; a parità minimizza
    la cross-entropy media. Non vengono lette o valutate immagini di test.

    Args:
        None: Usa i dati locali e la griglia dichiarata nel codice.

    Returns:
        None: Salva pilot_validation.json e selection.json in una nuova run
        sotto results/design, senza sovrascrivere i pilot precedenti.
    """
    root = Path(__file__).resolve().parents[1]
    run_directory = datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%S_%fZ')
    output = root / 'results' / 'design' / run_directory
    output.mkdir(parents=True, exist_ok=False)
    print('Risultati del pilot:', output)
    data, _ = load_data(root / 'data')
    train = data['split'] == 0
    validation = data['split'] == 1
    # Le righe x sono già le 64 ampiezze normalizzate, verificate nel notebook.
    train_inputs, train_labels = data['x'][train], data['y'][train]
    validation_inputs = data['x'][validation]
    validation_labels = data['y'][validation]
    alphas = [0.1, 0.25, 0.5]
    temperatures = [1.0, 2.0, 4.0]
    records = []

    for seed in [0, 1]:
        print('Pilot, seed:', seed, flush=True)
        teachers = {
            'C': ClassicalClassifier((32, 32), seed),
            'Q': QuantumClassifier(3, seed),
        }
        targets = {}
        for source, teacher in teachers.items():
            train_model(
                teacher, train_inputs, train_labels, validation_inputs, validation_labels,
                epochs=400 if source == 'Q' else 200,
                learning_rate=0.03 if source == 'Q' else 0.003,
            )
            targets[source] = teacher.forward(train_inputs).copy()
            print('Teacher', source, 'validation:', classification_metrics(
                validation_labels, teacher.forward(validation_inputs)), flush=True)

        baseline = QuantumClassifier(1, seed + 1000)
        train_model(baseline, train_inputs, train_labels, validation_inputs,
                    validation_labels, epochs=200, learning_rate=0.03)
        metrics = classification_metrics(validation_labels, baseline.forward(validation_inputs))
        records.append({'seed': seed, 'source': 'none', 'alpha': 0.0,
                        'temperature': 1.0, **metrics})
        print('Student senza KD:', metrics, flush=True)

        for source in ['C', 'Q']:
            for alpha in alphas:
                for temperature in temperatures:
                    student = QuantumClassifier(1, seed + 1000)
                    train_model(
                        student, train_inputs, train_labels, validation_inputs, validation_labels,
                        epochs=200, learning_rate=0.03, teacher_logits=targets[source],
                        alpha=alpha, temperature=temperature,
                    )
                    metrics = classification_metrics(
                        validation_labels, student.forward(validation_inputs))
                    records.append({'seed': seed, 'source': source, 'alpha': alpha,
                                    'temperature': temperature, **metrics})
                    (output / 'pilot_validation.json').write_text(json.dumps(records, indent=2))
                    print(source, alpha, temperature, metrics, flush=True)

    selected = {}
    for source in ['C', 'Q']:
        candidates = []
        for alpha in alphas:
            for temperature in temperatures:
                group = [row for row in records if row['source'] == source
                         and row['alpha'] == alpha and row['temperature'] == temperature]
                candidates.append({
                    'alpha': alpha, 'temperature': temperature,
                    'accuracy': float(np.mean([row['accuracy'] for row in group])),
                    'cross_entropy': float(np.mean([row['cross_entropy'] for row in group])),
                })
        selected[source] = min(candidates, key=lambda row: (-row['accuracy'], row['cross_entropy']))

    selection = {
        'pilot_seeds': [0, 1],
        'criterion': 'maximum mean validation accuracy; tie: minimum mean validation CE',
        'teacher_epochs': {'C': 200, 'Q': 400},
        'student_epochs': 200, 'student_lr': 0.03, 'selected': selected,
    }
    (output / 'selection.json').write_text(json.dumps(selection, indent=2))
    print('Configurazioni selezionate:', selected)


if __name__ == '__main__':
    main()
