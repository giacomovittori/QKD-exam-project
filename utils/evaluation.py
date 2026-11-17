"""Metriche di classificazione, confronti appaiati e figure per tipo di teacher."""

import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import softmax
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss

MODEL_GROUPS = {
    'Teacher classico': ['Teacher C', 'Student Q', 'C to Q'],
    'Teacher quantistico': ['Teacher Q', 'Student Q', 'Q to Q'],
}


def classification_metrics(labels, logits, teacher_logits=None):
    """Valuta predizioni finali con metriche discriminative e probabilistiche.

    Args:
        labels (np.ndarray): Etichette intere, forma (N,).
        logits (np.ndarray): Logits da valutare, forma (N, 4).
        teacher_logits (np.ndarray | None): Logits del teacher per l'agreement.

    Returns:
        dict: Accuracy, macro-F1, cross-entropy e Brier; include teacher_agreement
        solo se il teacher è disponibile. Brier somma sulle classi e media sui casi.
    """
    probabilities = softmax(logits, axis=1)
    prediction = probabilities.argmax(axis=1)
    metrics = {
        'accuracy': float(accuracy_score(labels, prediction)),
        'macro_f1': float(f1_score(labels, prediction, average='macro', zero_division=0)),
        'cross_entropy': float(log_loss(labels, probabilities, labels=np.arange(4))),
        'brier': float(np.mean(np.sum((probabilities - np.eye(4)[labels]) ** 2, axis=1))),
    }
    if teacher_logits is not None:
        metrics['teacher_agreement'] = float(np.mean(prediction == teacher_logits.argmax(1)))
    return metrics


def save_results(runs, test_labels, configuration, resources, output_directory):
    """Salva metriche, curve, predizioni e delta rispetto allo stesso student senza KD.

    Args:
        runs (list[dict]): Run con seed e dizionario fits; ogni fit contiene
            modello, history, test_logits, teacher (nome o None) e tempi.
        test_labels (np.ndarray): Etichette del test, mai usate dal training.
        configuration (dict): Impostazioni e protocollo dell'esperimento.
        resources (dict): Conteggi dei modelli e dei circuiti.
        output_directory (str | Path): Cartella esperimento; ogni chiamata crea una sottocartella run unica.

    Returns:
        tuple[list[dict], list[dict], list[dict]]: Metriche per seed, statistiche
        aggregate e differenze appaiate KD meno student senza distillazione.
    """
    if not runs or len({run['seed'] for run in runs}) != len(runs):
        raise ValueError('Fornire almeno un run e seed distinti.')
    run_directory = datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%S_%fZ')
    output = Path(output_directory) / run_directory
    output.mkdir(parents=True, exist_ok=False)
    rows, deltas, summary = [], [], []
    predictions, histories = {'test_labels': test_labels}, {}
    for run in runs:
        for name, fit in run['fits'].items():
            teacher_name = fit['teacher']
            teacher_fit = run['fits'][teacher_name] if teacher_name else None
            teacher_logits = teacher_fit['test_logits'] if teacher_fit else None
            metrics = classification_metrics(test_labels, fit['test_logits'], teacher_logits)
            row = {'seed': run['seed'], 'model': name, **metrics,
                   'train_accuracy': fit['history'][-1]['train_accuracy'],
                   'validation_accuracy': fit['history'][-1]['validation_accuracy'],
                   'train_ce': fit['history'][-1]['train_ce'],
                   'validation_ce': fit['history'][-1]['validation_ce'],
                   'epochs_completed': fit['epochs_completed'],
                   'parameters': sum(p.size for p in fit['model'].parameters),
                   'training_seconds': fit['training_seconds']}
            if teacher_fit:
                row['training_with_teacher_seconds'] = (
                    fit['training_seconds'] + teacher_fit['training_seconds'] + teacher_fit['target_seconds']
                )
            rows.append(row)
            key = f"seed{run['seed']}_{name}"
            predictions[key] = fit['test_logits']
            histories[key] = fit['history']
        seed_rows = {row['model']: row for row in rows if row['seed'] == run['seed']}
        for name in ['C to Q', 'Q to Q']:
            baseline = 'Student ' + name[-1]
            delta = {'seed': run['seed'], 'model': name, 'baseline': baseline}
            for metric in ['accuracy', 'macro_f1', 'cross_entropy', 'brier']:
                delta[metric + '_delta'] = seed_rows[name][metric] - seed_rows[baseline][metric]
            deltas.append(delta)

    for name in runs[0]['fits']:
        model_rows = [row for row in rows if row['model'] == name]
        row = {'model': name, 'n_seeds': len(model_rows), 'run_directory': run_directory}
        for metric in ['train_accuracy', 'validation_accuracy', 'train_ce', 'validation_ce', 'accuracy', 'macro_f1', 'cross_entropy', 'brier', 'training_seconds']:
            values = [item[metric] for item in model_rows]
            row[metric + '_mean'] = float(np.mean(values))
            row[metric + '_sd'] = float(np.std(values, ddof=1)) if len(values) > 1 else float('nan')
        summary.append(row)

    for filename, records in [('metrics.csv', rows), ('summary.csv', summary), ('paired_deltas.csv', deltas)]:
        with (output / filename).open('w', newline='', encoding='utf-8') as stream:
            fields = sorted(set().union(*(record.keys() for record in records)))
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
    for filename, content in [('config.json', configuration), ('resources.json', resources), ('histories.json', histories)]:
        (output / filename).write_text(json.dumps(content, indent=2), encoding='utf-8')
    np.savez_compressed(output / 'predictions.npz', **predictions)
    for run in runs:
        seed_output = output / f"seed_{run['seed']}"
        seed_output.mkdir()
        for filename, records in [
            ('metrics.csv', [r for r in rows if r['seed'] == run['seed']]),
            ('paired_deltas.csv', [r for r in deltas if r['seed'] == run['seed']]),
        ]:
            with (seed_output / filename).open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=sorted(set().union(*(r.keys() for r in records))))
                writer.writeheader()
                writer.writerows(records)
        seed_histories = {name: fit['history'] for name, fit in run['fits'].items()}
        (seed_output / 'histories.json').write_text(json.dumps(seed_histories, indent=2), encoding='utf-8')
        np.savez_compressed(seed_output / 'predictions.npz', test_labels=test_labels,
                            **{name: fit['test_logits'] for name, fit in run['fits'].items()})
    print('Risultati salvati in:', output.resolve())
    return rows, summary, deltas


def _save_figure(figure, path):
    """Salva, mostra e chiude una figura per evitare accumulo di memoria.

    Args:
        figure (matplotlib.figure.Figure): Figura completa.
        path (Path): Destinazione PNG.

    Returns:
        None: Scrive il PNG e mostra la figura nel notebook.
    """
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.show()
    plt.close(figure)


def plot_comparisons(runs, summary, test_labels, output_directory):
    """Mostra risultati individuali e aggregati per tutti i seed.

    Metriche aggregate: media e deviazione standard, senza punti individuali.
    Curve aggregate: traiettorie individuali, media e fascia di SD.
    Delta KD: media e SD delle differenze appaiate rispetto alla baseline.
    Con un solo seed, le barre e le fasce di SD sono omesse.

    Args:
        runs (list[dict]): Seed, modelli, history e logits di test.
        summary (list[dict]): Statistiche da save_results, con run_directory.
        test_labels (np.ndarray): Etichette di test condivise fra i seed.
        output_directory (str | Path): Cartella passata a save_results.

    Returns:
        None: Mostra e salva grafici aggregati, grafici per seed e CSV
        delle curve e delle matrici di confusione aggregate.

    Raises:
        ValueError: Se i run hanno modelli o griglie di epoche incompatibili.
    """
    output = Path(output_directory) / summary[0]["run_directory"]
    names = list(runs[0]["fits"])

    if any(list(run["fits"]) != names for run in runs):
        raise ValueError(
            "Ogni seed deve contenere gli stessi modelli nello stesso ordine."
        )

    for name in names:
        epochs = [
            row["epoch"]
            for row in runs[0]["fits"][name]["history"]
        ]
        if any(
            [row["epoch"] for row in run["fits"][name]["history"]] != epochs
            for run in runs
        ):
            raise ValueError(
                f"Griglie di epoche diverse fra seed per {name}."
            )

    number = len(runs)
    note = (
        "media ± SD fra seed"
        if number > 1
        else "un solo seed; SD non stimabile"
    )
    metrics = ["accuracy", "macro_f1", "cross_entropy", "brier"]
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, number))

    per_seed = []
    for run in runs:
        per_seed.append({
            name: classification_metrics(test_labels, fit["test_logits"])
            for name, fit in run["fits"].items()
        })

    # ------------------------------------------------------------
    # 1. Metriche test: aggregato senza pallini e singoli seed.
    # ------------------------------------------------------------
    for selected in [None, *range(number)]:
        destination = (
            output
            if selected is None
            else output / f"seed_{runs[selected]['seed']}"
        )
        destination.mkdir(parents=True, exist_ok=True)

        figure, axes = plt.subplots(2, 4, figsize=(16, 8))

        for group_index, (group, group_names) in enumerate(
            MODEL_GROUPS.items()
        ):
            for axis, metric in zip(axes[group_index], metrics):
                values = np.array([
                    [record[name][metric] for name in group_names]
                    for record in per_seed
                ])
                x = np.arange(len(group_names))

                if selected is None:
                    mean = values.mean(axis=0)

                    axis.bar(
                        x,
                        mean,
                        color="lightsteelblue",
                        label="Media",
                    )

                    if number > 1:
                        sd = values.std(axis=0, ddof=1)
                        axis.errorbar(
                            x,
                            mean,
                            yerr=sd,
                            fmt="none",
                            color="black",
                            capsize=4,
                            label="SD",
                        )
                else:
                    axis.bar(
                        x,
                        values[selected],
                        color=colors[selected],
                    )

                axis.set_xticks(
                    x, group_names, rotation=20, ha="right"
                )
                axis.set_title(group + "\n" + metric)

                if metric in ["accuracy", "macro_f1"]:
                    # Non tagliare eventuali barre di SD oltre [0, 1].
                    lower, upper = 0.0, 1.05
                    if selected is None and number > 1:
                        lower = min(lower, float(np.min(mean - sd)) - 0.02)
                        upper = max(upper, float(np.max(mean + sd)) + 0.02)
                    axis.set_ylim(lower, upper)

        if selected is None:
            axes[0, 0].legend(fontsize=8)

        title = (
            note
            if selected is None
            else f"Seed {runs[selected]['seed']}"
        )
        figure.suptitle("Metriche test — " + title)
        _save_figure(figure, destination / "metrics.png")

    # ------------------------------------------------------------
    # 2. Curve di training: aggregate e separate per ogni seed.
    # ------------------------------------------------------------
    curve_rows = []
    grid_rows = (len(names) + 2) // 3

    for metric, label, filename in [
        ("ce", "Cross-entropy", "learning_curves.png"),
        ("accuracy", "Accuracy", "accuracy_curves.png"),
    ]:
        for selected in [None, *range(number)]:
            destination = (
                output
                if selected is None
                else output / f"seed_{runs[selected]['seed']}"
            )

            figure, axes = plt.subplots(
                grid_rows,
                3,
                figsize=(14, 3.5 * grid_rows),
                squeeze=False,
            )

            for axis, name in zip(axes.flat, names):
                epochs = np.array([
                    row["epoch"]
                    for row in runs[0]["fits"][name]["history"]
                ])

                for split, color in [
                    ("train", "tab:blue"),
                    ("validation", "tab:orange"),
                ]:
                    values = np.array([
                        [
                            row[split + "_" + metric]
                            for row in run["fits"][name]["history"]
                        ]
                        for run in runs
                    ])

                    if selected is None:
                        # Traiettorie individuali sottili.
                        for values_seed in values:
                            axis.plot(
                                epochs,
                                values_seed,
                                color=color,
                                alpha=0.18,
                                linewidth=0.8,
                            )

                        mean = values.mean(axis=0)
                        sd = (
                            values.std(axis=0, ddof=1)
                            if number > 1
                            else np.full(len(epochs), np.nan)
                        )

                        axis.plot(
                            epochs,
                            mean,
                            color=color,
                            label=split + " media",
                            linewidth=2,
                        )

                        if number > 1:
                            axis.fill_between(
                                epochs,
                                mean - sd,
                                mean + sd,
                                color=color,
                                alpha=0.16,
                            )

                        for epoch, average, deviation in zip(
                            epochs, mean, sd
                        ):
                            curve_rows.append({
                                "model": name,
                                "split": split,
                                "metric": metric,
                                "epoch": int(epoch),
                                "mean": float(average),
                                "sd": float(deviation),
                                "n_seeds": number,
                            })
                    else:
                        axis.plot(
                            epochs,
                            values[selected],
                            color=color,
                            label=split,
                        )

                axis.set(
                    title=name,
                    xlabel="Epoca",
                    ylabel=label,
                    xlim=(0, max(1, epochs[-1])),
                )
                axis.legend(fontsize=8)

            for axis in list(axes.flat)[len(names):]:
                axis.axis("off")

            title = (
                note
                if selected is None
                else f"Seed {runs[selected]['seed']}"
            )
            figure.suptitle(label + " train/validation — " + title)
            _save_figure(figure, destination / filename)

    # ------------------------------------------------------------
    # 3. Matrici di confusione: media e singoli seed.
    # ------------------------------------------------------------
    confusion_rows = []
    maximum = max(np.bincount(test_labels, minlength=4))

    for selected in [None, *range(number)]:
        destination = (
            output
            if selected is None
            else output / f"seed_{runs[selected]['seed']}"
        )

        figure, axes = plt.subplots(
            grid_rows,
            3,
            figsize=(14, 3.8 * grid_rows),
            squeeze=False,
        )

        for axis, name in zip(axes.flat, names):
            matrices = np.array([
                confusion_matrix(
                    test_labels,
                    run["fits"][name]["test_logits"].argmax(axis=1),
                    labels=np.arange(4),
                )
                for run in runs
            ])

            matrix = (
                matrices.mean(axis=0)
                if selected is None
                else matrices[selected]
            )
            sd = (
                matrices.std(axis=0, ddof=1)
                if number > 1
                else np.full((4, 4), np.nan)
            )

            axis.imshow(
                matrix,
                cmap="Blues",
                vmin=0,
                vmax=maximum,
            )

            for actual in range(4):
                for predicted in range(4):
                    value = matrix[actual, predicted]
                    text = (
                        f"{value:.1f}"
                        if selected is None
                        else str(int(value))
                    )

                    axis.text(
                        predicted,
                        actual,
                        text,
                        ha="center",
                        va="center",
                        color=(
                            "white"
                            if value > maximum * 0.55
                            else "black"
                        ),
                    )

                    if selected is None:
                        confusion_rows.append({
                            "model": name,
                            "actual": actual,
                            "predicted": predicted,
                            "mean_count": float(value),
                            "sd_count": float(sd[actual, predicted]),
                            "n_seeds": number,
                        })

            axis.set(
                title=name,
                xlabel="Predetta",
                ylabel="Vera",
                xticks=range(4),
                yticks=range(4),
            )

        for axis in list(axes.flat)[len(names):]:
            axis.axis("off")

        title = (
            "conteggi medi fra seed sugli stessi esempi"
            if selected is None
            else f"Seed {runs[selected]['seed']}"
        )
        figure.suptitle("Matrici di confusione — " + title)
        _save_figure(figure, destination / "confusion_matrices.png")

    # ------------------------------------------------------------
    # 4. Effetto KD: media ± SD dei delta appaiati, senza pallini.
    # ------------------------------------------------------------
    figure, axes = plt.subplots(1, 4, figsize=(16, 4.5))

    for axis, metric in zip(axes, metrics):
        differences = np.array([
            [
                record["C to Q"][metric] - record["Student Q"][metric],
                record["Q to Q"][metric] - record["Student Q"][metric],
            ]
            for record in per_seed
        ])

        if metric in ["accuracy", "macro_f1"]:
            differences *= 100
            title = f"Δ {metric} (punti percentuali)"
            interpretation = "Positivo = miglioramento"
        else:
            title = f"Δ {metric}"
            interpretation = "Negativo = miglioramento"

        x = np.arange(2)
        mean_difference = differences.mean(axis=0)

        axis.bar(
            x,
            mean_difference,
            color="lightsteelblue",
            label="Media dei delta",
        )

        if number > 1:
            axis.errorbar(
                x,
                mean_difference,
                yerr=differences.std(axis=0, ddof=1),
                fmt="none",
                color="black",
                capsize=4,
                label="SD dei delta",
            )

        axis.axhline(0, color="gray", linewidth=1)
        axis.set_xticks(x, ["C to Q", "Q to Q"])
        axis.set_title(title)
        axis.set_xlabel(interpretation)

    axes[0].legend(fontsize=8)
    figure.suptitle(
        "Effetto della distillazione: KD − student senza KD — " + note
    )
    _save_figure(figure, output / "paired_deltas.png")

    # ------------------------------------------------------------
    # 5. Salvataggio delle statistiche delle curve e delle confusioni.
    # ------------------------------------------------------------
    for filename, records in [
        ("curves_summary.csv", curve_rows),
        ("confusion_summary.csv", confusion_rows),
    ]:
        with (output / filename).open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=list(records[0]),
            )
            writer.writeheader()
            writer.writerows(records)
