"""Controlli numerici del docente. Eseguire dalla radice: python -m utils.checks."""

import ast
import json
from pathlib import Path

import numpy as np
from qiskit.quantum_info import Statevector, SparsePauliOp

from data.dataset import load_data
from utils.models import ClassicalClassifier, QuantumClassifier, amplitude_encoding
from utils.training import distillation_loss, train_model


def check_project():
    """Verifica dati, encoding, gradienti e contratto del training a epoche fisse.

    Args:
        None: Usa i file del progetto e piccoli batch deterministici.

    Returns:
        None: Stampa l'esito dei controlli se non vengono sollevate eccezioni.

    Raises:
        AssertionError: Se dati, gradienti, notebook o training non sono coerenti.
    """
    root = Path(__file__).resolve().parents[1]
    data, metadata = load_data(root / 'data')
    assert metadata['split_counts'] == [576, 72, 72]
    assert np.allclose(data['x'] * data['pixel_norm'][:, None], data['images'].reshape(-1, 64))
    for label in range(4):
        fraction = np.array([np.sum((data['y'] == label) & (data['split'] == i)) for i in range(3)])
        assert np.max(np.abs(fraction - np.sum(data['y'] == label) * np.array([.8, .1, .1]))) <= 1
    for pixel in [0, 7, 8, 31, 63]:
        image = np.eye(64)[pixel]
        assert np.allclose(Statevector.from_instruction(amplitude_encoding(image)).data, image, atol=1e-10)

    random = np.random.default_rng(3)
    inputs = random.uniform(size=(3, 64))
    inputs /= np.linalg.norm(inputs, axis=1, keepdims=True)
    labels = np.array([0, 2, 3])
    teacher = random.normal(size=(3, 4))
    for model in [ClassicalClassifier((32, 32), 7), QuantumClassifier(1, 7)]:
        logits = model.forward(inputs)
        loss, logit_gradient = distillation_loss(logits, labels, teacher, .5, 2.)
        gradients = model.backward(inputs, logit_gradient)
        for parameter, gradient in zip(model.parameters, gradients):
            positions = sorted(set([0, parameter.size // 2, parameter.size - 1]))
            for flat_index in positions:
                index = np.unravel_index(flat_index, parameter.shape)
                original = parameter[index]
                parameter[index] = original + 1e-5
                plus = distillation_loss(model.forward(inputs), labels, teacher, .5, 2.)[0]
                parameter[index] = original - 1e-5
                minus = distillation_loss(model.forward(inputs), labels, teacher, .5, 2.)[0]
                parameter[index] = original
                assert np.isclose(gradient[index], (plus - minus) / 2e-5, atol=1e-7)

    quantum = QuantumClassifier(1, 0)
    circuit = amplitude_encoding(inputs[0]).compose(
        quantum.circuit.assign_parameters(dict(zip(quantum.angles, quantum.parameters[0])))
    )
    state = Statevector.from_instruction(circuit)
    expected = []
    for qubit in range(6):
        pauli = ['I'] * 6
        pauli[5 - qubit] = 'Z'
        expected.append(state.expectation_value(SparsePauliOp(''.join(pauli))).real)
    assert np.allclose(quantum.features(inputs)[0], expected)

    for constructor in [ClassicalClassifier, QuantumClassifier]:
        first = train_model(constructor(seed=4), inputs, labels, inputs, labels, epochs=3)
        second = train_model(constructor(seed=4), inputs, labels, inputs, labels, epochs=3,
                             teacher_logits=teacher, alpha=0.)
        assert first['epochs_completed'] == 3
        assert [row['epoch'] for row in first['history']] == [0, 1, 2, 3]
        assert np.allclose(first['model'].forward(inputs), second['model'].forward(inputs))
        final_loss = distillation_loss(first['model'].forward(inputs), labels)[0]
        assert np.isclose(final_loss, first['history'][-1]['train_ce'])

    for path in [*root.glob('utils/*.py'), *root.glob('data/*.py')]:
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                doc = ast.get_docstring(node)
                assert doc and 'Args:' in doc, (path, node.name)
                if isinstance(node, ast.FunctionDef):
                    assert 'Returns:' in doc, (path, node.name)
    for path in (root / 'notebooks').glob('*.ipynb'):
        notebook = json.loads(path.read_text())
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                ast.parse(''.join(cell['source']))
    print('PASS: split 80/10/10, full pixels, Qiskit encoding, C/Q gradients, fixed epochs/final weights, Google docstrings, notebook syntax.')


if __name__ == '__main__':
    check_project()
