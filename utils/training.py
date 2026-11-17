"""Loss supervisionata/distillata e un unico ciclo Adam per tutti i modelli."""

import time
import numpy as np
from scipy.special import softmax, log_softmax
from threadpoolctl import threadpool_limits


def distillation_loss(logits, labels, teacher_logits=None, alpha=0.0, temperature=2.0):
    """Calcola cross-entropy/KD e la derivata rispetto ai logits dello student.

    Usa (1-alpha)*CE + alpha*T²*KL(teacher || student), mediata sugli esempi.
    Senza teacher, alpha viene ignorato e la loss è la sola cross-entropy.

    Args:
        logits (np.ndarray): Logits student, forma (N, C).
        labels (np.ndarray): Etichette intere, forma (N,).
        teacher_logits (np.ndarray | None): Logits congelati del teacher, (N, C).
        alpha (float): Peso della distillazione, compreso fra 0 e 1.
        temperature (float): Temperatura strettamente positiva.

    Returns:
        tuple[float, np.ndarray]: Loss scalare e derivata dL/dlogits, forma (N, C).

    Raises:
        ValueError: Se alpha o temperature non sono validi.
    """
    if not 0 <= alpha <= 1 or temperature <= 0:
        raise ValueError('Richiesti alpha in [0, 1] e temperatura positiva.')
    hard_loss = -log_softmax(logits, axis=1)[np.arange(len(labels)), labels].mean()
    hard_gradient = softmax(logits, axis=1)
    hard_gradient[np.arange(len(labels)), labels] -= 1
    if teacher_logits is None:
        return float(hard_loss), hard_gradient / len(labels)

    teacher_probability = softmax(teacher_logits / temperature, axis=1)
    student_probability = softmax(logits / temperature, axis=1)
    kl = np.mean(np.sum(teacher_probability * (
        log_softmax(teacher_logits / temperature, axis=1)
        - log_softmax(logits / temperature, axis=1)), axis=1))
    loss = (1 - alpha) * hard_loss + alpha * temperature ** 2 * kl
    gradient = ((1 - alpha) * hard_gradient
                + alpha * temperature * (student_probability - teacher_probability)) / len(labels)
    return float(loss), gradient


@threadpool_limits.wrap(limits=1)
def train_model(model, train_inputs, train_labels, validation_inputs, validation_labels,
                epochs=200, learning_rate=0.03, teacher_logits=None,
                alpha=0.5, temperature=2.0, loss_function=distillation_loss):
    """Addestra un modello per tutte le epoche e restituisce i pesi dell'ultima.

    Non applica early stopping, selezione del checkpoint o riduzione del learning
    rate. Validation è monitorata ma non modifica i pesi né il numero di epoche.
    Adam usa il batch completo, beta1=0.9, beta2=0.999 ed epsilon=1e-8.
    Il modello ricevuto viene modificato in-place. Nessun accesso al test.

    Args:
        model (ClassicalClassifier | QuantumClassifier): Modello inizializzato.
        train_inputs (np.ndarray): Pixel/stati di training, forma (N, 64).
        train_labels (np.ndarray): Etichette di training, forma (N,).
        validation_inputs (np.ndarray): Input validation, forma (M, 64).
        validation_labels (np.ndarray): Etichette validation, forma (M,).
        epochs (int): Numero fisso di epoche da eseguire, maggiore di zero.
        learning_rate (float): Learning rate Adam, maggiore di zero.
        teacher_logits (np.ndarray | None): Target congelati per il solo train.
        alpha (float): Peso della KD, ignorato se teacher_logits è None.
        temperature (float): Temperatura della KD.
        loss_function (callable): Funzione che restituisce loss e dL/dlogits.

    Returns:
        dict: Modello finale, history (epoche 0..epochs), epochs_completed e
        training_seconds. Le curve CE sono confrontabili fra tutte le condizioni.

    Raises:
        ValueError: Se budget o learning rate sono invalidi.
        FloatingPointError: Se loss o gradienti non sono finiti.
    """
    if not isinstance(epochs, int) or epochs < 1 or learning_rate <= 0:
        raise ValueError('Epoche intere positive e learning rate positivo richiesti.')
    first_moment = [np.zeros_like(p) for p in model.parameters]
    second_moment = [np.zeros_like(p) for p in model.parameters]
    history = []
    started = time.perf_counter()

    for epoch in range(epochs + 1):
        # Record the untrained model at epoch 0 and the post-update model thereafter.
        train_logits = model.forward(train_inputs)
        objective, logit_gradient = loss_function(
            train_logits, train_labels, teacher_logits, alpha, temperature
        )
        train_ce = distillation_loss(train_logits, train_labels)[0]
        # backward must use the cached activations of this training forward.
        gradients = model.backward(train_inputs, logit_gradient) if epoch < epochs else None
        validation_logits = model.forward(validation_inputs)
        validation_ce = distillation_loss(validation_logits, validation_labels)[0]
        history.append({
            'epoch': epoch, 'objective': objective, 'train_ce': train_ce,
            'validation_ce': validation_ce,
            'train_accuracy': float(np.mean(train_logits.argmax(1) == train_labels)),
            'validation_accuracy': float(np.mean(validation_logits.argmax(1) == validation_labels)),
        })
        if not np.isfinite(objective) or not np.isfinite(validation_ce):
            raise FloatingPointError('Loss non finita durante il training.')
        if epoch == epochs:
            break
        step = epoch + 1
        for index, (parameter, gradient) in enumerate(zip(model.parameters, gradients)):
            if not np.isfinite(gradient).all():
                raise FloatingPointError('Gradiente non finito durante il training.')
            first_moment[index] = 0.9 * first_moment[index] + 0.1 * gradient
            second_moment[index] = 0.999 * second_moment[index] + 0.001 * gradient ** 2
            corrected_mean = first_moment[index] / (1 - 0.9 ** step)
            corrected_variance = second_moment[index] / (1 - 0.999 ** step)
            parameter -= learning_rate * corrected_mean / (np.sqrt(corrected_variance) + 1e-8)

    return {'model': model, 'history': history, 'epochs_completed': epochs,
            'training_seconds': time.perf_counter() - started}
