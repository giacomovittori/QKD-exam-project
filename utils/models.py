"""Modelli leggibili con la stessa interfaccia: forward, backward, parameters.

I modelli restituiscono logits; softmax e loss sono calcolate durante il training.
La QNN usa Qiskit e gradienti parameter-shift in simulazione esatta.
"""

import platform

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Operator


def create_quantum_backend(device):
    """Seleziona CPU oppure verifica Aer GPU in Windows tramite WSL2.

    Il percorso CPU usa Qiskit Operator e NumPy senza dipendenze opzionali.
    GPU richiede un kernel Linux WSL2 e un'installazione Aer con CUDA.
    Non effettua fallback automatici e non installa pacchetti.

    Args:
        device (str): Esattamente 'cpu' oppure 'gpu'.

    Returns:
        AerSimulator | None: Backend GPU verificato, oppure None per CPU.

    Raises:
        ValueError: Se il dispositivo richiesto non è cpu o gpu.
        RuntimeError: Se piattaforma, pacchetti o GPU non sono disponibili.
    """
    if device not in ('cpu', 'gpu'):
        raise ValueError("qiskit_device deve essere 'cpu' oppure 'gpu'.")
    if device == 'cpu':
        return None
    release = platform.release().lower()
    if platform.system() != 'Linux' or 'microsoft' not in release or 'wsl2' not in release:
        raise RuntimeError(
            "GPU Qiskit: questo progetto supporta Windows tramite WSL2 con NVIDIA/CUDA. "
            "Avvia Jupyter nel Python di WSL2, oppure imposta qiskit_device='cpu'. "
            "macOS e Python Windows nativo devono usare 'cpu'."
        )
    try:
        from qiskit_aer import AerSimulator
        from qiskit_aer.library import SaveStatevector
    except (ImportError, OSError) as error:
        raise RuntimeError(
            'Aer GPU non disponibile. Nel terminale WSL2, con ambiente attivo, '
            'installa requirements-gpu-wsl.txt; consulta i requisiti CUDA nel README.'
        ) from error
    backend = AerSimulator(method='statevector', device='GPU', precision='double')
    if 'GPU' not in backend.available_devices():
        raise RuntimeError('Aer non rileva GPU: verificare pacchetto GPU, driver NVIDIA e CUDA in WSL2.')
    # Una prova reale rileva driver/runtime mancanti prima di iniziare il training.
    probe = QuantumCircuit(2)
    probe.h(0)
    probe.cx(0, 1)
    probe.append(SaveStatevector(2), range(2))
    try:
        result = backend.run(probe, shots=1).result()
    except Exception as error:
        raise RuntimeError('La prova Qiskit su GPU è fallita. Verificare driver e runtime CUDA in WSL2.') from error
    if not result.success or result.results[0].metadata.get('device') != 'GPU':
        raise RuntimeError('Aer non ha confermato l’esecuzione su GPU: ' + str(result.status))
    if not np.allclose(np.asarray(result.get_statevector()), [2 ** -0.5, 0, 0, 2 ** -0.5]):
        raise RuntimeError('La prova numerica Qiskit GPU ha restituito uno stato inatteso.')
    return backend


def amplitude_encoding(pixels):
    """Costruisce il circuito che carica tutti i 64 pixel nelle ampiezze di 6 qubit.

    L'ordine è per righe: il pixel (r, c) corrisponde all'ampiezza 8*r+c.
    Il circuito riceve vettori già normalizzati; non riduce il numero di pixel.

    Args:
        pixels (np.ndarray): Vettore reale di 64 pixel con norma L2 unitaria.

    Returns:
        QuantumCircuit: Circuito con un gate StatePreparation su sei qubit.

    Raises:
        ValueError: Se dimensione, valori o norma non sono validi.
    """
    pixels = np.asarray(pixels, dtype=float)
    if pixels.shape != (64,) or not np.isfinite(pixels).all():
        raise ValueError('Sono richiesti 64 pixel finiti.')
    if not np.isclose(np.linalg.norm(pixels), 1.0):
        raise ValueError('Normalizzare i pixel in norma L2 prima del caricamento.')
    circuit = QuantumCircuit(6)
    circuit.append(StatePreparation(pixels), range(6))
    return circuit


class ClassicalClassifier:
    """Percettrone multistrato con attivazioni tanh e output lineare.

    Nel progetto questa rete costituisce il teacher classico.
    La lista parameters è modificata in-place dal training.

    Args:
        hidden_sizes (tuple[int, ...]): Larghezze degli strati nascosti.
        seed (int): Seed dell'inizializzazione dei pesi.

    Attributes:
        sizes (tuple[int, ...]): Dimensioni di tutti gli strati, inclusi input/output.
        parameters (list[np.ndarray]): Pesi e bias alternati per ciascuno strato.
    """

    def __init__(self, hidden_sizes=(32, 32), seed=0):
        """Inizializza la rete 64 → hidden_sizes → 4.

        Args:
            hidden_sizes (tuple[int, ...]): Numero di neuroni per strato nascosto.
            seed (int): Seed per la distribuzione normale dei pesi.

        Returns:
            None: Inizializza i parametri dell'istanza.
        """
        self.sizes = (64, *hidden_sizes, 4)
        self.parameters = []
        random = np.random.default_rng(seed)
        for inputs, outputs in zip(self.sizes[:-1], self.sizes[1:]):
            self.parameters.extend([
                random.normal(0, 1 / np.sqrt(inputs), size=(inputs, outputs)),
                np.zeros(outputs),
            ])
        self.activations = []

    def forward(self, inputs):
        """Calcola i logits e memorizza le attivazioni per la backpropagation.

        Args:
            inputs (np.ndarray): Batch di immagini normalizzate, forma (N, 64).

        Returns:
            np.ndarray: Logits non normalizzati, forma (N, 4).
        """
        self.activations = [inputs]
        output = inputs
        for index in range(0, len(self.parameters), 2):
            weights, bias = self.parameters[index:index + 2]
            output = output @ weights + bias
            if index < len(self.parameters) - 2:
                output = np.tanh(output)
            self.activations.append(output)
        return output

    def backward(self, inputs, logit_gradient):
        """Propaga la derivata della loss dai logits a tutti i pesi.

        Chiamare dopo forward(inputs), prima di un altro forward. La derivata
        rispetto ai logits è già mediata sul batch dalla funzione di loss.

        Args:
            inputs (np.ndarray): Stesso batch passato al precedente forward.
            logit_gradient (np.ndarray): Derivata dL/dlogits, forma (N, 4).

        Returns:
            list[np.ndarray]: Gradienti nello stesso ordine di parameters.
        """
        gradients = [None] * len(self.parameters)
        delta = logit_gradient
        for layer in reversed(range(len(self.sizes) - 1)):
            weights = self.parameters[2 * layer]
            gradients[2 * layer] = self.activations[layer].T @ delta
            gradients[2 * layer + 1] = delta.sum(axis=0)
            if layer > 0:
                hidden = self.activations[layer]
                delta = (delta @ weights.T) * (1 - hidden ** 2)
        return gradients


class QuantumClassifier:
    """Classificatore ibrido: circuito di 6 qubit e testa lineare classica.

    Il circuito usa blocchi RZ, RY e CNOT. I sei valori medi Z formano le feature
    della testa 6 → 4. Il training memorizza una volta gli stati d'ingresso;
    ciò è un'ottimizzazione del simulatore, non un protocollo hardware.

    Args:
        layers (int): Numero di blocchi variationali, 1 per student o 3 per teacher.
        seed (int): Seed dell'inizializzazione.
        backend (AerSimulator | None): Backend verificato; None usa CPU.

    Attributes:
        circuit (QuantumCircuit): Ansatz parametrico, senza caricamento.
        parameters (list[np.ndarray]): Angoli, pesi e bias della testa classica.
        num_qubits (int): Numero di qubit, fissato a sei.
    """

    def __init__(self, layers=1, seed=0, backend=None):
        """Inizializza ansatz, osservabili Z e testa classica.

        Args:
            layers (int): Numero positivo di blocchi di rotazioni ed entanglement.
            seed (int): Seed per angoli e pesi iniziali.
            backend (AerSimulator | None): Simulatore Aer, oppure None per CPU.

        Returns:
            None: Inizializza circuito e parametri dell'istanza.

        Raises:
            ValueError: Se layers non è un intero positivo.
        """
        if not isinstance(layers, int) or layers < 1:
            raise ValueError('layers deve essere un intero positivo.')
        self.backend = backend
        self.num_qubits = 6
        self.layers = layers
        self.angles = list(ParameterVector('theta', 12 * layers))
        self.circuit = QuantumCircuit(6)
        for layer in range(layers):
            for qubit in range(6):
                self.circuit.rz(self.angles[12 * layer + 2 * qubit], qubit)
                self.circuit.ry(self.angles[12 * layer + 2 * qubit + 1], qubit)
            for qubit in range(5):
                self.circuit.cx(qubit, qubit + 1)
        random = np.random.default_rng(seed)
        self.parameters = [
            random.normal(0, 0.3, len(self.angles)),
            random.normal(0, 0.3, (6, 4)),
            np.zeros(4),
        ]
        # Qiskit orders basis states as |q5 ... q0>; bit j gives the Z_j eigenvalue.
        self.z_eigenvalues = np.array([
            [1 - 2 * ((basis >> qubit) & 1) for qubit in range(6)]
            for basis in range(64)
        ])
        self.last_features = None

    def features(self, states, angles=None):
        """Applica l'ansatz e misura i sei valori medi Z in simulazione esatta.

        Con Aer, l'evoluzione dello stato usa il backend selezionato. Le
        aspettazioni Z sono calcolate dagli stati restituiti, senza rumore
        di shot. Testa classica, loss e Adam rimangono su CPU.

        Args:
            states (np.ndarray): Batch di stati preparati, forma (N, 64).
            angles (np.ndarray | None): Angoli alternativi per parameter-shift.
                Se None, usa i parametri correnti.

        Returns:
            np.ndarray: Valori medi delle sei osservabili, forma (N, 6).
        """
        if angles is None:
            angles = self.parameters[0]
        bound = self.circuit.assign_parameters(dict(zip(self.angles, angles)))
        if self.backend is None:
            unitary = Operator(bound).data
            evolved = states @ unitary.T
        else:
            from qiskit_aer.library import SetStatevector, SaveStatevector

            circuits = []
            for state in states:
                circuit = QuantumCircuit(self.num_qubits)
                # Riutilizza lo stato già preparato, come nel percorso CPU.
                circuit.append(SetStatevector(state), range(self.num_qubits))
                circuit.compose(bound, inplace=True)
                circuit.append(SaveStatevector(self.num_qubits), range(self.num_qubits))
                circuits.append(circuit)
            result = self.backend.run(circuits, shots=1).result()
            if not result.success:
                raise RuntimeError('Simulazione Aer fallita: ' + str(result.status))
            evolved = np.asarray([result.get_statevector(index) for index in range(len(circuits))])
        return (np.abs(evolved) ** 2) @ self.z_eigenvalues

    def forward(self, inputs):
        """Trasforma stati di ingresso in logits tramite circuito e testa lineare.

        Args:
            inputs (np.ndarray): Stati normalizzati, forma (N, 64).

        Returns:
            np.ndarray: Logits delle quattro classi, forma (N, 4).
        """
        self.last_features = self.features(inputs)
        return self.last_features @ self.parameters[1] + self.parameters[2]

    def backward(self, inputs, logit_gradient):
        """Calcola gradienti della testa e del circuito tramite parameter-shift.

        Ogni angolo compare in una sola rotazione: la derivata di una feature è
        metà della differenza fra circuiti spostati di +pi/2 e -pi/2. La chain
        rule collega queste derivate alla loss. Chiamare subito dopo forward.

        Args:
            inputs (np.ndarray): Stati del precedente forward, forma (N, 64).
            logit_gradient (np.ndarray): Derivata dL/dlogits, forma (N, 4).

        Returns:
            list[np.ndarray]: Gradienti di angoli, pesi e bias della testa.
        """
        angles, weights, _ = self.parameters
        feature_gradient = logit_gradient @ weights.T
        angle_gradient = np.zeros_like(angles)
        for index in range(len(angles)):
            plus, minus = angles.copy(), angles.copy()
            plus[index] += np.pi / 2
            minus[index] -= np.pi / 2
            derivative = (self.features(inputs, plus) - self.features(inputs, minus)) / 2
            angle_gradient[index] = np.sum(feature_gradient * derivative)
        return [angle_gradient, self.last_features.T @ logit_gradient, logit_gradient.sum(axis=0)]

    def resources(self, example):
        """Conta risorse del caricamento, dell'ansatz e del circuito completo.

        La sintesi usa la stessa base u/cx e nessun routing verso un dispositivo.
        I conteggi di caricamento riguardano l'esempio fornito, non il dataset.

        Args:
            example (np.ndarray): Un'immagine normalizzata, forma (64,).

        Returns:
            dict: Qubit, parametri, profondità e gate CX per le tre componenti.
        """
        encoding = amplitude_encoding(example)
        result = {'qubits': 6, 'parameters': sum(p.size for p in self.parameters)}
        for name, circuit in [('encoding', encoding), ('ansatz', self.circuit),
                              ('full', encoding.compose(self.circuit))]:
            compiled = transpile(circuit, basis_gates=['u', 'cx'], optimization_level=1, seed_transpiler=0)
            result[name + '_depth'] = compiled.depth()
            result[name + '_cx'] = int(compiled.count_ops().get('cx', 0))
        return result
