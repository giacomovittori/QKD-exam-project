# Quantum Knowledge Distillation

Progetto Qiskit sulla distillazione da teacher classico o quantistico verso uno student quantistico più piccolo. Il confronto include cinque condizioni: Teacher C, Teacher Q, Student Q senza KD, C→Q e Q→Q.

## Struttura

| Cartella | Contenuto |
|---|---|
| data/ | Immagini, metadati e codice per prepararle e caricarle |
| utils/ | Modelli, loss di riferimento, Adam, metriche e grafici documentati |
| notebooks/ | project.ipynb, percorso dello studente |
| results/ | Inizialmente solo documentazione; risultati creati dalle proprie esecuzioni |
| references/ | Bibliografia commentata |

Il pacchetto studente è autonomo: include dataset, codice e notebook da completare. Non contiene notebook soluzione, guida docente, risultati precedenti o ambiente virtuale. Il pacchetto docente aggiunge project_solution.ipynb, GUIDA_DOCENTE.md e controlli numerici, senza risultati precompilati.

## Installazione e avvio

**uv** è uno strumento per gestire Python, gli ambienti virtuali e le librerie di un progetto. 

### 1. Installare uv (una sola volta)

**macOS/Linux — Terminale:**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows — PowerShell:**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Questi comandi scaricano ed eseguono l'installer ufficiale di uv. Dopo l'installazione, chiudi e riapri il terminale, poi verifica:

```text
uv --version
```

Se viene visualizzato un numero di versione, puoi continuare. Se `uv` non viene trovato, segui le indicazioni sul PATH mostrate dall'installer. Riferimento: [istruzioni ufficiali di installazione](https://docs.astral.sh/uv/getting-started/installation/).

### 2. Aprire la cartella del progetto

Nel terminale entra nella cartella estratta `QKD-01_Qiskit`, quella che contiene `requirements.txt` e le cartelle `data`, `utils` e `notebooks`. Puoi usare `cd`, sostituendo il percorso di esempio con quello effettivo sul tuo computer e mantenendo le virgolette se contiene spazi.

**macOS/Linux:**

```bash
cd "/percorso/della/cartella/QKD-01_Qiskit"
```

**Windows — PowerShell:**

```powershell
cd "C:\percorso\della\cartella\QKD-01_Qiskit"
```

### 3. Creare e attivare l'ambiente, poi installare i requirements

Dalla cartella del progetto, esegui i comandi per il tuo sistema.

**macOS/Linux:**

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

**Windows — PowerShell:**

```powershell
uv venv --python 3.11 .venv
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

`uv venv` crea automaticamente la cartella `.venv` e scarica Python 3.11 se necessario. L'ambiente non è incluso nel materiale e non viene creato semplicemente aprendo il progetto: ogni studente lo crea sul proprio computer con questo comando. L'attivazione fa usare al terminale il Python dell'ambiente; `uv pip install` vi installa le librerie del progetto.

Se PowerShell blocca lo script di attivazione, esegui `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` e ripeti il comando di attivazione. La modifica vale soltanto per quella sessione.

Verifica che il Python selezionato sia quello dentro `.venv`:

```bash
python -c "import sys; print(sys.executable)"
```

### 4. Associare l'ambiente al progetto nell'editor

L'attivazione nel terminale e la scelta dell'interprete nell'editor sono due impostazioni distinte. Seleziona l'ambiente appena creato, senza crearne un secondo.

- **PyCharm:** apri la cartella del progetto; nelle impostazioni cerca **Python Interpreter**, aggiungi/seleziona un interprete locale esistente e indica `.venv/bin/python` (macOS/Linux) oppure `.venv\Scripts\python.exe` (Windows). Nel notebook verifica che il kernel usi lo stesso ambiente.
- **Visual Studio Code (VS Code):** apri la cartella e installa le estensioni Microsoft **Python** e **Jupyter**. Dalla palette comandi scegli **Python: Select Interpreter** e seleziona `.venv`. Apri `notebooks/project.ipynb` e, in alto a destra, usa **Select Kernel → Python Environments** per scegliere lo stesso ambiente.

### 5. Eseguire il notebook

Apri `notebooks/project.ipynb` nell'editor configurato. In alternativa, con l'ambiente attivo, avvia JupyterLab nel browser:

```bash
python -m jupyterlab notebooks/project.ipynb
```

Esegui le celle in ordine e completa i TODO prima del training. Dopo modifiche al codice o alla configurazione, riavvia il kernel e riesegui le celle dall'inizio.

**Agli avvii successivi:** riapri il progetto nell'editor e seleziona il suo kernel; se lavori dal terminale, entra nella cartella e riattiva l'ambiente con `source .venv/bin/activate` (macOS/Linux) o `.\.venv\Scripts\Activate.ps1` (Windows). Non ripetere creazione e installazione, salvo aggiornamenti ai requirements. Per uscire dall'ambiente nel terminale usa `deactivate`.

Dopo l'installazione, dati e codice funzionano offline. Non serve account IBM, GPU o accesso a un computer quantistico.

## Percorso di lavoro

1. Configura ambiente e kernel e apri notebooks/project.ipynb.
2. Esplora i dati e studia encoding, architetture e previsioni eseguendo le celle.
3. Completa la funzione student_loss; la cella seguente verifica loss e derivate.
4. Esegui il training dei teacher.
5. Nella cella NEW_DISTILLATION sostituisci i quattro `...` con α e temperatura scelti fra i candidati per C e Q. Nota: La diagnostica propone valori ma non garantisce che siano ottimali. 
6. Addestra gli student e valuta le cinque condizioni. I moduli salvano automaticamente risultati individuali e aggregati in una nuova sottocartella run dell'esperimento.
7. Prepara la presentazione seguendo la traccia finale. Il bonus senza testa classica è facoltativo e non necessario per il massimo voto.


## Rigenerazione dei dati

Il dataset è già incluso. Dalla radice con ambiente attivo, `python -m data.dataset` rigenera dati e metadati a partire da sklearn.datasets.load_digits, incluso nell'installazione di scikit-learn. Non richiede i file del docente e non esegue il training.

## OPZIONALE: Scelta CPU / GPU per Qiskit

All'inizio di `project.ipynb` e `project_solution.ipynb`, nella cella CONFIG:

```python
'qiskit_device': 'cpu',  # Cambiare in 'gpu' per Windows tramite WSL2 + NVIDIA/CUDA.
```

| Valore | Ambiente | Esecuzione |
|---|---|---|
| `cpu` | macOS o Windows | Percorso Qiskit Operator + NumPy già usato dal progetto |
| `gpu` | Windows con kernel Python in WSL2, GPU NVIDIA e CUDA compatibile | Qiskit Aer statevector su GPU, per teacher e student quantistici |

Su macOS e nel Python Windows nativo usare `cpu`. Il percorso GPU è limitato a Windows tramite WSL2; non è un backend Metal/MPS. Non avviene un fallback automatico: se scegli GPU e i requisiti mancano, il notebook si interrompe con un messaggio. Il controllo iniziale verifica i dispositivi di Aer ed esegue un piccolo circuito, controllandone stato finale e metadati GPU.

La scelta vale anche per le valutazioni parameter-shift. Il teacher classico, la testa lineare delle QNN, la loss, Adam e il calcolo delle osservabili dagli stati restituiti restano CPU. Le celle illustrative con Statevector e la preparazione iniziale restano CPU. Entrambi i percorsi calcolano aspettazioni esatte, senza campionamento delle misure. Su GPU gli stati già preparati vengono inseriti nel simulatore con SetStatevector: è il corrispettivo del riutilizzo in memoria nel percorso CPU, non una nuova codifica e non un caricamento su hardware quantistico.

### Preparazione opzionale su Windows / WSL2

1. Predisporre WSL2 con una distribuzione Linux supportata, driver NVIDIA aggiornato **sul sistema Windows** e runtime CUDA 12 compatibile con Aer. Seguire la [guida Microsoft CUDA in WSL2](https://learn.microsoft.com/it-it/windows/ai/directml/gpu-cuda-in-wsl) e la [guida NVIDIA](https://docs.nvidia.com/cuda/wsl-user-guide/). Non installare un driver NVIDIA Linux separato dentro WSL2.
2. Aprire il terminale della distribuzione WSL2 e verificare `nvidia-smi`. Installare uv con il comando Linux riportato sopra, se non è già disponibile dentro WSL.
3. Entrare nella cartella del progetto **dal terminale WSL2** e creare un ambiente Linux separato. Non riutilizzare `.venv` creato su Windows o Mac:

```bash
uv venv --python 3.11 .venv-wsl
source .venv-wsl/bin/activate
uv pip install -r requirements-gpu-wsl.txt
python -m jupyterlab notebooks/project.ipynb
```

Il file opzionale include i requirements comuni e `qiskit-aer-gpu==0.18.2` per CUDA 12. Non installarlo su Mac o nel PowerShell Windows nativo. Per altri runtime CUDA occorre verificare i pacchetti indicati dalla [documentazione Aer](https://github.com/Qiskit/qiskit-aer/blob/main/README.md); questo progetto documenta soltanto il percorso CUDA 12.

Aprire l'indirizzo Jupyter mostrato nel terminale; il kernel deve appartenere all'ambiente WSL. In VS Code aprire il progetto tramite l'estensione WSL e selezionare il kernel di `.venv-wsl`. Impostare `qiskit_device` a `gpu` ed eseguire il notebook dall'inizio. Per tornare alla CPU basta scegliere `cpu` e riavviare l'esecuzione.

Per sei qubit la GPU può essere più lenta della CPU per il costo di invio e restituzione dei circuiti: il selettore offre la possibilità, non una garanzia di accelerazione. Salvare i confronti CPU/GPU in cartelle diverse; `config.json` registra il dispositivo richiesto.

Il percorso CPU e i controlli di selezione sono verificati su Mac. Non è disponibile qui una GPU NVIDIA/WSL2: il training GPU richiede quindi una verifica sul computer Windows destinatario; non viene presentato come collaudato su quell'hardware.
