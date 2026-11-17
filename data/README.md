# Dataset e preparazione

## Provenienza

Il progetto utilizza **Digits**, distribuito con scikit-learn e derivato da Optical Recognition of Handwritten Digits. Le immagini sono di dimensione 8×8, con intensità dei pixel comprese tra 0 e 16. 

- [Documentazione scikit-learn e attribuzione](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)
- [Dataset originale UCI](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits)

Il caricamento originale avviene con `sklearn.datasets.load_digits()`, senza accesso alla rete dopo l'installazione di scikit-learn. Si selezionano le cifre 0, 1, 2 e 3, per un totale di 720 immagini.

## Split e rappresentazione

La separazione stratificata è 80/10/10: **576 train, 72 validation, 72 test**. Un primo split con seed 17 separa l'80% dal restante 20%; un secondo split con seed 18 divide quest'ultimo a metà. Le proporzioni per classe possono differire di un'unità per arrotondamento.

Ogni immagine viene appiattita per righe e divisa per la propria norma L2. Tutti i 64 pixel sono conservati; non si applicano PCA, ritagli o riduzioni di risoluzione. Questa normalizzazione non apprende parametri dal dataset, ma elimina il fattore di luminosità globale. Il risultato è fornito sia ai modelli classici sia alla preparazione dello stato quantistico di sei qubit.

## File

| File | Contenuto |
|---|---|
| `dataset.py` | `prepare_data()` per rigenerare i dati; `load_data()` per caricarli e verificarli |
| `digits4.npz` | Input, immagini originali, etichette e identificativi degli split |
| `metadata.json` | Provenienza, proporzioni e conteggi degli split, descrizione della trasformazione e checksum |

| Array NPZ | Forma | Significato |
|---|---|---|
| `x` | 720×64 | Pixel normalizzati, input comune a tutte le architetture |
| `images` | 720×8×8 | Immagini originali per esplorazione e verifica |
| `y` | 720 | Etichette da 0 a 3 |
| `split` | 720 | 0=train, 1=validation, 2=test |
| `source_id` | 720 | Indice nel dataset originale, escluso dagli input |
| `pixel_norm` | 720 | Norma originale, conservata solo per verifica e non fornita ai modelli |

Dalla radice del progetto, `python -m data.dataset` rigenera i file dati; non modifica i notebook. Lo studente può usare direttamente i dati forniti. `load_data()` verifica checksum, forma degli input, norma unitaria, unicità degli identificativi e conteggi degli split.
