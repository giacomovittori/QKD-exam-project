# Risultati degli esperimenti

Questa cartella non contiene risultati preesistenti. Non è richiesta alcuna esecuzione del docente per usare il progetto.

La cella finale di valutazione crea automaticamente `CONFIG["output_directory"]/run_<timestamp UTC>/`. Ogni chiamata a save_results crea una nuova cartella, anche quando la configurazione ha lo stesso nome: le esecuzioni precedenti sono conservate. I risultati si salvano quando si esegue la valutazione, non come checkpoint durante ogni epoca. Configurazioni interrotte prima del salvataggio restano soltanto in memoria.

## File aggregati della singola esecuzione

| File | Contenuto |
|---|---|
| config.json | Configurazione effettiva dopo NEW_DISTILLATION, seed e dispositivo |
| resources.json | Parametri e costi dei circuiti |
| metrics.csv | Metriche di ogni modello e seed, train/validation/test e tempi |
| summary.csv | Media e SD campionaria, numero di seed e cartella run |
| paired_deltas.csv | KD meno baseline dello stesso seed |
| histories.json, predictions.npz | Curve complete e logits finali con etichette test |
| metrics.png | Punti di ciascun seed e barre media ± SD, separati per teacher |
| learning_curves.png, accuracy_curves.png | Curve individuali, media e fascia ± SD per epoca |
| confusion_matrices.png | Conteggi medi fra seed sugli stessi esempi test |
| paired_deltas.png | Delta appaiati individuali e relativa media ± SD |
| curves_summary.csv | Media/SD per epoca, modello e partizione |
| confusion_summary.csv | Media/SD del conteggio per cella delle confusioni |

## Cartelle seed_N

Ogni seed ha metrics.csv, paired_deltas.csv, histories.json, predictions.npz e quattro grafici: metriche, curve CE, curve accuracy e confusioni. Questi file descrivono il singolo seed e non riportano barre di errore fra inizializzazioni.

La SD usa n−1; con un solo seed è NaN nei CSV e non viene disegnata. Non è un intervallo di confidenza né incertezza su nuovi dati. La matrice media non moltiplica il numero di esempi test. Accuracy e F1 nei CSV sono frazioni; il grafico dei delta le esprime in punti percentuali. Nei grafici CE/Brier, valori più bassi sono migliori.

Il nome della cartella esperimento è descrittivo: config.json è la fonte autorevole per α, T e gli altri valori realmente usati. I titoli e le figure generati dai moduli aggiornati includono tutti i seed, anche se il testo originale del notebook menziona il primo seed.
