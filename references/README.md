# Riferimenti bibliografici

La bibliografia comprende i fondamenti della knowledge distillation, i principali lavori pertinenti al trasferimento classico–quantistico e alcune estensioni. Il progetto costituisce un adattamento didattico su Digits: non riproduce integralmente gli esperimenti di uno specifico articolo.
Basta cercare questi articoli su google scholar per trovarli. 
## Letture principali

**[1] G. Hinton, O. Vinyals, J. Dean.** “Distilling the Knowledge in a Neural Network.” 2015. [arXiv:1503.02531](https://arxiv.org/abs/1503.02531).

Introduce il trasferimento tramite distribuzioni di probabilità e temperatura. È il riferimento per la loss che combina supervisione sulle etichette e imitazione del teacher.

**[2] S. Piperno, G. Vittori, D. Windridge, A. Rosato, M. Panella.** “Classical to Quantum Knowledge Distillation: a Study on the Impact of Hybridization.” *International Joint Conference on Neural Networks (IJCNN)*, 2025, pp. 1–8. [DOI:10.1109/IJCNN64981.2025.11227730](https://doi.org/10.1109/IJCNN64981.2025.11227730). [Manoscritto](https://repository.mdx.ac.uk/item/27899w).

Riferimento diretto per il trasferimento da teacher classici a modelli quantistici e per il ruolo delle componenti classiche nelle architetture ibride. Nel progetto, la lettura del circuito è seguita da una testa lineare classica, la cui capacità e il cui costo devono essere inclusi nel confronto.

**[3] Al-Sulaiti, Aldana, et al.** "Quantum Knowledge Distillation: State-of-the-art, Applications and Open Problems." arXiv preprint arXiv:2611.08461 (2026). Una review sull'argomento che potrebbe servire come base di partenza per inserirsi nella ricerca sull'argomento.

**[4] S. Piperno, D. Windridge, G. Vittori, A. Rosato, M. Panella.** “Knowledge Distillation in the QAOA Setting for Advantage on Quantum Hardware.” *IEEE International Symposium on Circuits and Systems (ISCAS)*, 2026, pp. 4854–4858. [DOI:10.1109/ISCAS66217.2026.11562409](https://doi.org/10.1109/ISCAS66217.2026.11562409). [Scheda istituzionale](https://repository.mdx.ac.uk/item/368q6y).

Estende la distillazione al trasferimento da Multi-angle QAOA a uno student QAOA standard, con schemi basati su conteggi e loss MSE/Huber.


## Documentazione tecnica

- [Qiskit — StatePreparation](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.StatePreparation): preparazione degli stati a partire dalle ampiezze.
- [Qiskit — Statevector](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.quantum_info.Statevector): evoluzione e valori medi in simulazione esatta.
- [scikit-learn — Digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html): dataset, formato e attribuzione.


### Gradienti del circuito e ottimizzazione

La [documentazione Qiskit Algorithms sui gradienti](https://qiskit-community.github.io/qiskit-algorithms/tutorials/12_gradients_framework.html) distingue parameter-shift e metodi reverse per simulazione classica. Nel progetto la regola parameter-shift è implementata esplicitamente per RY/RZ; non viene aggiunta una dipendenza da qiskit-algorithms. L'ottimizzatore Adam resta classico, indipendentemente dal metodo usato per calcolare le derivate.

Schuld, M., Bergholm, V., Gogolin, C., Izaac, J., Killoran, N. (2019). *Evaluating analytic gradients on quantum hardware*. Physical Review A, 99, 032331. [Preprint](https://arxiv.org/abs/1811.11184). Riferimento per il calcolo analitico delle derivate nei circuiti parametrizzati e la loro combinazione con l'elaborazione classica.
