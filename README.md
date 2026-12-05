# Classification de genres bactériens par FCGR et CNN

Auteurs : Lisa Marlée et Hugo Humbert

Mini-projet du cours *IA & ML for Image and Video Processing* (diplôme ARIA, ENS Paris-Saclay).

Une séquence d'ADN est transformée en image par la Frequency Chaos Game Representation (FCGR) : chaque case d'une image 2^k x 2^k compte les occurrences d'un k-mer. Nous classons trois genres bactériens proches, au %GC voisin (*Bacillus*, *Staphylococcus*, *Streptococcus*), à partir de génomes entiers et de fragments, avec un petit CNN. Le CNN est comparé au %GC seul et à une régression logistique sur les mêmes fréquences de k-mers.

## Résultats

Accuracy sur le jeu de test (29 génomes d'espèces absentes de l'entraînement) :

| Méthode | Génomes entiers (k = 7) | Fragments de 1 kb (k = 4) |
|---|---|---|
| %GC seul | 62,1 % | 48,0 % |
| Régression logistique | 100 % | 92,1 % |
| CNN | 100 % | 91,4 % |

La FCGR contient un signal taxonomique fort, mais le CNN ne fait pas mieux qu'une régression logistique sur les mêmes fréquences de k-mers. Quand k augmente, le CNN se dégrade alors que la régression logistique reste stable.

![Macro-F1 selon k et la longueur des fragments](figures/influence_k.png)

## Contenu

```
1_genomes_entiers.ipynb       classification sur génomes entiers
2_fragments.ipynb             classification sur fragments de 1 kb, interprétation
3_influence_k_longueur.ipynb  influence de k et de la longueur des fragments
fcgr.py                       calcul de la FCGR, CNN, métriques et figures
data/                         FCGR des 147 génomes et des fragments, liste des génomes et découpage train / test
models/                       poids des deux CNN entraînés
results/                      courbes d'apprentissage et résultats de l'étude sur k
figures/                      figures du rapport
download_genomes.sh           téléchargement des génomes depuis NCBI
preparer_donnees.py           reconstruction de data/ à partir des génomes téléchargés
```

## Utilisation

```
pip install -r requirements.txt
jupyter notebook
```

Les notebooks utilisent uniquement `data/`, `models/` et `results/` : ils ne téléchargent rien et ne réentraînent pas les CNN. La régression logistique, rapide, est réajustée à chaque exécution.

Paramètres d'entraînement des CNN : Adam, taux d'apprentissage 0,001, entropie croisée, 80 époques, lots de 16 (génomes entiers) ou de 64 (fragments). L'étude sur k (notebook 3) a utilisé 64 fragments par génome, 40 époques et des lots de 64.

## Données

Un génome complet de référence par espèce, téléchargé depuis NCBI Datasets. Pour chaque génome, seul le chromosome (la plus longue séquence) est utilisé. 49 génomes par genre sont tirés au hasard, puis 20 % des espèces forment le jeu de test.

Pour tout reconstruire depuis NCBI (outil [`datasets`](https://www.ncbi.nlm.nih.gov/datasets/docs/v2/command-line-tools/download-and-install/) nécessaire) :

```
bash download_genomes.sh
python preparer_donnees.py
```

## Auteurs

Lisa Marlée et Hugo Humbert, ENS Paris-Saclay. Projet réalisé à deux, dans le cadre du diplôme ARIA.
