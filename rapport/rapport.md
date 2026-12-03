# Rapport

*Ceci est une trace écrite des reflexions menées.*

## Idées
- **Établir une référence fiable sur MNIST.** Noter l'architecture, les hyperparamètres, la taille des jeux de données et les modifs apportées au code original
- **Vérifier la validité de l'évaluation.** Contrôler la permutation des pixels, les dimensions après *pooling* et la séparation *training*/*validation*/*test*. Attention au checkpoint utilisé.
- **Comparer les résultats à ceux du papier.** Construire un tableau avec l'*accuracy* pour différents paramètres ainsi que le temps d'entraînement (en précisant le matériel utilisé). Répéter l'expérience plusieurs fois avec différents *seeds*.
- **Faire une expérience ciblée pour comprendre la méthode.** Par exemple :
    - Augmenter le nombre de coefficients de Chebychev $K$ -> quel effet ?
    - Utiliser ou non le *pooling* -> quel effet ?
    - Perturber les arêtes du graphe -> quel effet ?
    
    Attention à faire varier les éléments un par un, à protocole comparable.

## Modifications du code original

Le code a dû être légèrement modifié par endroit, ou bien pour le rendre exécutable avec des librairies python mises à jour, ou bien pour mener des expériences complémentaires à celle des auteurs.

### Modifications utilitaires

Les adaptations suivantes permettent d'exécuter le code historique dans l'environnement Python/TensorFlow actuel :

- **Compatibilité TensorFlow** (`models.py`) : utilisation de `tensorflow.compat.v1` et désactivation de l'exécution eager pour conserver les graphes et sessions. Remplacement de `to_int64` par `cast` et de l'argument `keep_prob` du dropout par `rate = 1 - keep_prob`, sans changer sa signification. Adaptation de `get_var` pour lire les valeurs des variables plutôt que leurs handles.
- **Types et comparaisons Python** (`models.py`, `graph.py`, `coarsening.py`, `utils.py`) : conversion des dimensions des couches en entiers Python pour éviter les débordements liés aux scalaires NumPy `uint8`, et remplacement des comparaisons de valeurs avec `is` par `==`.
- **Notebook MNIST** : remplacement de `tf.app.flags` par une configuration `SimpleNamespace` et de `tensorflow.examples` par le téléchargement de l'archive MNIST distribuée par Keras. Conservation de la normalisation dans $[0,1]$, de l'aplatissement et de la séparation en 55 000 images d'entraînement, 5 000 de validation et 10 000 de test.
- **Affichage** : utilisation de `eigh` pour tracer le spectre réel des laplaciens symétriques, et remplacement des macros LaTeX non reconnues par des expressions explicites dans `usage.ipynb`.

Ces adaptations ne constituent pas un portage vers PyTorch. Les ajouts de suivi des métriques et de gestion des graines relèvent du protocole expérimental et sont distincts de ces corrections de compatibilité.

### Modifications expérimentales

1. L'aléa de l'expérience est double :
    - D'une part, la training seed gouverne l'ordre des batchs, l'initialisation des poids et le dropout.
    - D'autre part, la coarsening seed gouverne l'étape de grossissement des graphes, en particulier l'ordre des sommets traités (l'algorithme graclus procède à un appariement des voisins non encore appariés donc l'ordre compte).
2. Ajout d'une nouvelle fonction `chebychev5_stack` dans `models.py` qui conserve une liste des matrices $L^k$ pour $k \in {1, \dots, K}$ et les concatène une seule fois à la fin avec `tf.stack` au lieu de les concaténer à chaque étape avec une fonction `concat`définie par les auteurs.

## Observations pour différents coarsening

Pour MNIST, les visualisations les plus utiles seraient :
- Les groupes de pixels sur la grille originale : une couleur par groupe, à chaque niveau. Cela permet de voir leur forme, leur compacité et leur continuité spatiale.
- Les graphes réduits, avec chaque sommet placé au barycentre de ses pixels d’origine. Tu conserves ainsi une représentation comparable entre graines, contrairement à un placement automatique recalculé.
- Des statistiques par niveau : nombre de sommets réels et fictifs, nombre d’arêtes, distribution des degrés et taille des groupes.

Ces observations peuvent éclairer deux effets distincts :
- Les temps : davantage de sommets, d’arêtes ou de padding peut augmenter le coût.
- La qualité prédictive : les regroupements déterminent quelles informations spatiales le pooling agrège.
- La robustesse : le graphe initial restant le même, la visualisation de différents grossissements  permettraient d'observer la potentielle incidence de l'initialisation sur l'algorithme final.

## Modification du paramètre K (nb de termes du filtre de Chebychev)

Les auteurs choisissent $K = 25$ par analogie avec les filtre $5 \times 5$ dans les CNNs classiques sur grille. Cependant cette comaparaison porte sur le nombre de paramètres apprenable et non véritablement sur sur la taille du voisinage spatial.

On rappelle que :
$$
g_\theta(L)x=\sum_{k=0}^{K-1}\theta_kT_k(\widetilde L)x
$$

Le filtre est un polynôme de degré $K-1$. Par conséquent, la représentation d'un sommet peut dépendre de tous les sommets situés à une distance d'au plus $K-1$ sauts.

**Illustration :** On représente ci-dessous, sur une grille MNIST classique $28 \times 28$, les voisinages du pixel rouge pour $K = 1$, $5$, $10$, $15$ et $25$, dans l'ordre, donc respectivement des polynomes de degrés $0$, $4$, $9$, $14$ et $24$.

<p>
  <img src="image.png" width="32%" alt="Image 1">
  <img src="image-1.png" width="32%" alt="Image 2">
  <img src="image-2.png" width="32%" alt="Image 3">
</p>
<p>
  <img src="image-3.png" width="32%" alt="Image 4">
  <img src="image-4.png" width="32%" alt="Image 5">
</p>

On remarque que pour $15$ et $25$, les voisinages potentiels (parce qu'ils ne sont pas forcément exploités)du pixel central sont identiques couvrant l'intégralité du graphe. En effet, les auteurs considèrent que chaque pixel intérieur possède $8$ voisins (graphe 8-NN) et non $4$ comme classiquement, ce qui permet de se déplacer le long des diagonales.

Même pour un pixel situé dans le coin en bas à gauche, un voisinage d'ordre $K = 25$ couvrirait la quasi totalité du graphe, incluant de fait la quasi totalité des sommets du graphe dans le voisinage du point.

**Expérience :** garder `GC32-P4-GC64-P4-FC512` et faire varier $K$ en gardant les autres hyperparamètres constants.

| $K$ | Rayon maximal | GC32 | GC64 | Total |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 32 | 2 048 | 2 080 |
| 2 | 1 | 64 | 4 096 | 4 160 |
| 3 | 2 | 96 | 6 144 | 6 240 |
| 5 | 4 | 160 | 10 240 | 10 400 |
| 10 | 9 | 320 | 20 480 | 20 800 |
| 15 | 14 | 480 | 30 720 | 31 200 |
| 20 | 19 | 640 | 40 960 | 41 600 |
| **25** | **24** | **800** | **51 200** | **52 000** |

**Intérêt :**
1. Localité : favoriser l'apprentissage de motifs élémentaires plutôt que de caractéristiques globales dès la première couche.
2. Régularisation : réduire le nombre de paramètres et potentiellement limiter l'overfitting.
3. Complexité calculatoire : le coût de la convolution est linéaire en \(K\).
4. Composition hiérarchique : les convolutions successives et le pooling augmentent déjà naturellement le champ réceptif. Ainsi, la deuxième convolution, appliquée à un graphe plus grossier, augmente déjà le *reach* effetcif du filtre d'ordre $K$.

> **Attention :** un grand K autorise un voisinage étendu mais ne signifie pas que le filtre appris exploite effectivement toute cette information. On peut en revanche affirmer qu'un plus petit $K$ réduit l'intensité calculatoire.

**Zoom sur la rapidité d'exécution du code :**
Les auteurs annoncent une complexité en $\mathcal{O}(K|\mathcal{E}|)$, donc le filtrage devrait prendre 5 fois moins de temps avec $K = 5$. Reste à savoir quelle place occupe le filtrage dans le coût calculatoire. 

En repartant de $y_j=\sum_{i=1}^{F_{\text{in}}}\sum_{k=0}^{K-1}\theta_{ijk}\bar x_{i,k}$, et sans prendre en compte les multiplications récursives des termes de Chebychev, on calcule $nKF_{in}F_{out}$ termes. Ce qui donne pour la configuration retenue :

| Couche | $K=25$ | $K=15$	| $K=5$ |
|---:|---:|---:|---:|
| GC32 | 780 800	| 468 480	| 156 160 |
| GC64	| 12 492 800	| 7 495 680	| 2 498 560 |
| FC512 |	1 998 848 |	1 998 848 |	1 998 848 |
| Classification |	5 120	| 5 120 |	5 120 |
| Total |	15 277 568| 	9 968 128 |	4 658 688 |

Ainsi, passer de $K = 25$ à $K = 5$ réduit d'environ 2% le nombre total de paramètres mais réduit de 60% le nombre total de multiplications du pipeline. Il y a donc des raisons de penser que le paramètre peut fortement influer sur la rapidité du calcul, sans nuire démesurément à la précision de sortie.

> **Attention :** Garder en tête qu'augmenter K a deux conséquences, augmenter le nombre de voisins potentiels mais également augmenter le nombre de paramètres. On ne peut donc pas attribuer à la seule augmentation du noombre de potentiels voisins les effets sur l'accuracy et le temps de calcul.

**Poursuite de l'expérience :**
Dans un deuxième temps, on pourra faire varier les ordres des filtres des deux convolutions après avoir remarqué que le deuxième représente 98% des paramètres.

Idées :
- Poursuivre la frontière de Pareto
- Regarder comment sont calculer les validation accuracies parce que 10 semble bizarre
- Si la méthode d'évaluation est claire : préciser que 10 est bien plus avantageux et a plus de sens du point de vue des voisinages