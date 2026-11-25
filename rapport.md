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