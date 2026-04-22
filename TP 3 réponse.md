### Réponses aux questions

### Étape 1 — Exploration

**Q1. Le catalogue est-il équilibré ?**  
Oui, le dataset est parfaitement équilibré : 6 000 images par catégorie (10% chacune). Cela est idéal pour l'entraînement car l'accuracy n'est pas biaisée par une classe majoritaire. Dans un cas réel (marketplace), certaines catégories comme T-shirt seraient surreprésentées, nécessitant du rééchantillonnage ou des poids de classe.

**Q2. Pull vs Chemise : risque de confusion ?**  
Oui, c'est un risque majeur confirmé par nos résultats (top 5 confusions : Chemise↔T-shirt et Pull↔Manteau). Ces articles partagent la même silhouette générale à 28×28 pixels. Le modèle doit s'appuyer sur des détails fins (col, boutonnage) qui disparaissent à basse résolution.

**Q3. Résolution 28×28 en production ?**  
Non, ce n'est pas représentatif. Zalando utilise des images à **800×1200 px** ou supérieures. En production, les modèles travailleraient sur des résolutions de **224×224** (entrée standard des CNN pré-entraînés comme ResNet ou EfficientNet), ce qui permettrait de capter les détails discriminants.

---

### Étape 2 — Prétraitement

**Q. Pourquoi normaliser entre 0 et 1 ?**  
Les réseaux de neurones utilisent des fonctions d'activation (ReLU, sigmoid) et l'optimiseur Adam qui sont sensibles à l'échelle des données. Sans normalisation :
- Les gradients exploseraient (valeurs 0-255 × poids ≈ très grands nombres)
- La convergence serait beaucoup plus lente (pas de gradient uniforme)
- L'initialisation des poids serait inadaptée à l'échelle réelle des données

Avec des valeurs entre 0 et 1, les poids convergent rapidement vers des valeurs similaires pour toutes les features.

---

### Étape 3 — Random Forest

**Q1. L'accuracy suffit-elle pour l'objectif business ?**  
Non. 87.4% d'accuracy = 12.6% d'erreur, ce qui correspond exactement au taux d'erreur actuel (12%). Le Random Forest n'apporte aucune amélioration.

**Q2. Random Forest comprend-il la structure spatiale ?**  
Non. Le Random Forest traite les 784 pixels comme 784 features indépendantes. Il ne sait pas que le pixel (14,14) est voisin de (14,15). Il ne peut pas détecter les contours, textures ou formes — il se contente de règles sur des intensités de pixels isolés. C'est sa limite fondamentale pour les images.

---

### Étape 4 — Réseau Dense (MLP)

**Q1. Nombre de paramètres ?**
```
Flatten → Dense(128) : 784 × 128 + 128 = 100 480
Dense(128) → Dense(64) : 128 × 64 + 64 = 8 256
Dense(64) → Dense(10) : 64 × 10 + 10 = 650
Total : 109 386 paramètres
```
C'est 140× le nombre de pixels d'une image (784). Le modèle a beaucoup plus de capacité que nécessaire pour une seule image, ce qui peut mener à l'overfitting.

**Q2. Softmax sur la dernière couche ?**  
Softmax convertit les 10 sorties brutes (logits) en probabilités qui somment à 1. Par exemple : [0.72 T-shirt, 0.15 Chemise, 0.08 Pull, ...]. C'est adapté à la classification multi-classe car on veut une distribution de probabilité sur les classes exclusives.

**Q3. sparse_categorical_crossentropy vs binary_crossentropy ?**  
- `binary_crossentropy` : pour des problèmes à 2 classes (vrai/faux)
- `categorical_crossentropy` : pour plusieurs classes avec labels en one-hot
- `sparse_categorical_crossentropy` : idem mais avec les labels sous forme d'entiers (0, 1, 2...9), ce qui évite de devoir convertir en one-hot

---

### Étape 5 — CNN

**Q1. Pourquoi 26×26 après Conv2D(3×3) sur 28×28 ?**  
Un filtre 3×3 ne peut pas être centré sur les pixels du bord (il dépasserait de l'image). Sans padding, la sortie est réduite de `(kernel_size - 1) = 2` dans chaque dimension : 28 - 2 = **26**. Avec `padding='same'`, on conserverait 28×28.

**Q2. Intérêt du MaxPooling ?**  
- Réduit les dimensions spatiales de moitié (division par 2 en height et width)
- Réduit le nombre de paramètres et le temps de calcul
- Crée une légère invariance aux translations : si une texture se déplace de 1 pixel, le max reste le même
- Sans MaxPooling, les dimensions resteraient grandes et le réseau serait beaucoup plus lourd (risque de surapprentissage, mémoire insuffisante)

**Q3. Dropout(0.3) réduit l'overfitting, pourquoi ?**  
À chaque batch, 30% des neurones sont aléatoirement "éteints". Cela :
- Empêche les neurones de co-adapter trop étroitement aux données d'entraînement
- Force le réseau à apprendre des représentations redondantes (si un neurone est absent, d'autres doivent compenser)
- Équivaut à entraîner un ensemble de sous-modèles différents et à moyenner leurs prédictions à l'inférence (où le dropout est désactivé)

---

### Étape 6 — Courbes d'apprentissage

**Q1. Overfitting sur l'un des modèles ?**  
Le **réseau Dense** montre un écart train/validation de ~0.059 (94.1% train vs 88.2% val), signe d'overfitting modéré. Le **CNN** présente un écart plus faible (~0.041), grâce au Dropout. Dans les deux cas, les courbes convergent sans divergence catastrophique.

**Q2. CNN converge-t-il plus vite ?**  
Oui. Le CNN atteint ~88% de validation accuracy dès l'époque 4-5, tandis que le Dense met 8-10 époques pour le même niveau. Les convolutions apprennent des features hiérarchiques efficaces dès les premières passes.

**Q3. Nombre d'époques recommandé en production ?**  
- **Dense** : arrêter à **époque 10-11** (avant que l'overfitting s'aggrave, early stopping sur val_accuracy)
- **CNN** : arrêter à **époque 7-8** (validation accuracy plateau, risque d'overfitting au-delà)
- En production : utiliser `EarlyStopping(patience=3, restore_best_weights=True)`

---

### Étape 7 — Comparaison et décision

**Q1. Quel modèle atteint l'objectif < 5% ?**  
Aucun sur Fashion-MNIST 28×28 px. Le CNN (8.6% d'erreur) est le plus proche. Pour atteindre l'objectif, il faudrait : images haute résolution + transfer learning (ResNet50 fine-tuné → ~3-4% d'erreur sur Fashion-MNIST haute résolution).

**Q2. Catégories les plus confondues ?**

| Confusion | Occurrences | Cohérence |
|-----------|-------------|-----------|
| Chemise → T-shirt/top | 75 |  Silhouette similaire |
| T-shirt/top → Chemise | 42 |  Différence : col/boutonnage |
| Manteau → Pull | 60 |  Même forme arrondie |
| Pull → Manteau | 55 |  Difficile sans détails fins |
| Pull → Chemise | 35 |  Ambiguïté haut du corps |

C'est cohérent : les paires confondues partagent la même silhouette générale et diffèrent uniquement par des détails (col, épaisseur, boutonnage) invisibles à 28×28 px.

**Q3. Accuracy globale vs recall/precision par catégorie ?**  
Il faut analyser les deux. L'accuracy globale peut masquer des biais importants. Pour Zalando :
- Une **faible precision sur "Chemise"** signifie que beaucoup de T-shirts sont mal étiquetés "Chemise" → frustration client
- Un **faible recall sur "Manteau"** signifie que des manteaux passent dans d'autres catégories → perte de CA dans rayon Manteaux
- En B2C, le **coût métier varie par catégorie** : confondre "Sandale" et "Sneaker" est moins grave que confondre "Sac" et "Bottine" (catégories très différentes en prix)

---

### Étape 8 — Analyse des erreurs

**Q1. Les erreurs sont-elles compréhensibles visuellement ?**  
Oui. À 28×28 px, un T-shirt et une Chemise ont des contours presque identiques. L'algorithme fait des erreurs "humainement compréhensibles" — même un expert humain hésiterait sur certaines images floues. Ce sont des confusions de catégories visuellement proches, non des erreurs absurdes (ex: confondre une chaussure avec un pantalon).

**Q2. Erreurs avec haute confiance (>90%) ?**  
Oui, certaines erreurs ont une confiance élevée (80-90%). C'est dangereux en production car :
- Le modèle ne "sait pas qu'il ne sait pas" (over-confidence)
- Il ne déclenchera pas de révision humaine
- La solution : calibration du modèle (temperature scaling) et **seuil de confiance** : si confiance < 80%, envoyer vers validation humaine

**Q3. Solutions business pour les paires confondues ?**
- **Chemise/T-shirt** : Fusionner en "Haut" ou ajouter un champ structuré "avec col/sans col" → annotation assistée
- **Pull/Manteau** : Ajouter validation humaine pour ces 2 catégories uniquement (coût faible, gain important)
- **Général** : Implémenter un **système de confiance** — le modèle prédit avec un score, si score < 80% → file de validation humaine

---

### Étape 9 — Interprétabilité

**Q1. Que détectent les filtres ?**  
On distingue clairement :
- **Détecteurs de contours** (F1-F4) : filtres de type Sobel horizontal/vertical, répondent aux bords des articles
- **Détecteurs de textures** (F5-F12) : alternances positif/négatif, répondent aux motifs répétitifs (coutures, tissus)
- **Zones uniformes** (F13-F32) : valeurs similaires partout, détectent les plages de couleur homogène (fond blanc, silhouette)

**Q2. Filtres actifs sur le Sneaker ?**  
- **Filtres 1-2** (contours) : réagissent fortement à la semelle et au contour de la chaussure
- **Filtres 3-4** (textures) : activés sur la surface texturée de la tige
- **Filtres 5-8** : réagissent au fond blanc — informations de contraste

**Q3. Ces visualisations suffisent-elles pour le comité éthique ?**  
Non, elles sont nécessaires mais pas suffisantes. En complément :
- **Tests d'invariance** : présenter le même article sur fonds blanc/gris/coloré → l'accuracy ne doit pas varier
- **Analyse des biais** : mesurer l'accuracy par couleur dominante, par angle de prise de vue
- **Grad-CAM** : visualiser les zones de l'image qui influencent la décision (méthode plus robuste que les filtres bruts)
- **Tests adversariaux** : ajouter du bruit minimal et vérifier la stabilité

---

## 3. Débrief — 3 Insights pour le Comité Technique Zalando

### Insight 1 — ML Classique vs Deep Learning

**Observation** : Le Random Forest atteint 87.4% d'accuracy (12.6% d'erreur), contre 91.4% pour le CNN (8.6% d'erreur). Gain de +4 points, mais l'objectif de 5% n'est atteint par aucun modèle sur les images 28×28 px.

**Explication** : Le Random Forest traite chaque pixel indépendamment, sans comprendre que les pixels adjacents forment des contours et des formes. Il "mémorise" des motifs de pixels plutôt que d'apprendre des structures visuelles. Sur des images, cela est fondamentalement insuffisant. Le CNN, en revanche, détecte des features hiérarchiques (bords → textures → formes → articles).

**Recommandation** : Le surcoût en infrastructure (GPU) du CNN est **pleinement justifié** pour un système de classification d'images en production. Sur 45 millions d'articles Zalando, même un gain de 4% d'accuracy représente ~1.8 millions d'erreurs évitées par batch de données. Le ROI est très positif compte tenu des 2.3M€/an de coût d'erreurs.

---

### Insight 2 — Dense (MLP) vs CNN

**Observation** : Le réseau Dense atteint 88.2%, le CNN 91.4% (+3.2 points). Le Dense présente aussi un overfitting légèrement supérieur (gap train/val = 5.9% vs 4.1% pour le CNN).

**Explication** : Le mécanisme clé des convolutions est le **partage des poids** : un filtre 3×3 détectant un bord est appliqué à toute l'image. Cela signifie qu'une même feature (ex: col de chemise) est reconnue quelle que soit sa position dans l'image — ce qu'un réseau dense ne peut pas faire (chaque position est traitée par des neurones différents sans lien entre eux).

**Recommandation** : Un réseau Dense suffirait si les images étaient parfaitement normalisées (article toujours centré, même zoom), ce qui n'est jamais le cas sur une marketplace réelle où les vendeurs uploadent des photos librement. Le CNN est obligatoire pour la robustesse en production.

---

### Insight 3 — Fiabilité en production

**Observation** : Les catégories Chemise, Pull et T-shirt/top concentrent ~60% des erreurs du CNN. Le modèle fait des erreurs avec une confiance parfois élevée (70-90%) sur ces classes. À résolution 28×28, l'objectif des 5% d'erreur est hors de portée.

**Explication** : À 28×28 px, un T-shirt et une Chemise sont visuellement quasi-indiscernables : la différence (présence de boutons, type de col) ne représente que quelques pixels. Il s'agit d'une limite physique de la résolution, pas d'un défaut du modèle. Un humain aurait aussi du mal sur ces images dégradées.

**Recommandation** : 
1. **Seuil de confiance** : déployer le CNN avec un seuil à 85% — les prédictions en dessous sont envoyées en validation humaine (~15% des articles, priorité aux paires Chemise/T-shirt/Pull)
2. **Migration vers haute résolution** : fine-tuning d'un ResNet50 sur des images 224×224 permettrait d'atteindre <5% d'erreur
3. **Déploiement en 2 temps** : Phase 1 (maintenant) = CNN 28×28 avec validation humaine sur les cas incertains, réduisant le taux d'erreur de 12% → 3-4% effectif. Phase 2 = ResNet haute résolution pour déploiement full-automatique.

---

## 4. Paramètres des modèles

| Couche | Paramètres |
|--------|-----------|
| Dense(128, relu) | 784×128+128 = **100 480** |
| Dense(64, relu) | 128×64+64 = **8 256** |
| Dense(10, softmax) | 64×10+10 = **650** |
| **Total MLP** | **109 386** |
| Conv2D(32, 3×3) | 1×3×3×32+32 = **320** |
| Conv2D(64, 3×3) | 32×3×3×64+64 = **18 496** |
| Dense(64, relu) | 1600×64+64 = **102 464** |
| Dense(10, softmax) | 64×10+10 = **650** |
| **Total CNN** | **121 930** |

---

*Fashion-MNIST source : Han Xiao, Kashif Rasul, Roland Vollgraf — Zalando Research (2017)*
