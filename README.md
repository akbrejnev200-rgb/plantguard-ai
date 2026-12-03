# PlantGuard AI - Détection de maladies des plantes

Application de vision par ordinateur qui identifie la maladie d'une plante à partir d'une photo de feuille : 9 espèces, 29 classes (maladies et feuilles saines).

**[Voir la démo en ligne](https://plantguard-ai-1.streamlit.app/)**

![Python](https://img.shields.io/badge/Python-3.11-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Cloud-red)

## Résultats

| Métrique (jeu de test) | Score |
|---|---|
| Accuracy | 98,94 % |
| F1-score | 0,99 |
| Précision | 0,99 |
| Rappel | 0,99 |

Les classes les plus difficiles sont les maladies de la tomate (Early Blight, Septoria, Late Blight), dont les symptômes se ressemblent beaucoup, même pour un expert.

| Classe | F1-score |
|---|---|
| Tomate - Early Blight | 0,95 |
| Tomate - Septoria Leaf Spot | 0,96 |
| Maïs - Cercospora Leaf Spot | 0,96 |
| Fraise - Leaf Scorch | 1,00 |
| Cerise - Powdery Mildew | 1,00 |

Courbes d'apprentissage : [`training_curves.png`](training_curves.png). Matrice de confusion : [`confusion_matrix.png`](confusion_matrix.png).

## Limites

Ces scores sont mesurés sur PlantVillage, dont les photos sont prises en conditions contrôlées (fond uni, feuille isolée). Sur des photos de terrain, les performances baissent nettement : c'est un écart de domaine connu sur ce jeu de données. L'application en tient compte avec deux seuils de confiance :

- au-dessus de 80 % : diagnostic affiché comme fiable ;
- entre 50 et 80 % : diagnostic probable, à confirmer ;
- en dessous de 50 % : aucun diagnostic n'est proposé.

## Données

- Source : [PlantVillage Dataset (Updated)](https://www.kaggle.com/datasets/tushar5harma/plant-village-dataset-updated), 67 111 images, 29 classes.
- Découpage stratifié : 70 % entraînement, 15 % validation, 15 % test.

| Espèce | Classes |
|---|---|
| Pomme | Apple Scab, Black Rot, Cedar Apple Rust, saine |
| Poivron | Bacterial Spot, saine |
| Cerise | Powdery Mildew, saine |
| Maïs | Cercospora Leaf Spot, Common Rust, Northern Leaf Blight, saine |
| Raisin | Black Rot, Esca, Leaf Blight, saine |
| Pêche | Bacterial Spot, saine |
| Pomme de terre | Early Blight, Late Blight, saine |
| Fraise | Leaf Scorch, saine |
| Tomate | Bacterial Spot, Early Blight, Late Blight, Septoria, Yellow Leaf Curl, saine |

## Modèle

Transfer learning à partir d'EfficientNetB0 pré-entraîné sur ImageNet, en deux phases :

1. **Extraction de caractéristiques** : base gelée, 10 epochs, taux d'apprentissage 1e-4.
2. **Fine-tuning** : 10 dernières couches dégelées, 8 epochs, taux d'apprentissage 1e-5.

```
EfficientNetB0 (ImageNet)
    -> GlobalAveragePooling2D
    -> Dense(256, relu) -> BatchNormalization -> Dropout(0.4)
    -> Dense(128, relu) -> Dropout(0.3)
    -> Dense(29, softmax)
```

## Lancer le projet en local

Prérequis : Python 3.11. Le modèle entraîné est inclus dans le dossier `saved_model/`.

```bash
git clone https://github.com/akbrejnev200-rgb/plantguard-ai.git
cd plantguard-ai
python -m venv venv
source venv/bin/activate        # Windows : venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

L'application s'ouvre sur http://localhost:8501.

## Structure du projet

```
plantguard-ai/
├── app.py                  Application Streamlit
├── saved_model/            Modèle entraîné (format SavedModel)
├── class_names.json        Libellés des 29 classes
├── requirements.txt        Dépendances
├── training_curves.png     Courbes d'entraînement
└── confusion_matrix.png    Matrice de confusion
```

## Stack technique

Python, TensorFlow, Streamlit, Plotly, Pillow
