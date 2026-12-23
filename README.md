**Français** | [English](README.en.md)

# Détection du churn – Algérie Télécom

Projet réalisé pendant mon stage chez Algérie Télécom. C'est mon premier projet d'IA : une exploration du Machine Learning et du Deep Learning à travers un pipeline complet, de la préparation des données à une application de prédiction.

**Objectif :** prédire si un client risque de résilier son abonnement (*churn*). C'est une classification binaire sur des classes déséquilibrées : 52 137 lignes, dont environ 16 % de churn.

## Pipeline

```mermaid
flowchart TD
    A[Fichier Excel] --> B[Nettoyage et sélection des colonnes]
    B --> C[Encodage des variables catégorielles]
    C --> D[Split stratifié 80 / 20]
    D -->|Train| E[SMOTE]
    E --> F[StandardScaler : fit sur le train]
    F --> G[Entraînement et recherche d'hyperparamètres]
    D -->|Test| H[StandardScaler : transform seulement]
    G --> I[Évaluation sur le test]
    H --> I
    I --> J[Sauvegarde du modèle]
    J --> K[Application Streamlit]
```

1. **Nettoyage :** suppression des identifiants, des colonnes à trop de modalités et de celles qui révèlent la réponse (par exemple la raison de résiliation). Les offres sont regroupées en 5 catégories : ADSL, FTTH, VDSL, SHDSL et Autre.
2. **Encodage :** surtout du Label Encoding pour comparer les modèles, puis du One-Hot Encoding pour le modèle final.
3. **Split stratifié :** 80 % train, 20 % test, avec la même proportion de churn dans les deux.
4. **Rééquilibrage :** SMOTE est appliqué au train uniquement. Le test garde sa distribution d'origine.
5. **Normalisation :** `StandardScaler` est ajusté sur le train, puis appliqué au test.
6. **Entraînement :** `RandomizedSearchCV` (20 combinaisons, 3 folds, score F1) pour les modèles de Machine Learning. Les réseaux de neurones sont entraînés sur 10 epochs.
7. **Évaluation :** accuracy, précision, rappel, F1, ROC AUC, matrice de confusion, courbes ROC et précision-rappel.

## Résultats

Comparaison sur le jeu de test (`main_churnAT.ipynb`), triée par F1 :

| Modèle | Type | Accuracy | Précision | Rappel | F1 | ROC AUC |
|---|---|---|---|---|---|---|
| **Random Forest** | ML | 0,898 | 0,699 | 0,670 | **0,684** | **0,928** |
| XGBoost | ML | 0,882 | 0,651 | 0,608 | 0,629 | 0,889 |
| MLP | DL | 0,875 | 0,622 | 0,607 | 0,614 | 0,888 |
| GRU | DL | 0,866 | 0,584 | 0,643 | 0,612 | 0,893 |
| Régression logistique | ML | 0,806 | 0,443 | 0,711 | 0,546 | 0,867 |
| KNN | ML | 0,791 | 0,412 | 0,641 | 0,502 | 0,795 |

Modèle sauvegardé pour l'application (`Final_Model_save.ipynb`) :

| Modèle | Accuracy | Précision | Rappel | F1 | ROC AUC |
|---|---|---|---|---|---|
| XGBoost + One-Hot Encoding | 0,904 | 0,798 | 0,560 | 0,658 | 0,897 |

**À retenir :**
- Prédire « aucun churn » pour tout le monde donnerait déjà environ 84 % d'accuracy. Le F1, le rappel et la ROC AUC sont donc plus parlants ici.
- Les modèles à base d'arbres obtiennent les meilleurs F1. Sur ces données tabulaires, le Deep Learning n'apporte pas de gain.
- Le One-Hot Encoding améliore la précision de XGBoost (0,65 → 0,80), mais fait baisser son rappel (0,61 → 0,56).

## Structure du repo

```
├── README.md                     # Version française
├── README.en.md                  # Version anglaise
├── requirements.txt
└── Churn/
    ├── main_churnAT.ipynb        # Exploration et comparaison des modèles
    ├── Final_Model_save.ipynb    # Entraînement et sauvegarde du modèle final
    ├── app.py                    # Application Streamlit
    ├── xgboost_churn_model.pkl   # Modèle final
    ├── scaler.pkl                # StandardScaler ajusté sur le train
    ├── train_columns.pkl         # Colonnes attendues par le modèle
    └── label_encoder.pkl         # Non utilisé par l'application
```

## Installation

Avec Python 3.13 :

```bash
git clone https://github.com/malekyasmine/Churn-detection-Algerie-Telecom.git
cd Churn-detection-Algerie-Telecom
python -m venv .venv
source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

Lancer l'application, depuis le dossier `Churn` :

```bash
cd Churn
streamlit run app.py
```

Le jeu de données n'est pas inclus. Les notebooks se lisent avec leurs résultats, mais il faut le fichier `data_updated.xlsx` dans `Churn/` pour les réexécuter.

## Limites et améliorations prévues

- **Application :** les champs catégoriels du formulaire (région, contrat, offre, etc.) ne sont pas encore pris en compte dans la prédiction, à cause d'un problème d'encodage à corriger.
- **Validation croisée :** SMOTE est appliqué avant la validation croisée. L'intégrer dans un `Pipeline` d'imbalanced-learn donnerait des scores de validation plus fiables.
- **Choix du modèle :** comparer Random Forest et XGBoost avec le même encodage, et ajuster le seuil de décision.
- **SVM :** testé, mais l'entraînement n'a pas abouti à un résultat exploitable.
- **GRU :** chaque client est traité comme une séquence de longueur 1. Un historique mensuel serait nécessaire pour exploiter ce type de réseau.
- **Interprétabilité :** ajouter SHAP pour expliquer chaque prédiction.

## Technologies

Python, pandas, scikit-learn, imbalanced-learn, XGBoost, TensorFlow / Keras, Matplotlib, Seaborn, Streamlit
