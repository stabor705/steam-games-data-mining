# Classification Sandbox Notebook Summary

## Purpose
This notebook serves as a **sandbox for experimenting with multiple classification models** for multi-label genre prediction. It compares various algorithms to find the best approach.

## Input Data
- `data/steam_games_data_cleaned.csv` - Cleaned game descriptions

## Target Genres
```python
genre_names = ['Action', 'Adventure', 'Casual', 'Indie', 'RPG', 'Simulation', 'Strategy']
```

## Models Evaluated

### 1. Logistic Regression (Baseline)
- **Wrapper**: OneVsRestClassifier
- **Solver**: `liblinear`
- Simple, interpretable baseline

### 2. Deep Neural Network (Keras)
```python
Sequential([
    Dense(512, activation='relu'),
    Dropout(0.5),
    Dense(256, activation='relu'),
    Dropout(0.3),
    Dense(7, activation='sigmoid')  # Multi-label output
])
```
- **Loss**: Binary Cross-Entropy
- **Optimizer**: Adam (lr=0.001)
- **Epochs**: 5

### 3. Multinomial Naive Bayes
- **Wrapper**: OneVsRestClassifier
- Good for text classification

### 4. Random Forest
- **Estimators**: 100 trees
- **Parallelization**: n_jobs=-1
- Captures non-linear relationships

### 5. Classifier Chains
- **Base Classifier**: Logistic Regression
- **Chain Order**: Random
- Models label dependencies

## Embedding Comparison

In addition to TF-IDF, the notebook evaluates Logistic Regression with different pre-computed embeddings:

### Logistic Regression + BERT Embeddings
- **Embeddings**: Pre-computed BERT (384 dimensions)
- **Source**: `embeddings/bert_embeddings.pkl`
- **Solver**: `liblinear` (max_iter=1000)
- Captures semantic meaning of descriptions

### Logistic Regression + Bag of Words (BoW)
- **Embeddings**: Pre-computed BoW (20k vocabulary)
- **Source**: `embeddings/bow_embeddings.pkl`
- **Solver**: `liblinear` (max_iter=1000)
- Simpler word presence features

## Evaluation Function
Unified evaluation across all models:
```python
def evaluate_model(y_test, y_pred, model_name, target_names):
    # Metrics: Subset Accuracy, Hamming Loss, Jaccard, F1 Macro
    # Plus detailed classification report per genre
```

## Model Interpretability

### Logistic Regression Weights
```python
def print_top_words(model, vectorizer, genre_names, n_top_words=10):
    # Extracts top positive and negative words per genre
```

### Naive Bayes Log-Probabilities
```python
def print_top_words_nb(model, vectorizer, genre_names, n_top_words=10):
    # Shows most distinctive words per genre based on log-prob differences
```

### Random Forest Feature Importance
```python
def print_global_importance(rf_model, vectorizer, n_top=15):
    # Shows globally most important words (not per-genre)
```

## Vectorization
- **TF-IDF**: Max 10,000 features
- **Stop Words**: English
- Dense array conversion for Neural Network

## Key Insights
- Different models capture different aspects of the data
- Logistic Regression offers best interpretability
- Neural Network may overfit without more data
- Random Forest provides global feature importance
- Classifier Chains can model genre correlations
- **TF-IDF + Logistic Regression** provides the best balance of performance and interpretability
- BERT embeddings capture semantic meaning but sacrifice interpretability
- BoW embeddings are simpler but may miss important word frequency information

## Conclusion
TF-IDF embeddings + Logistic Regression give one of the best results while being interpretable. This combination was chosen as the focus for the project due to the importance of understanding model predictions.
