# Deep Learning for Student Pass/Fail Prediction

A neural network with **embedding layers** that predicts whether a student passes their exams **using only demographic features — no test scores as input**.

Deep Learning course project (CE561) at the German Jordanian University (GJU), built in a team of two. It is the deep learning follow-up to my [machine learning version of the same problem](https://github.com/m3ilish/student-performance-prediction).

## Result in one line

**Accuracy 67.2% · F1 0.767 · ROC-AUC 0.704 · Recall 87.2%** on the test set, with a tuned decision threshold of 0.45.

## Dataset

The public [Students Performance in Exams](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams) dataset: 1,000 students, 8 columns, no missing values. A student counts as **Pass only if all three subjects are ≥ 60**, which gives a Pass/Fail split of about 60/40.

![Class balance](docs/class_balance.png)

## Model

Each categorical feature gets its own **embedding layer**, so the network learns a dense representation of every category instead of using one-hot vectors.

```mermaid
flowchart LR
    G[gender] --> E1[Embedding]
    R[race/ethnicity] --> E2[Embedding]
    P[parental education] --> E3[Embedding]
    L[lunch] --> E4[Embedding]
    T[test preparation] --> E5[Embedding]
    E1 & E2 & E3 & E4 & E5 --> C[Concatenate]
    C --> D1[Dense 64 · ReLU<br/>Dropout 0.4 · BatchNorm]
    D1 --> D2[Dense 32 · ReLU<br/>Dropout 0.3]
    D2 --> D3[Dense 16 · ReLU]
    D3 --> O[Sigmoid → Pass / Fail]
```

**Training choices**
- **Class weights** to handle the Pass/Fail imbalance
- **Early stopping on validation AUC** (patience 15) and learning-rate reduction on plateau
- **Threshold tuning**: tested thresholds from 0.30 to 0.75 and kept the one with the best F1 (0.45)
- Fixed random seeds for reproducible results

## Results

| Metric | Value |
|---|---|
| Accuracy | 0.672 |
| Precision | 0.684 |
| Recall | 0.872 |
| F1-score | 0.767 |
| ROC-AUC | 0.704 |

**Compared with my machine learning version:** plain Logistic Regression reached 70.0% accuracy, F1 0.784 and ROC-AUC 0.710 on the same task. The neural network did **not** beat it — with only five categorical features and 1,000 rows, there is not enough signal or data for a deep model to find extra patterns. Knowing when a simpler model is enough was one of the main takeaways.

![Correlation heatmap](docs/correlation_heatmap.png)

The heatmap shows why the task is hard: the exam scores correlate strongly with pass/fail (0.73–0.78), but every demographic feature is weak on its own (at most 0.25 for lunch type).

## Limitations

- The test set was also used for early stopping and for choosing the threshold, so the reported scores are slightly optimistic. A separate validation split would give a cleaner estimate.
- The dataset is small and widely used for teaching, so the results should not be generalised to real schools.

## How to run

```bash
pip install -r requirements.txt

python clean_data.py        # creates StudentsPerformance_Essential.csv from StudentsPerformance.csv
python data_exploration.py  # correlation heatmap and class balance charts
python preprocess.py        # encodes features, splits data, saves preprocessed_demographic_data.pkl
python train_model.py       # trains the network, tunes the threshold, saves best_model.keras
```

## Tech stack

Python · TensorFlow / Keras · scikit-learn · pandas · NumPy · Matplotlib · seaborn
