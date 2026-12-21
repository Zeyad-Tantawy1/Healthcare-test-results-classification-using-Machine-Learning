# Healthcare Test Results Classification

Predicts whether a patient's test result is **Normal**, **Abnormal** or **Inconclusive** from admission data
(age, gender, blood type, medical condition, medication, admission type, insurance, length of stay).

**Stack:** Python · Pandas · Scikit-learn · category_encoders · pyswarm (PSO) · Matplotlib · Seaborn

## Data

* Training set: 50,000 patients, 16 columns. Test set: 5,500 patients.
* Cleaning: names, doctors, hospitals and IDs are dropped. `length_of_stay` is computed from the admission and
  discharge dates. `Billing Amount` is dropped because 98% of its values are unique.
* Encoding: label encoding for gender and the target, **target encoding** for blood type, medical condition,
  insurance provider, admission type and medication.
* Outliers checked with the IQR rule. Features standardised with `StandardScaler`.

## Method

1. **PCA:** the explained-variance curve was used to pick **6 components (81.4% of the variance)**. Every model
   is trained and compared with and without PCA.
2. **Models:** Logistic Regression, MLP, Linear SVM, RBF SVM, Naive Bayes and Random Forest.
3. **Tuning:**
   * **GridSearchCV** (5-fold) for Logistic Regression, MLP, Linear SVM and Random Forest.
   * **Particle Swarm Optimization** (`pyswarm`) for the RBF SVM: the swarm searches C ∈ [0.001, 1000] and
     γ ∈ [0.001, 100], scoring each candidate by 5-fold cross-validated accuracy.
4. **Evaluation:** accuracy, weighted precision, recall and F1, a classification report and a confusion matrix
   for every model. The best model by F1 (with or without PCA) is chosen automatically and used to write
   `submission.csv` for the test set.

## Run

```bash
pip install pandas numpy scikit-learn category_encoders pyswarm matplotlib seaborn
jupyter notebook "Healthcare test results classification using Machine Learning.ipynb"
```
Put `train data.csv` and `test data.csv` in a `data/` folder next to the notebook.
