import pandas as pd
import numpy as np
import re
import joblib
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import textstat

# ---------- Load CSV files ----------
colname = 'headline'   # change this if your column name is different

df_true = pd.read_csv("True.csv")
df_fake = pd.read_csv("Fake.csv")

if colname not in df_true.columns:
    colname = df_true.columns[0]   # use the first column if not found

if colname not in df_fake.columns:
    colname_fake = df_fake.columns[0]
    df_fake = df_fake.rename(columns={colname_fake: colname})

df_true = df_true[[colname]].dropna().rename(columns={colname: "headline"})
df_fake = df_fake[[colname]].dropna().rename(columns={colname: "headline"})

df_true["label"] = 0   # 0 = real/true
df_fake["label"] = 1   # 1 = fake/false
df = pd.concat([df_true, df_fake], ignore_index=True)
print("Loaded dataset:", df.shape)

# ---------- Clean text ----------
def clean_text(s):
    s = str(s).lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s

df["clean"] = df["headline"].apply(clean_text)

# ---------- Numeric features ----------
def get_features(h):
    words = h.split()
    num_words = len(words)
    avg_word_len = sum(len(w) for w in words)/num_words if num_words else 0
    return [
        len(h),
        num_words,
        avg_word_len,
        h.count('!'),
        h.count('?'),
        sum(1 for c in h if c.isupper()),
        textstat.flesch_reading_ease(h)
    ]

feat_names = ["len_chars","len_words","avg_word_len","exclam","ques","caps","flesch"]
df[feat_names] = pd.DataFrame(df["headline"].apply(get_features).tolist(), index=df.index)

# ---------- TF-IDF ----------
tf_word = TfidfVectorizer(ngram_range=(1,2), max_features=5000)
tf_char = TfidfVectorizer(analyzer="char", ngram_range=(3,5), max_features=2000)
Xw = tf_word.fit_transform(df["clean"])
Xc = tf_char.fit_transform(df["clean"])

numX = df[feat_names].fillna(0).values
scaler = MinMaxScaler()
numX_scaled = scaler.fit_transform(numX)
numX_sparse = csr_matrix(numX_scaled)

X = hstack([Xw, Xc, numX_sparse])
y = df["label"].values

# ---------- Split ----------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# ---------- Models ----------
nb = MultinomialNB().fit(X_train, y_train)
lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X_train, y_train)

for model, name in [(nb, "Naive Bayes"), (lr, "Logistic Regression")]:
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:,1] if hasattr(model, "predict_proba") else None
    print("\n===", name, "===")
    print(classification_report(y_test, preds))
    if probs is not None:
        print("AUC:", roc_auc_score(y_test, probs))
    print("Confusion matrix:\n", confusion_matrix(y_test, preds))

# ---------- Save models ----------
joblib.dump(tf_word, "tfidf_word.pkl")
joblib.dump(tf_char, "tfidf_char.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(nb, "nb_model.pkl")
joblib.dump(lr, "lr_model.pkl")
print("\n✅ Saved model files successfully.")
