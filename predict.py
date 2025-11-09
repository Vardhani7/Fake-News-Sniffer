import joblib
import re
import pandas as pd
import numpy as np
from scipy.sparse import hstack, csr_matrix
import textstat

# --- Load all saved model files ---
tf_word = joblib.load("tfidf_word.pkl")
tf_char = joblib.load("tfidf_char.pkl")
scaler = joblib.load("scaler.pkl")
model = joblib.load("lr_model.pkl")  # We'll use Logistic Regression
print("✅ Models loaded successfully!")

# --- Re-create the exact same feature functions ---
# We need these to process new headlines the same way
feat_names = ["len_chars","len_words","avg_word_len","exclam","ques","caps","flesch"]

def clean_text(s):
    s = str(s).lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s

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

# --- Main prediction function ---
def predict_headline(headline):
    # 1. Clean the headline
    clean_headline = clean_text(headline)
    
    # 2. Get numeric features
    # Note: We use pd.DataFrame to ensure feature names match
    num_features_list = get_features(headline)
    num_features_df = pd.DataFrame([num_features_list], columns=feat_names)
    
    # 3. Transform features
    # We use .transform() instead of .fit_transform()
    Xw = tf_word.transform([clean_headline])
    Xc = tf_char.transform([clean_headline])
    numX_scaled = scaler.transform(num_features_df.fillna(0).values)
    numX_sparse = csr_matrix(numX_scaled)
    
    # 4. Combine all features
    X = hstack([Xw, Xc, numX_sparse])
    
    # 5. Make prediction
    pred = model.predict(X)[0]
    prob = model.predict_proba(X)[0]
    
    return pred, prob

# --- Run the app ---
if __name__ == "__main__":
    try:
        while True:
            print("\n" + "-"*50)
            user_headline = input("Enter a headline to check (or 'q' to quit): ")
            
            if user_headline.lower() == 'q':
                break
                
            prediction, probabilities = predict_headline(user_headline)
            
            confidence = probabilities[prediction] * 100
            
            if prediction == 1:
                print(f"\n🚨 Result: FAKE (Confidence: {confidence:.2f}%)")
            else:
                print(f"\n✅ Result: REAL (Confidence: {confidence:.2f}%)")
                
    except KeyboardInterrupt:
        print("\nExiting...")