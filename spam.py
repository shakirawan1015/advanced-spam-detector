import pandas as pd
import re
import string
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)
from scipy.sparse import hstack
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import os
import sys
import pickle

# Ensure NLTK data is available
try:
    stopwords.words('english')
except LookupError:
    print("⬇️ Downloading NLTK stopwords...")
    nltk.download('stopwords', quiet=True)

# Initialize tools
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

# Set Plot Style
sns.set(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

def clean_text(text):
    """Cleans raw text by lowercasing, removing URLs/punctuation/numbers,
    removing stop words, and stemming remaining words."""
    if not isinstance(text, str):
        return ""
    
    # 1. Lowercase
    text = text.lower()
    
    # 2. Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # 3. Remove Punctuation and Digits
    translator = str.maketrans('', '', string.punctuation + string.digits)
    text = text.translate(translator)
    
    # 4. Tokenize, Filter Stop Words, and Stem
    tokens = text.split()
    cleaned_tokens = [
        stemmer.stem(word) 
        for word in tokens 
        if word not in stop_words and len(word) > 1
    ]
    
    return " ".join(cleaned_tokens)

def extract_features(text):
    """Extracts numerical features from raw text that are highly indicative of spam."""
    if not isinstance(text, str):
        return [0] * 8
    
    length = len(text)
    word_count = len(text.split())
    
    # Case Features
    upper_count = sum(1 for c in text if c.isupper())
    upper_ratio = upper_count / length if length > 0 else 0
    
    # Punctuation & Symbol Features
    exclamation_count = text.count('!')
    dollar_count = text.count('$') + text.count('£') + text.count('€')
    
    # Digit Features
    digit_count = sum(c.isdigit() for c in text)
    digit_ratio = digit_count / length if length > 0 else 0
    
    # URL Pattern Features (optimized)
    url_count = len(re.findall(r'https?://[^\s<>"]+|www\.[^\s<>"]+', text, re.IGNORECASE))
    
    # Phone/Number Pattern Features (optimized to avoid catastrophic backtracking)
    # Look for sequences of 5 or more digits that might indicate phone numbers
    phone_count = len(re.findall(r'(?:\D|^)(\d{5,})(?=\D|$)', text))
    
    return [
        length,
        word_count,
        upper_ratio,
        exclamation_count,
        dollar_count,
        digit_ratio,
        url_count,
        phone_count
    ]

def print_evaluation_metrics(y_true, y_pred, y_prob):
    """Prints a comprehensive report including all key metrics."""
    print("\n" + "="*50)
    print("📊 COMPREHENSIVE MODEL EVALUATION")
    print("="*50)
    
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    try:
        roc_auc_val = auc(roc_curve(y_true, y_prob)[0], roc_curve(y_true, y_prob)[1])
    except ValueError:
        roc_auc_val = "N/A"

    print(f"{'Accuracy':<25}: {acc:.4f} ({acc*100:.2f}%)")
    print(f"{'Precision':<25}: {prec:.4f} ({prec*100:.2f}%)")
    print(f"{'Recall (Sensitivity)':<25}: {rec:.4f} ({rec*100:.2f}%)")
    print(f"{'F1-Score':<25}: {f1:.4f} ({f1*100:.2f}%)")
    print(f"{'ROC-AUC Score':<25}: {roc_auc_val if isinstance(roc_auc_val, str) else f'{roc_auc_val:.4f}'}")
    
    # Confusion Matrix Breakdown
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    print("\n--- Confusion Matrix Breakdown ---")
    print(f"✅ True Negatives (Correct Ham)      : {tn}")
    print(f"❌ False Positives (Ham marked Spam) : {fp}  <- Critical for user experience")
    print(f"❌ False Negatives (Spam missed)     : {fn}  <- Security risk")
    print(f"✅ True Positives (Correct Spam)     : {tp}")
    
    print("\n--- Detailed Classification Report ---")
    print(classification_report(y_true, y_pred, target_names=['Ham (Not Spam)', 'Spam']))

def save_model(model, vectorizer, feature_cols):
    """Save the trained model, vectorizer and feature column names"""
    print("💾 Saving model and vectorizer...")
    
    # Save the model
    with open('spam_model.pkl', 'wb') as model_file:
        pickle.dump(model, model_file)
    
    # Save the TF-IDF vectorizer
    with open('tfidf_vectorizer.pkl', 'wb') as vectorizer_file:
        pickle.dump(vectorizer, vectorizer_file)
    
    # Save feature column names
    with open('feature_columns.pkl', 'wb') as feature_file:
        pickle.dump(feature_cols, feature_file)
    
    print("✅ Model, vectorizer and feature columns saved successfully!")

def main():
    # --- 1. LOAD THE DATA ---
    print("📂 Loading dataset...")
    if not os.path.exists('spam.csv'):
        print("❌ Error: 'spam.csv' not found. Please ensure the file is in the same directory.")
        sys.exit(1)
        
    try:
        df = pd.read_csv('spam.csv', encoding='latin-1')
        df = df[['v1', 'v2']]
        df.columns = ['label', 'message']
        print(f"✅ Loaded {len(df)} messages.")
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        sys.exit(1)

    # --- 2. PLOT 1: BEFORE FEATURE ENGINEERING ---
    print("📈 Generating Plot 1: Message Length Distribution (Before FE)...")
    plt.figure(figsize=(10, 6))
    df['msg_length_raw'] = df['message'].apply(len)
    sns.histplot(data=df, x='msg_length_raw', hue='label', bins=50, alpha=0.6, kde=True)
    plt.title('Distribution of Message Lengths (Raw Text)\nBefore Feature Engineering', fontsize=14)
    plt.xlabel('Character Count')
    plt.ylabel('Frequency')
    plt.legend(['Ham', 'Spam'])
    plt.savefig('plot_before_fe.png')
    plt.close()
    print("✅ Saved 'plot_before_fe.png'")

    # --- 3. ADVANCED FEATURE ENGINEERING ---
    print("⚙️ Engineering Advanced Features...")
    feature_cols = ['msg_length', 'word_count', 'upper_ratio', 'exclamation_count', 
                    'dollar_count', 'digit_ratio', 'url_count', 'phone_count']
    
    df[feature_cols] = df['message'].apply(lambda x: pd.Series(extract_features(x)))
    
    # Encode labels
    df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

    # --- 4. PLOT 2: AFTER FEATURE ENGINEERING ---
    print("📈 Generating Plot 2: Feature Correlation Heatmap (After FE)...")
    plt.figure(figsize=(12, 10))
    corr_matrix = df[feature_cols + ['label_num']].corr()
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', square=True, linewidths=.5)
    plt.title('Correlation Heatmap of Engineered Features\nAfter Feature Engineering', fontsize=14)
    plt.savefig('plot_after_fe.png')
    plt.close()
    print("✅ Saved 'plot_after_fe.png'")

    # --- 5. TEXT PREPROCESSING ---
    print("🧹 Cleaning text data...")
    df['clean_message'] = df['message'].apply(clean_text)

    # --- 6. SPLIT THE DATA ---
    X_text = df['clean_message']
    X_struct = df[feature_cols]
    y = df['label_num']

    X_train_txt, X_test_txt, X_train_struct, X_test_struct, y_train, y_test = train_test_split(
        X_text, X_struct, y, test_size=0.2, random_state=42, stratify=y
    )

    # --- 7. VECTORIZATION & COMBINING FEATURES ---
    print("🔢 Vectorizing Text and Combining Features...")
    tfidf = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
    X_train_txt_vec = tfidf.fit_transform(X_train_txt)
    X_test_txt_vec = tfidf.transform(X_test_txt)

    # Combine Sparse Text Matrix with Dense Structural Features
    X_train_combined = hstack([X_train_txt_vec, X_train_struct.values])
    X_test_combined = hstack([X_test_txt_vec, X_test_struct.values])

    # --- 8. TRAIN THE MODEL ---
    print("🤖 Training Naive Bayes model with Enhanced Features...")
    model = MultinomialNB()
    model.fit(X_train_combined, y_train)
    print("✅ Model training complete!")

    # --- 9. EVALUATE THE MODEL ---
    y_pred = model.predict(X_test_combined)
    y_prob = model.predict_proba(X_test_combined)[:, 1]

    print_evaluation_metrics(y_test, y_pred, y_prob)

    # --- 10. PLOT 3: MODEL PERFORMANCE ---
    print("📈 Generating Plot 3: Model Performance (ROC & Confusion Matrix)...")
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))

    # Subplot 1: ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc_val = auc(fpr, tpr)
    ax[0].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {roc_auc_val:.2f})')
    ax[0].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    ax[0].set_xlim([0.0, 1.0])
    ax[0].set_ylim([0.0, 1.05])
    ax[0].set_xlabel('False Positive Rate')
    ax[0].set_ylabel('True Positive Rate')
    ax[0].set_title('Receiver Operating Characteristic (ROC) Curve')
    ax[0].legend(loc="lower right")

    # Subplot 2: Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax[1], 
                xticklabels=['Predicted Ham', 'Predicted Spam'],
                yticklabels=['Actual Ham', 'Actual Spam'])
    ax[1].set_title('Confusion Matrix')
    ax[1].set_ylabel('Actual Label')
    ax[1].set_xlabel('Predicted Label')

    plt.tight_layout()
    plt.savefig('model_performance.png')
    plt.close()
    print("✅ Saved 'model_performance.png'")

    # Save the trained model and vectorizer
    save_model(model, tfidf, feature_cols)

    # --- 11. LIVE TESTING FUNCTION ---
    def predict_spam(text):
        feats = np.array([extract_features(text)])
        clean = clean_text(text)
        txt_vec = tfidf.transform([clean])
        combined = hstack([txt_vec, feats])
        
        pred = model.predict(combined)[0]
        prob = model.predict_proba(combined)[0][pred]
        
        status = "SPAM 🚫" if pred == 1 else "HAM (Safe) ✅"
        return f"Input: \"{text}\"\n>>> Result: {status} (Confidence: {prob:.2%})\n"

    print("\n" + "="*50)
    print("🧪 LIVE MESSAGE TESTS")
    print("="*50)

    test_messages = [
        "Congratulations! You've won a $1000 Walmart gift card. Click here to claim.",
        "Hey, are we still on for dinner tonight?",
        "URGENT!!! Your mobile number has been awarded a £2000 prize. Call 09061701461 NOW!",
        "Can you pick up milk on your way home?",
        "Free entry in 2 a wkly comp to win FA Cup final tkts",
        "Meeting rescheduled to 3 PM tomorrow.",
        "WINNER!! As a valued network customer you have been selected to receivea £900 prize reward!",
        "I'll be late, traffic is bad."
    ]

    for msg in test_messages:
        print(predict_spam(msg))

    print("\n💡 All plots have been saved to your project folder!")
    print("   - plot_before_fe.png")
    print("   - plot_after_fe.png")
    print("   - model_performance.png")

if __name__ == "__main__":
    main()