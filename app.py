import streamlit as st
import pandas as pd
import re
import string
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from scipy.sparse import hstack
import pickle
import os


# Ensure NLTK data is available
try:
    stopwords.words('english')
except LookupError:
    nltk.download('stopwords', quiet=True)

# Initialize tools
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))


def clean_text(text):
    """
    Cleans raw text by lowercasing, removing URLs/punctuation/numbers,
    removing stop words, and stemming remaining words.
    
    Args:
        text (str): Raw text to clean
        
    Returns:
        str: Cleaned text
    """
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
    """
    Extracts numerical features from raw text that are highly indicative of spam.
    These features complement the TF-IDF text representation.
    
    Args:
        text (str): Input text to extract features from
        
    Returns:
        list: List of 8 numerical features
    """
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


@st.cache_resource
def load_model():
    """
    Load the pre-trained model and vectorizer from disk.
    
    Returns:
        tuple: (model, vectorizer, feature_cols) or (None, None, None) if files not found
    """
    # Check if the model files exist
    model_path = 'spam_model.pkl'
    vectorizer_path = 'tfidf_vectorizer.pkl'
    features_path = 'feature_columns.pkl'
    
    if not (os.path.exists(model_path) and os.path.exists(vectorizer_path) and os.path.exists(features_path)):
        st.error("Model files not found. Please run spam.py first to generate the model files.")
        return None, None, None
    
    # Load the trained model
    with open(model_path, 'rb') as model_file:
        model = pickle.load(model_file)
    
    # Load the TF-IDF vectorizer
    with open(vectorizer_path, 'rb') as vectorizer_file:
        tfidf = pickle.load(vectorizer_file)
    
    # Load feature column names
    with open(features_path, 'rb') as feature_file:
        feature_cols = pickle.load(feature_file)
    
    return model, tfidf, feature_cols


def predict_spam(text, model, tfidf, feature_cols):
    """
    Predict if a text is spam or not using the loaded model.
    
    Args:
        text (str): Text to classify
        model: Loaded trained model
        tfidf: Loaded TF-IDF vectorizer
        feature_cols: Feature column names
        
    Returns:
        tuple: (prediction_status, confidence_score)
    """
    if model is None:
        return "Error: Model not loaded", 0.0
    
    # Extract structural features
    feats = np.array([extract_features(text)]).reshape(1, -1)
    
    # Process text for TF-IDF features
    clean = clean_text(text)
    txt_vec = tfidf.transform([clean])
    
    # Combine TF-IDF and structural features
    combined = hstack([txt_vec, feats])
    
    # Make prediction
    pred = model.predict(combined)[0]
    prob = model.predict_proba(combined)[0]
    
    # Get the probability of the predicted class
    confidence = prob[pred]
    
    status = "SPAM 🚫" if pred == 1 else "HAM (Safe) ✅"
    return status, confidence


def main():
    """
    Main function to run the Streamlit UI for spam detection.
    """
    # Configure the page
    st.set_page_config(
        page_title="Spam Mail Checker",
        page_icon="📧",
        layout="wide"
    )
    
    # Page header
    st.title("📧 Spam Mail Checker")
    st.markdown("""
    **Detect spam emails with machine learning.**  
    Enter your email text below to check if it's spam or legitimate (ham).
    """)
    
    # Load model with progress indicator
    with st.spinner("Loading model..."):
        model, tfidf, feature_cols = load_model()
    
    if model is None:
        st.error("Failed to load the model. Please make sure the model files exist (run spam.py first).")
        return
    
    st.success("✅ Model loaded successfully!")
    
    # Input section
    st.header("Enter Email Text")
    input_text = st.text_area(
        "Type or paste the email text here:", 
        height=150, 
        placeholder="Enter the email message to check for spam..."
    )
    
    # Analyze button
    if st.button("🔍 Check for Spam", type="primary"):
        if input_text.strip() == "":
            st.warning("⚠️ Please enter some text to analyze.")
        else:
            with st.spinner("Analyzing..."):
                status, confidence = predict_spam(input_text, model, tfidf, feature_cols)
                
                # Display result in two columns
                col1, col2 = st.columns(2)
                
                with col1:
                    if "SPAM" in status:
                        st.error(f"**Result:** {status}")
                    else:
                        st.success(f"**Result:** {status}")
                
                with col2:
                    st.metric(label="Confidence", value=f"{confidence:.2%}")
                
                # Show detailed analysis
                st.subheader("📝 Analysis Details")
                
                # Extract features for display
                features = extract_features(input_text)
                feature_names = [
                    'Message Length',
                    'Word Count', 
                    'Upper Case Ratio',
                    'Exclamation Count',
                    'Currency Symbols',
                    'Digit Ratio',
                    'URL Count',
                    'Phone Number Count'
                ]
                
                # Create two columns for feature display
                feat_col1, feat_col2 = st.columns(2)
                
                for i, (name, value) in enumerate(zip(feature_names, features)):
                    if i % 2 == 0:
                        with feat_col1:
                            st.write(f"**{name}:** {value}")
                    else:
                        with feat_col2:
                            st.write(f"**{name}:** {value}")
    
    # Example messages section
    st.header("🧪 Test with Sample Messages")
    
    sample_messages = {
        "Definitely Spam": "Congratulations! You've won a $1000 Walmart gift card. Click here to claim now!",
        "Definitely Legitimate": "Hey, are we still on for dinner tonight?",
        "Suspicious": "URGENT!!! Your mobile number has been awarded a £900 prize reward! Call now!",
        "Legitimate": "Can you pick up milk on your way home?"
    }
    
    selected_sample = st.selectbox("Choose a sample message to test:", list(sample_messages.keys()))
    
    if st.button("📋 Use Sample & Analyze"):
        with st.spinner("Analyzing sample..."):
            status, confidence = predict_spam(sample_messages[selected_sample], model, tfidf, feature_cols)
            
            st.text_area("Sample Text:", value=sample_messages[selected_sample], height=100, disabled=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                if "SPAM" in status:
                    st.error(f"**Result:** {status}")
                else:
                    st.success(f"**Result:** {status}")
            
            with col2:
                st.metric(label="Confidence", value=f"{confidence:.2%}")

    # How it works section
    with st.expander("ℹ️ How does this work?"):
        st.markdown("""
        This spam detector uses a **Multinomial Naive Bayes** classifier that has been trained on thousands 
        of real email messages to distinguish between spam and legitimate (ham) messages.
        
        The algorithm analyzes your message using:
        - **Text content**: After cleaning and preprocessing
        - **TF-IDF vectors**: To capture word importance
        - **Special features**: Like capitalization ratio, punctuation count, etc.
        
        The model then calculates the probability that your message is spam based on patterns 
        learned during training.
        """)


if __name__ == "__main__":
    main()