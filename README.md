# Spam Mail Checker

A machine learning-powered application to detect spam emails using advanced text processing techniques and a Naive Bayes classifier.

## 🚀 Features

- **High Accuracy**: Achieves ~97.76% accuracy in spam detection
- **Advanced Feature Engineering**: Combines text content analysis with special features like capitalization ratios, punctuation counts, and more
- **Interactive Web Interface**: Built with Streamlit for easy user interaction
- **Detailed Analysis**: Shows extracted features that contribute to the spam/ham decision
- **Real-time Prediction**: Instantly classify email messages as spam or legitimate

## 🛠️ Tech Stack

- **Python** - Core language
- **Scikit-learn** - Machine learning algorithms
- **NLTK** - Text preprocessing and tokenization
- **Pandas** - Data manipulation
- **NumPy** - Numerical computations
- **Streamlit** - Web interface
- **Matplotlib/Seaborn** - Data visualization
- **TfidfVectorizer** - Text vectorization technique

## 📊 Methodology

The spam detection model uses a combination of techniques:

1. **Text Preprocessing**:
   - Lowercasing
   - URL removal
   - Punctuation and digits removal
   - Stop words filtering
   - Stemming

2. **Feature Engineering**:
   - Text-based features (length, word count, etc.)
   - Special pattern features (caps ratio, exclamation marks, currency symbols, etc.)
   - TF-IDF vectorization for content analysis

3. **Model Training**:
   - Multinomial Naive Bayes classifier
   - Combined sparse (text) and dense (structural) features

## 📁 Project Structure

```
SpamMailChecker/
│
├── spam.py              # Main training script
├── app.py               # Streamlit web application
├── spam_model.pkl       # Trained model (will be generated)
├── tfidf_vectorizer.pkl # TF-IDF vectorizer (will be generated)
├── feature_columns.pkl  # Feature column names (will be generated)
├── requirements.txt     # Python dependencies
├── README.md           # Documentation
├── LICENSE             # MIT License
└── .gitignore          # Git ignore rules
```

## 🚦 Getting Started

### Prerequisites

- Python 3.8+
- Pip package manager

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/SpamMailChecker.git
   cd SpamMailChecker
   ```

2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Download the dataset:
   - Obtain the `spam.csv` dataset (typically contains SMS messages labeled as spam/ham)
   - Place it in the project root directory

### Usage

#### Train the model and generate visualizations:
```bash
python spam.py
```

This will:
- Load the dataset
- Perform feature engineering
- Train the model
- Generate evaluation metrics
- Save the trained model files
- Create visualization plots

#### Run the web application:
```bash
streamlit run app.py
```

The web app will be available at `http://localhost:8501` (or similar port).

## 📈 Model Performance

- **Accuracy**: ~97.76%
- **Precision**: ~96.27%
- **Recall**: ~86.58%
- **F1-Score**: ~91.17%
- **ROC-AUC**: ~97.24%

## 💡 Code Quality

The codebase has been designed with the following principles:
- **Readable**: Well-commented and documented functions
- **Modular**: Separated concerns between data processing, model training, and UI
- **Efficient**: Optimized feature extraction and caching for web app
- **Maintainable**: Clear function signatures and consistent style

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, open an issue first to discuss what you would like to change.

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Based on the classic SMS Spam Collection Dataset
- Inspired by various NLP and text classification techniques