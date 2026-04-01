# 🔒 Hybrid Spam Email Classifier

A friendly web interface for detecting spam emails using a hybrid machine learning model.

## 🌟 Features

- **AI-Powered Detection**: Uses a Voting Ensemble model with 98.56% accuracy
- **Hybrid Feature Extraction**: Combines Bag of Words and TF-IDF features
- **Real-time Analysis**: Instant predictions with confidence scores
- **User-friendly Interface**: Beautiful, responsive web design
- **Sample Emails**: Test with pre-loaded spam/ham examples

## 📊 Model Performance

| Metric | Score |
|--------|-------|
| Accuracy | 98.56% |
| Precision | 98.83% |
| Recall | 90.37% |
| F1 Score | 94.41% |

## 🚀 Quick Start

### 1. Install Dependencies

```bash
cd /Users/lychungheang/Downloads/Project1
pip install -r requirements.txt
```

### 2. Run the Web App

```bash
python3 app.py
```

### 3. Open in Browser

Navigate to: `http://localhost:5000`

## 📁 Project Structure

```
Project1/
├── app.py                      # Flask web application
├── hybrid_spam_classifier.py   # Model training script
├── best_hybrid_model.pkl       # Trained model (auto-generated)
├── requirements.txt            # Python dependencies
├── templates/
│   └── index.html             # Web interface
├── spam.csv.xls               # Dataset
└── hybrid_model_results.png   # Performance visualization
```

## 🎮 How to Use

1. **Paste an email** in the text box
2. Click **"Analyze Email"** to check if it's spam
3. Or click **"Load Spam Sample"** / **"Load Ham Sample"** for examples
4. View the result with confidence scores

## 🤖 Model Details

- **Best Model**: Voting Ensemble (Soft)
- **Base Classifiers**: Multinomial NB, Logistic Regression, Random Forest, SVM
- **Features**: 10,000 hybrid features (5,000 BOW + 5,000 TF-IDF)
- **Preprocessing**: Lowercasing, stemming, stopword removal

## 📈 Models Evaluated

1. Voting Ensemble (Soft) - 98.56% 🏆
2. Bernoulli Naive Bayes - 98.48%
3. MLP Classifier - 98.41%
4. Stacking Ensemble - 98.41%
5. Voting Ensemble (Hard) - 98.19%
6. Logistic Regression - 97.91%
7. SVM - 97.62%
8. Random Forest - 97.40%

## 🔧 Technologies Used

- **Backend**: Flask
- **ML**: Scikit-learn, NLTK, NumPy, Pandas
- **Frontend**: HTML5, CSS3, JavaScript
- **Visualization**: Matplotlib, Seaborn

## 📝 License

This project is for educational purposes.

## 👨‍💻 Author

Spam Email Classifier Project

