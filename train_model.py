import pandas as pd, re, nltk, joblib
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report

nltk.download('stopwords', quiet=True)

# Load data
df = pd.read_csv("./data/youtoxic_english_1000.csv")
df.columns = df.columns.str.lower()

# clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

# remote stopwords
stop_words = set(stopwords.words('english'))
df['cleaned_text'] = df['text'].apply(clean_text)
df['cleaned_text'] = df['cleaned_text'].apply(
    lambda x: ' '.join([w for w in x.split() if w not in stop_words])
)

# TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df['cleaned_text'])

# Multi-label target
label_cols = ['istoxic','isabusive','isthreat','isprovocative','isobscene',
              'ishatespeech','isracist','isnationalist','issexist',
              'ishomophobic','isreligioushate','isradicalism']
y = df[label_cols]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model: TF-IDF + Multinomial Naive Bayes (One-vs-Rest)
model = OneVsRestClassifier(MultinomialNB())
model.fit(X_train, y_train)

# Save
joblib.dump(model, 'model.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')

# Evaluate
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred, target_names=label_cols))

