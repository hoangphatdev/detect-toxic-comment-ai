from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load model và vectorizer
model = joblib.load('model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

# Danh sách các nhãn (phải khớp với khi train)
label_cols = ['IsToxic','IsAbusive','IsThreat','IsProvocative','IsObscene',
              'IsHatespeech','IsRacist','IsNationalist','IsSexist',
              'IsHomophobic','IsReligiousHate','IsRadicalism']

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    text = request.form['comment']

    # Vector hóa input
    vec = vectorizer.transform([text])

    # Dự đoán multi-label
    preds = model.predict(vec)[0]

    # Kết hợp nhãn + giá trị
    result = {label_cols[i]: bool(preds[i]) for i in range(len(label_cols))}

    return render_template('index.html', prediction=result, text=text)

if __name__ == '__main__':
    app.run(debug=True)

