from flask import Flask, request, render_template, redirect, url_for
import pickle
import re

app = Flask(__name__)

# ===============================
# Load Model and Vectorizer
# ===============================

model = pickle.load(open('models/threat_model.pkl', 'rb'))
vectorizer = pickle.load(open('models/tfidf_vectorizer.pkl', 'rb'))

# ===============================
# Prediction History Storage
# ===============================

history = []

# ===============================
# Text Preprocessing
# ===============================

def preprocess_text(text):

    text = str(text)

    text = text.lower()

    text = re.sub(r'[^a-zA-Z\s]', ' ', text)

    text = re.sub(r'\s+', ' ', text).strip()

    return text


# ===============================
# Main Route
# ===============================

@app.route('/', methods=['GET', 'POST'])
def home():

    prediction = None
    confidence = None
    comment = None

    if request.method == 'POST':

        # CLEAR HISTORY BUTTON
        if 'clear_history' in request.form:
            history.clear()
            return redirect(url_for('home'))

        comment = request.form['comment']

        processed_text = preprocess_text(comment)

        vect = vectorizer.transform([processed_text])

        pred = model.predict(vect)[0]

        prob = model.predict_proba(vect)[0]

        confidence = round(max(prob) * 100, 2)

        if pred == 1:
            prediction = "Threat Detected 🚨"
        else:
            prediction = "Safe Message ✅"

        # Save to history
        history.append({
            "comment": comment,
            "prediction": prediction,
            "confidence": confidence
        })

        # Keep last 10 only
        if len(history) > 10:
            history.pop(0)

    return render_template(
        'index.html',
        prediction=prediction,
        confidence=confidence,
        comment=comment,
        history=history
    )


if __name__ == '__main__':
    app.run(debug=True)
