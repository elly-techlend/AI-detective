from flask import Flask, request, render_template
import pickle

app = Flask(__name__)

# Load model and vectorizer
model = pickle.load(open('threat_model.pkl', 'rb'))
vectorizer = pickle.load(open('tfidf_vectorizer.pkl', 'rb'))

@app.route('/', methods=['GET', 'POST'])
def home():
    prediction = None
    confidence = None
    comment = None

    if request.method == 'POST':
        comment = request.form['comment']

        vect = vectorizer.transform([comment])

        pred = model.predict(vect)[0]
        prob = model.predict_proba(vect)[0]

        confidence = round(max(prob) * 100, 2)

        prediction = 'Threat' if pred == 1 else 'Safe'

    return render_template(
        'index.html',
        prediction=prediction,
        confidence=confidence,
        comment=comment
    )

if __name__ == '__main__':
    app.run(debug=True)
