from flask import Flask, request, render_template
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# ---------------------------------------
# Create Flask App
# ---------------------------------------
app = Flask(__name__)

# ---------------------------------------
# Load Data & Train Model
# ---------------------------------------
def train_model():

    # Load dataset
    ads = pd.read_csv("Social_Network_Ads.csv")

    # Encode Gender
    ads['Gender'] = ads['Gender'].map({'Male': 1, 'Female': 0})

    # Features & Target
    X = ads.drop(['User ID', 'Purchased'], axis=1)
    y = ads['Purchased']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=2
    )

    # Create Pipeline (Scaler + RandomForest)
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', RandomForestClassifier(random_state=42))
    ])

    # Train
    pipeline.fit(X_train, y_train)

    # Evaluate
    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    return pipeline, accuracy


model, accuracy = train_model()

# ---------------------------------------
# Routes
# ---------------------------------------
@app.route("/")
def index():
    return render_template("index.html", accuracy=round(accuracy, 3))


@app.route("/predict", methods=["POST"])
def predict():

    gender = int(request.form['gender'])
    age = int(request.form['age'])
    salary = int(request.form['salary'])

    input_df = pd.DataFrame({
        'Gender': [gender],
        'Age': [age],
        'EstimatedSalary': [salary]
    })

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    if prediction == 1:
        result = f"Purchased (Probability: {probability:.2f})"
    else:
        result = f"Not Purchased (Probability: {probability:.2f})"

    return render_template("index.html",
                           prediction=result,
                           accuracy=round(accuracy, 3))


# ---------------------------------------
# Run App
# ---------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
