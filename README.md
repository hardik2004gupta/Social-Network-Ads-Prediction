# 📊 Social Network Ads Purchase Prediction

## 📌 Project Overview

This project predicts whether a user will purchase a product based on
social network advertisement data.

The application is built using:

-   Machine Learning (Scikit-learn)
-   Flask (Backend)
-   HTML + Bootstrap (Frontend)

The model is trained using multiple classifiers and the best-performing
model is deployed via a Flask web application.

------------------------------------------------------------------------

## 🧠 Machine Learning Workflow

1.  Data Collection (Social_Network_Ads.csv)
2.  Data Cleaning & Preprocessing
3.  Encoding Categorical Features (Gender)
4.  Train-Test Split (80-20)
5.  Feature Scaling (StandardScaler)
6.  Model Training using:
    -   Logistic Regression
    -   Decision Tree
    -   Random Forest
    -   Gaussian Naive Bayes
7.  Model Evaluation using Accuracy Score
8.  Deployment using Flask

------------------------------------------------------------------------

## 📊 Dataset Features

-   User ID (Removed during training)
-   Gender (Encoded: Male = 1, Female = 0)
-   Age
-   Estimated Salary
-   Purchased (Target Variable)

------------------------------------------------------------------------

## 🚀 Tech Stack

-   Python
-   Pandas
-   NumPy
-   Scikit-learn
-   Flask
-   HTML
-   Bootstrap

------------------------------------------------------------------------

## 📁 Project Structure

    Social-Network-Ads-App/
    │
    ├── app.py
    ├── Social_Network_Ads.csv
    │
    └── templates/
        └── index.html

------------------------------------------------------------------------

## ▶️ How to Run the Project

### 1️⃣ Install Dependencies

``` bash
pip install flask pandas scikit-learn numpy
```

### 2️⃣ Run the Application

``` bash
python app.py
```

### 3️⃣ Open in Browser

Go to:

http://127.0.0.1:5000

------------------------------------------------------------------------

## 📈 Model Performance

The Random Forest Classifier achieved the highest accuracy among the
tested models.

Evaluation Metric Used: - Accuracy Score

------------------------------------------------------------------------

## 🔮 Future Improvements

-   Add Confusion Matrix visualization
-   Add ROC Curve
-   Add Cross-Validation
-   Add Hyperparameter Tuning
-   Save model using Pickle instead of training at runtime
-   Dockerize application
-   Deploy on Render / AWS

------------------------------------------------------------------------

## 👨‍💻 Author

Hardik Gupta\
B.Tech Electronics Engineering (VLSI Design & Technology)\
Machine Learning & MLOps Enthusiast

------------------------------------------------------------------------

If you found this project helpful, consider giving it a ⭐ on GitHub.
