# Iris Species Classifier

A neural network built with TensorFlow/Keras that predicts the Iris flower species from its measurements. The model is trained in a notebook and used through a Streamlit UI.

## Files

1. notebook.ipynb : data preprocessing, model training and evaluation
2. iris_ui.py : Streamlit app for live predictions
3. iris_model.keras, scaler.pkl, encoder.pkl : saved model, scaler and label encoder
4. Iris.csv : dataset

## Model

Input layer with 4 features, two Dense layers with 64 units and ReLU, and an output layer with 3 units and Softmax. Optimizer is Adam and loss is categorical crossentropy.

## How to run

```
pip install streamlit joblib tensorflow scikit-learn pandas
streamlit run iris_ui.py
```

## Usage

Move the sliders to set sepal and petal measurements, then click Predict to see the predicted species and class probabilities.
