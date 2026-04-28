from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
import numpy as np

# Initialize the model and dataset globally
model = DecisionTreeClassifier(random_state=42)
iris = load_iris()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Train the Decision Tree on the iris dataset at startup
    X, y = iris.data, iris.target
    model.fit(X, y)
    yield # Server runs while yielded
    # Add shutdown logic here if needed

# Create the FastAPI instance
app = FastAPI(lifespan=lifespan)

@app.get("/health")
def health_check():
    """Health check endpoint to verify the API is running."""
    return {"status": "ok"}

@app.get("/predict")
def predict(sl: float, sw: float, pl: float, pw: float):
    """
    Predicts the iris class based on sepal and petal measurements.
    """
    try:
        # Format the query parameters into a 2D numpy array for sklearn
        features = np.array([[sl, sw, pl, pw]])
        
        # Get the prediction index and corresponding class name
        pred_idx = model.predict(features)[0]
        class_name = iris.target_names[pred_idx]
        
        return {
            "prediction": int(pred_idx),
            "class_name": str(class_name)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))