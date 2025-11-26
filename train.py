from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
import joblib

def train_model():
    data = fetch_california_housing()
    X,y = data.data,data.target

    model = LinearRegression()
    model.fit(X,y)
    joblib.dump(model,"model.pkl")

    return model

if __name__ == "__main__":
    model = train_model()

    