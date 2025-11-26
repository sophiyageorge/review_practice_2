from train import train_model

def test_model():
    model = train_model()
    assert model is not None
    assert hasattr(model,"predict")
