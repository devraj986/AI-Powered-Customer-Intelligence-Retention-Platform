
import pytest

from app import app


@pytest.fixture
def client():
    app.config["TESTING"] = True

    with app.test_client() as test_client:
        yield test_client


def test_dashboard(client):
    response = client.get("/")
    assert response.status_code == 200


def test_prediction_page(client):
    response = client.get("/predict")
    assert response.status_code == 200


def test_customer_analysis(client):
    response = client.get("/analysis")
    assert response.status_code == 200


def test_model_performance(client):
    response = client.get("/performance")
    assert response.status_code == 200


def test_customer_insights(client):
    response = client.get("/customer-insights")
    assert response.status_code == 200
