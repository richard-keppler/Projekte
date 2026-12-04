import json
import os

import pytest
from fastapi.testclient import TestClient

from app.main import app

SAMPLE_REQUEST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sample-request.json")


@pytest.fixture(scope="module")
def client():
    # the with block runs the lifespan, so the model gets loaded
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def trip():
    with open(SAMPLE_REQUEST) as f:
        return json.load(f)


def test_health_check(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict(client, trip):
    response = client.post("/predict", json=trip)
    assert response.status_code == 200
    duration = response.json()["predicted_duration_minutes"]
    assert isinstance(duration, float)
    assert 1 <= duration <= 60


def test_longer_trip_takes_longer(client, trip):
    short = client.post("/predict", json={**trip, "trip_distance": 1.0}).json()
    long = client.post("/predict", json={**trip, "trip_distance": 15.0}).json()
    assert long["predicted_duration_minutes"] > short["predicted_duration_minutes"]


@pytest.mark.parametrize("field, value", [
    ("PULocationID", 0),
    ("DOLocationID", 266),
    ("trip_distance", 0),
    ("trip_distance", -3.2),
    ("trip_distance", 150),
    ("tpep_pickup_datetime", "not a date"),
])
def test_predict_invalid_values(client, trip, field, value):
    response = client.post("/predict", json={**trip, field: value})
    assert response.status_code == 422


def test_predict_missing_field(client, trip):
    del trip["trip_distance"]
    response = client.post("/predict", json=trip)
    assert response.status_code == 422
