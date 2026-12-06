def test_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "service" in response.json()

def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_invalid_payload_is_rejected(client):
    response = client.post("/api/v1/predict", json={"city": "Lagos"})
    assert response.status_code == 422
