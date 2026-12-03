from fastapi.testclient import TestClient

import app as app_module


def test_health_and_home():
    client = TestClient(app_module.app)
    assert client.get("/health").json()["status"] == "ok"
    page = client.get("/")
    assert page.status_code == 200
    assert "ML &amp; DL Q&amp;A Assistant" in page.text or "ML & DL Q&A Assistant" in page.text


def test_predict_uses_pipeline(monkeypatch):
    captured = {}

    def fake_predict(**kwargs):
        captured.update(kwargs)
        return {"question": kwargs["question"], "answer": "An answer.", "level": "Beginner", "style": "brief", "latency_seconds": 0.1, "model": {"base_model": "test", "fine_tuned": True}}

    monkeypatch.setattr(app_module.predictor, "predict", fake_predict)
    client = TestClient(app_module.app)
    response = client.post("/predict", json={"question": "What is dropout?", "level": "Beginner"})
    assert response.status_code == 200
    assert response.json()["answer"] == "An answer."
    assert captured["question"] == "What is dropout?"


def test_predict_validation():
    client = TestClient(app_module.app)
    assert client.post("/predict", json={"question": ""}).status_code == 422
    assert client.post("/predict", json={"question": "What?", "temperature": 5}).status_code == 422
