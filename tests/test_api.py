from fastapi.testclient import TestClient

from api import main
from src.model import GPT, Config
from src.tokenizer import Tokenizer


def test_endpoints(monkeypatch):
    t = Tokenizer()
    m = GPT(Config(1, 16, 2, 16, t.size)).eval()
    monkeypatch.setattr(main, "resources", lambda: (m, t))
    client = TestClient(main.app)
    assert client.get("/health").status_code == 200
    assert client.get("/model-info").json()["parameters"] == m.c.count()
    body = {"text": "Hi 🌊"}
    ids = client.post("/tokenize", json=body).json()
    assert client.post("/decode", json=ids).json() == body
    assert "continuation" in client.post("/generate", json=dict(**body, limit=4)).json()
    for bad in (
        {"k": -1},
        {"p": 0},
        {"limit": 999},
        {"text": "a" * 1025},
        {"temperature": -1},
    ):
        assert client.post("/generate", json=body | bad).status_code == 422
    assert client.post("/decode", json={"ids": [-1]}).status_code == 422
