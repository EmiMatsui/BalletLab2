from fastapi.testclient import TestClient

from app import __version__


def test_health_returns_expected_contract(client: TestClient) -> None:
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "balletlab-backend",
        "version": __version__,
    }


def test_health_is_documented_in_openapi(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()

    assert "/api/v1/health" in schema["paths"]


def test_health_rejects_unsupported_method(client: TestClient) -> None:
    assert client.post("/api/v1/health").status_code == 405


def test_non_local_host_header_is_rejected(client: TestClient) -> None:
    response = client.get("/api/v1/health", headers={"host": "attacker.example"})

    assert response.status_code == 400


def test_cross_origin_reads_are_not_granted(client: TestClient) -> None:
    response = client.get("/api/v1/health", headers={"origin": "https://attacker.example"})

    assert "access-control-allow-origin" not in response.headers
