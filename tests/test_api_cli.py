"""Integration and concurrency tests for FastAPI endpoints, UI, and CLI."""

from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from api import app
from cli import app as cli_app

client = TestClient(app)
runner = CliRunner()


def _sample_term_sheet_payload() -> dict[str, object]:
    return {
        "bond_id": "API_TEST_BOND",
        "face_value": "100",
        "coupon_rate": "0.06",
        "frequency": 2,
        "issue_date": "2025-01-15",
        "maturity_date": "2030-01-15",
        "day_count": "30/360_US",
        "business_day_convention": "MODIFIED_FOLLOWING",
        "calendar_id": "US_SIFMA",
    }


def test_api_health_ui_and_pricing_endpoints() -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    ui_resp = client.get("/")
    assert ui_resp.status_code == 200
    assert "Yubi High-Precision Bond Pricing" in ui_resp.text

    ts = _sample_term_sheet_payload()
    cf_resp = client.post("/cashflows", json=ts)
    assert cf_resp.status_code == 200
    assert cf_resp.json()["count"] == 10

    price_resp = client.post(
        "/price",
        json={"term_sheet": ts, "settlement_date": "2025-04-15", "yield_to_maturity": "0.055"},
    )
    assert price_resp.status_code == 200
    clean_px = price_resp.json()["clean_price"]

    yield_resp = client.post(
        "/yield",
        json={"term_sheet": ts, "settlement_date": "2025-04-15", "price": clean_px},
    )
    assert yield_resp.status_code == 200
    assert abs(float(yield_resp.json()["yield_to_maturity"]) - 0.055) < 1e-9

    risk_resp = client.post(
        "/risk",
        json={"term_sheet": ts, "settlement_date": "2025-04-15", "yield_to_maturity": "0.055"},
    )
    assert risk_resp.status_code == 200
    assert float(risk_resp.json()["modified_duration"]) > 0

    el_resp = client.post(
        "/elasticity",
        json={
            "simulate": {"n": 50, "true_elasticity": -2.2, "seed": 42},
            "min_price": "92",
            "max_price": "108",
            "unit_cost": "65",
            "term_sheet": ts,
            "settlement_date": "2025-04-15",
        },
    )
    assert el_resp.status_code == 200
    el_data = el_resp.json()
    assert el_data["ci_lower"] <= -2.2 <= el_data["ci_upper"]
    assert el_data["optimal_yield"] is not None


def test_api_domain_errors_and_concurrent_thread_safety() -> None:
    bad_ts = _sample_term_sheet_payload()
    bad_ts["maturity_date"] = "2024-01-15"
    bad_resp = client.post("/cashflows", json=bad_ts)
    assert bad_resp.status_code == 422
    assert bad_resp.json()["error"] == "ValidationError"

    # Concurrent requests across threads should produce identical deterministic outputs
    ts = _sample_term_sheet_payload()

    def call_once(i: int) -> str:
        r = client.post(
            "/price",
            json={
                "term_sheet": {**ts, "bond_id": f"CONC_{i % 4}"},
                "settlement_date": "2025-04-15",
                "yield_to_maturity": "0.055",
            },
        )
        assert r.status_code == 200
        return str(r.json()["dirty_price"])

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(call_once, range(40)))
    assert len(set(results)) == 1


def test_cli_commands_and_demo() -> None:
    res_price = runner.invoke(cli_app, ["price", "--ytm", "0.055"])
    assert res_price.exit_code == 0
    assert "clean_price" in res_price.stdout

    res_el = runner.invoke(cli_app, ["elasticity", "--trades-csv", "data/sample/trades.csv"])
    assert res_el.exit_code == 0
    assert "optimal_price" in res_el.stdout

    res_demo = runner.invoke(cli_app, ["demo", "--skip-tests"])
    assert res_demo.exit_code == 0
    assert "Total End-to-End Demo Runtime" in res_demo.stdout
