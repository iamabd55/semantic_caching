from pathlib import Path

import httpx
from streamlit.testing.v1 import AppTest

from app.core.observability import GatewayMetrics, RequestTrace


DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def test_dashboard_shows_live_metrics_and_can_compare_thresholds(monkeypatch):
    metrics = GatewayMetrics({})
    metrics.record(RequestTrace(cache_status="miss"), 200, 300)
    metrics.record(RequestTrace(cache_status="exact_hit"), 200, 10)
    metrics.record(RequestTrace(cache_status="semantic_hit"), 200, 30)

    def get_metrics(url, *, timeout):
        return httpx.Response(200, json={**metrics.snapshot(), "similarity_threshold": 0.85},
                              request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", get_metrics)
    dashboard = AppTest.from_file(str(DASHBOARD)).run()
    assert not dashboard.exception
    values = {metric.label: metric.value for metric in dashboard.metric}
    assert values["Chat requests"] == "3"
    assert values["Cache hit rate"] == "66.7%"
    assert values["LLM calls avoided"] == "2"
    assert values["Estimated USD avoided"] == "—"
    latency = dashboard.dataframe[0].value.set_index("Operation")
    assert latency.loc["Cache hits", "P50 (ms)"] == 20
    assert latency.loc["Cache hits", "P95 (ms)"] == 29
    assert values["Precision"] == "88.9%"

    dashboard.selectbox(key="evaluation_threshold").select(0.90).run()
    assert not dashboard.exception
    values = {metric.label: metric.value for metric in dashboard.metric}
    assert values["Precision"] == "100.0%"
    assert values["False positives"] == "0"


def test_evaluation_remains_available_when_gateway_is_offline(monkeypatch):
    def offline(url, *, timeout):
        raise httpx.ConnectError("Connection refused")

    monkeypatch.setattr(httpx, "get", offline)
    dashboard = AppTest.from_file(str(DASHBOARD)).run()
    assert not dashboard.exception
    assert "unavailable" in dashboard.warning[0].value
    assert dashboard.selectbox(key="evaluation_threshold").value == 0.75


def test_playground_submits_on_click_and_compares_cache_outcomes(monkeypatch):
    requests = []

    def get_metrics(url, *, timeout):
        return httpx.Response(200, json=GatewayMetrics({}).snapshot(), request=httpx.Request("GET", url))

    def post_prompt(url, *, headers, json, timeout):
        requests.append((url, headers, json))
        if len(requests) == 3:
            return httpx.Response(502, request=httpx.Request("POST", url), headers={"X-Request-ID": "test-error"})
        outcome = "HIT-EXACT" if len(requests) == 2 else "MISS"
        return httpx.Response(
            200, request=httpx.Request("POST", url), headers={"X-Provider": headers["X-Provider"], "X-Cache": outcome},
            json={"choices": [{"message": {"content": "A hit reuses a cached response."}}]},
        )

    monkeypatch.setenv("GATEWAY_URL", "http://gateway.test")
    monkeypatch.setattr(httpx, "get", get_metrics)
    monkeypatch.setattr(httpx, "post", post_prompt)
    dashboard = AppTest.from_file(str(DASHBOARD)).run()
    assert requests == []

    def submit():
        next(button for button in dashboard.button if button.label == "Send prompt").click().run()
        assert not dashboard.exception

    dashboard.text_area[0].set_value("  How does the cache help?  ")
    submit()
    assert requests[0][0] == "http://gateway.test/v1/chat/completions"
    assert requests[0][1]["X-Provider"] == "groq"
    assert requests[0][2]["messages"][0]["content"] == "  How does the cache help?  "
    assert {metric.label: metric.value for metric in dashboard.metric}["Cache outcome"] == "MISS"
    assert any(answer.value == "A hit reuses a cached response." for answer in dashboard.text)

    submit()
    assert requests[0] == requests[1]
    assert {metric.label: metric.value for metric in dashboard.metric}["Cache outcome"] == "HIT-EXACT"
    comparison = dashboard.dataframe[0].value
    assert comparison["Cache"].tolist() == ["MISS", "HIT-EXACT"]
    assert (comparison["Round trip (ms)"] >= 0).all()

    submit()
    assert "502" in dashboard.error[0].value
    assert {metric.label: metric.value for metric in dashboard.metric}["Cache outcome"] == "HIT-EXACT"

    dashboard.selectbox(key="playground_provider").select("OpenRouter").run()
    assert dashboard.text_input[0].value == "particle-ai/particle-1:free"
    assert len(requests) == 3
    submit()
    assert requests[-1][1]["X-Provider"] == "openrouter"
    assert requests[-1][2]["model"] == "particle-ai/particle-1:free"
