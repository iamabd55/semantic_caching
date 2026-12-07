import json
import os
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import httpx
import streamlit as st


EVALUATION_PATH = Path(__file__).resolve().parents[1] / "evaluation" / "threshold_metrics.json"
GATEWAY_URL = os.getenv("GATEWAY_URL", "http://127.0.0.1:8000").rstrip("/")
OPENROUTER_MODEL = "particle-ai/particle-1:free"
PROVIDER_MODELS = {
    "Groq": "openai/gpt-oss-20b",
    "OpenRouter": OPENROUTER_MODEL,
    "Gateway default": OPENROUTER_MODEL,
}


def display_number(value, spec: str) -> str:
    return format(value, spec) if value is not None else "—"


def send_prompt(prompt: str, provider: str, model: str, tenant_id: str) -> dict:
    headers = {"X-Tenant-ID": tenant_id}
    if provider != "Gateway default":
        headers["X-Provider"] = provider.lower()

    started = perf_counter()
    response = httpx.post(
        f"{GATEWAY_URL}/v1/chat/completions",
        headers=headers,
        json={"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 256},
        timeout=httpx.Timeout(150, connect=3),
    )
    latency_ms = (perf_counter() - started) * 1000
    response.raise_for_status()
    answer = response.json()["choices"][0]["message"]["content"]
    if not isinstance(answer, str):
        raise ValueError("Invalid completion text")
    return {
        "answer": answer,
        "prompt": prompt,
        "model": model,
        "provider": response.headers.get("X-Provider", "—"),
        "cache": response.headers.get("X-Cache", "—"),
        "score": response.headers.get("X-Cache-Score"),
        "latency_ms": round(latency_ms, 2),
    }


def render_playground() -> None:
    st.subheader("Test the cache")
    st.caption("Send the same prompt twice to check for an exact hit. Try rephrasing it to test a semantic match.")
    provider = st.selectbox("Provider", list(PROVIDER_MODELS), key="playground_provider")
    with st.form("cache_playground"):
        model = st.text_input("Model ID", value=PROVIDER_MODELS[provider], key=f"playground_model_{provider}")
        prompt = st.text_area("Prompt", value="Explain cache hits in one sentence.", height=110)
        submitted = st.form_submit_button("Send prompt", type="primary")

    if submitted:
        if not prompt.strip() or not model.strip():
            st.warning("Enter a prompt and a model ID.")
        else:
            if "playground_tenant_id" not in st.session_state:
                st.session_state.playground_tenant_id = f"playground-{uuid4().hex}"
            try:
                with st.spinner("Waiting for the gateway…"):
                    result = send_prompt(prompt, provider, model.strip(), st.session_state.playground_tenant_id)
                st.session_state.playground_runs = [*st.session_state.get("playground_runs", [])[-1:], result]
            except httpx.HTTPStatusError as exc:
                request_id = exc.response.headers.get("X-Request-ID")
                st.error(f"Gateway returned HTTP {exc.response.status_code}. Check the provider, model, and gateway logs.")
                if request_id:
                    st.caption(f"Request ID · {request_id}")
            except httpx.RequestError:
                st.error("The gateway could not be reached or timed out. Check that it is running and verify GATEWAY_URL.")
            except (ValueError, KeyError, IndexError, TypeError):
                st.error("The gateway returned an unreadable completion.")

    if not (runs := st.session_state.get("playground_runs")):
        return

    latest = runs[-1]
    st.subheader("Last successful response")
    cache, latency, upstream = st.columns(3)
    cache.metric("Cache outcome", latest["cache"], border=True)
    latency.metric("Gateway round trip", f"{latest['latency_ms']:,.2f} ms", border=True)
    upstream.metric("Provider used", latest["provider"], border=True)
    if latest["score"] is not None:
        st.caption(f"Cache match score · {latest['score']}")
    with st.container(border=True):
        st.text(latest["answer"])

    if len(runs) == 2:
        st.subheader("Compare the last two runs")
        st.dataframe([
            {
                "Run": label,
                "Prompt": run["prompt"],
                "Model": run["model"],
                "Cache": run["cache"],
                "Round trip (ms)": run["latency_ms"],
            }
            for label, run in zip(("Previous", "Latest"), runs)
        ], hide_index=True, width="stretch")


def render_latency(metrics: dict) -> None:
    st.subheader("Latency")
    request = metrics.get("request_latency", {})
    stages = metrics.get("stage_latency", {})
    series = (
        ("All chat requests", request.get("overall", {})),
        ("Cache hits", request.get("cache_hits", {})),
        ("Cache misses", request.get("miss", {})),
        ("Upstream LLM attempts", stages.get("upstream", {})),
        ("Embedding", stages.get("embedding", {})),
        ("Qdrant", stages.get("qdrant", {})),
    )
    rows = [
        {
            "Operation": name,
            "Samples": stats.get("count", 0),
            "Average (ms)": stats.get("average_ms"),
            "P50 (ms)": stats.get("p50_ms"),
            "P95 (ms)": stats.get("p95_ms"),
        }
        for name, stats in series
    ]
    st.dataframe(rows, hide_index=True, width="stretch")
    if (limit := metrics.get("latency_sample_limit")) is not None:
        st.caption(f"Averages cover the process lifetime. P50 and P95 use up to the latest {limit:,} samples per operation.")


@st.fragment(run_every="5s")
def render_live_metrics() -> None:
    title, action = st.columns([4, 1], vertical_alignment="center")
    title.subheader("Gateway activity")
    action.button("Refresh now", width="stretch")
    try:
        response = httpx.get(f"{GATEWAY_URL}/metrics", timeout=3)
        response.raise_for_status()
        metrics = response.json()
        if not isinstance(metrics, dict) or "total_requests" not in metrics:
            raise ValueError("Invalid gateway metrics")
    except (httpx.HTTPError, ValueError):
        st.warning("Gateway metrics are unavailable. Start the gateway or check GATEWAY_URL.")
        return

    for card, (label, key, spec) in zip(st.columns(4), (
        ("Chat requests", "total_requests", ",d"),
        ("Cache hits", "cache_hits", ",d"),
        ("Cache misses", "cache_misses", ",d"),
        ("Cache hit rate", "cache_hit_rate", ".1%"),
    )):
        card.metric(label, display_number(metrics.get(key), spec), border=True)
    st.caption("Live metrics refresh every five seconds and reset when the gateway restarts.")
    if metrics["total_requests"] == 0:
        st.info("Send a request from the Prompt playground to populate live metrics.")
    threshold = display_number(metrics.get("similarity_threshold"), ".2f")
    st.caption(f"Active similarity threshold · {threshold}")

    render_latency(metrics)
    st.subheader("Cache savings")
    savings = metrics.get("cost_savings", {})
    calls, tokens, cost = st.columns(3)
    calls.metric("LLM calls avoided", display_number(savings.get("llm_calls_avoided"), ",d"), border=True)
    tokens.metric("Estimated tokens avoided", display_number(savings.get("estimated_tokens_avoided"), ",d"), border=True)
    estimate = savings.get("estimated_cost_avoided_usd")
    cost.metric("Estimated USD avoided", "—" if estimate is None else f"${estimate:,.8f}", border=True)
    st.caption(f"Usage available for {savings.get('cache_hits_with_token_usage', 0):,} hits · "
               f"Pricing available for {savings.get('priced_cache_hits', 0):,} hits")
    if estimate is None:
        st.caption("USD estimates appear after a cache hit with reported token usage and a configured model rate.")


def render_evaluation() -> None:
    st.subheader("Threshold evaluation")
    try:
        data = json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))
        recommended = data["optimal_threshold"]
        sweep = sorted(data["guarded_sweep"], key=lambda row: row["threshold"])
        comparison = {
            row["threshold"]: {field: row[field] for field in ("precision", "recall", "f1", "fp")}
            for row in sweep
        }
        if recommended not in comparison:
            raise ValueError("Recommended threshold is missing from the sweep")
    except (OSError, ValueError, TypeError, KeyError):
        st.warning("Evaluation results are unavailable. Run the threshold sweep to generate the results file.")
        return

    precision_floor = data.get("min_precision", 0.85)
    st.caption(f"Saved offline sweep with polarity guard · Recommended cutoff {recommended:.2f} "
               f"· Selection precision floor {precision_floor:.0%}")
    selected_threshold = st.selectbox(
        "Compare a threshold", list(comparison), index=list(comparison).index(recommended),
        format_func=lambda value: f"{value:.2f}", key="evaluation_threshold",
    )
    selected = comparison[selected_threshold]
    for card, (label, key, spec) in zip(st.columns(4), (
        ("Precision", "precision", ".1%"),
        ("Recall", "recall", ".1%"),
        ("F1 score", "f1", ".3f"),
        ("False positives", "fp", ",d"),
    )):
        card.metric(label, display_number(selected[key], spec), border=True)

    chart_rows = [{"Threshold": threshold, "Precision": row["precision"], "Recall": row["recall"], "F1": row["f1"]}
                  for threshold, row in comparison.items()]
    st.line_chart(chart_rows, x="Threshold", y=["Precision", "Recall", "F1"], color=["#4F46E5", "#087F8C", "#B45309"])
    st.dataframe(chart_rows, hide_index=True, width="stretch")


st.set_page_config(page_title="Semantic Cache Dashboard", layout="wide")
st.title("Semantic Cache Dashboard")
playground, live, evaluation = st.tabs(["Prompt playground", "Live gateway", "Threshold evaluation"])
with playground:
    render_playground()
with live:
    render_live_metrics()
with evaluation:
    render_evaluation()
