"""AI Co-Pilot advisory layer combining TreeSHAP evidence with rule-based or LLM guidance."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any


def classify_failure_risk(closed_score: float) -> tuple[str, str]:
    """Map the uncalibrated 'closed' score to a qualitative risk tier."""
    if closed_score >= 0.35:
        return "High Risk", "🔴"
    if closed_score >= 0.20:
        return "Moderate Risk", "🟠"
    return "Low Risk", "🟢"


def generate_rule_based_advice(
    inputs: dict[str, Any],
    explanation: dict[str, Any],
) -> dict[str, Any]:
    """Generate structured founder/analyst recommendations from model outputs & TreeSHAP."""
    probs = explanation["probabilities"]
    predicted = max(probs, key=probs.get)
    closed_score = probs.get("closed", 0.0)
    risk_tier, risk_emoji = classify_failure_risk(closed_score)

    feats = explanation.get("engineered_features", {})
    shap_closed = explanation["shap_by_class"].get("closed")
    shap_pred = explanation["shap_by_class"].get(predicted)

    risk_drivers: list[str] = []
    protective_drivers: list[str] = []
    if shap_closed is not None:
        pos = shap_closed[shap_closed["shap_value"] > 0].head(3)
        neg = shap_closed[shap_closed["shap_value"] < 0].head(3)
        for _, r in pos.iterrows():
            risk_drivers.append(f"**{r['label']}** (+{r['shap_value']:.3f} log-odds toward `closed`)")
        for _, r in neg.iterrows():
            protective_drivers.append(f"**{r['label']}** ({r['shap_value']:.3f} log-odds away from `closed`)")

    recommendations: list[str] = []
    funding = inputs.get("funding_total_usd")
    rounds = inputs.get("funding_rounds") or 0
    time_to_first = feats.get("time_to_first_funding")
    n_cats = feats.get("number_of_categories")

    if funding is None or funding == 0:
        recommendations.append(
            "**Clarify capital runway:** No funding amount was provided (or total funding is $0). "
            "In historical Crunchbase records, startups without reported external funding show much higher uncertainty."
        )
    elif funding < 500_000:
        recommendations.append(
            "**Extend runway & focus on early traction:** Reported total funding is below $500K. "
            "Prioritize product-market fit milestones before raising a larger seed/Series A round."
        )
    elif rounds <= 1:
        recommendations.append(
            "**Plan follow-on financing early:** The startup currently has only 1 funding round. "
            "Startups that sustain multiple follow-on rounds historically exhibit stronger survival/acquisition rates."
        )
    else:
        recommendations.append(
            "**Maintain capital efficiency across rounds:** With multiple rounds raised, monitor burn rate "
            "relative to stage benchmarks so follow-on rounds stay achievable."
        )

    if time_to_first is not None and not (isinstance(time_to_first, float) and time_to_first != time_to_first):
        months = time_to_first / 30.44
        if months > 36:
            recommendations.append(
                f"**Accelerate funding cadence:** Time to first funding was ~{months:.0f} months. "
                "Long gaps without milestone funding can increase closure risk unless offset by organic revenue."
            )

    if n_cats is None or (isinstance(n_cats, float) and n_cats != n_cats):
        recommendations.append(
            "**Define clear market positioning:** Add primary market categories (e.g. `Software|SaaS`) "
            "to benchmark against peer startups more accurately."
        )
    elif n_cats == 1:
        recommendations.append(
            "**Evaluate adjacent market expansion:** Single-category positioning can focus GTM early on, "
            "while expanding into 2–3 complementary verticals often correlates with higher acquisition interest."
        )

    if inputs.get("country_code") in (None, "", "UNKNOWN"):
        recommendations.append(
            "**Specify geographic market:** Country/region strongly affects historical funding ecosystems; "
            "provide a 3-letter country code (e.g., `USA`, `GBR`, `EGY`) for sharper context."
        )

    if shap_pred is not None and predicted != "closed":
        top_pred = shap_pred.head(2)["label"].tolist()
        summary = (
            f"The startup's profile most closely resembles **{predicted.upper()}** companies "
            f"(indicator score `{probs[predicted]:.1%}`), driven primarily by {', '.join(top_pred)}. "
            f"Closure risk indicator is **{risk_tier}** (`{closed_score:.1%}`)."
        )
    else:
        summary = (
            f"The model flags elevated similarity to historically **CLOSED** startups "
            f"(risk tier: **{risk_tier}**, score `{closed_score:.1%}`)."
        )

    return {
        "risk_tier": risk_tier,
        "risk_emoji": risk_emoji,
        "summary": summary,
        "risk_drivers": risk_drivers,
        "protective_drivers": protective_drivers,
        "recommendations": recommendations,
    }


def ask_llm_copilot(
    *,
    provider: str,
    api_key: str,
    question: str,
    inputs: dict[str, Any],
    explanation: dict[str, Any],
) -> str:
    """Call Gemini or OpenAI REST API using stdlib urllib (no extra package dependency)."""
    probs = explanation["probabilities"]
    shap_closed = explanation["shap_by_class"]["closed"].head(6)[["label", "shap_value"]].to_dict("records")
    predicted = max(probs, key=probs.get)
    shap_pred = explanation["shap_by_class"][predicted].head(6)[["label", "shap_value"]].to_dict("records")

    prompt = (
        "You are an objective AI Startup Co-Pilot & Risk Analyst. "
        "Note that model scores are uncalibrated historical Crunchbase (~2015) risk indicators, not guaranteed forecasts.\n\n"
        f"Startup Inputs: {json.dumps(inputs, default=str)}\n"
        f"Model Scores: {json.dumps(probs)}\n"
        f"Top TreeSHAP Drivers for Predicted Class ({predicted}): {json.dumps(shap_pred)}\n"
        f"Top TreeSHAP Drivers for Closure Risk (closed): {json.dumps(shap_closed)}\n\n"
        f"User Question / Request: {question}\n"
        "Respond concisely with: (1) Key interpretation of the SHAP drivers, (2) Main risks, "
        "and (3) 3 practical next steps."
    )

    if provider == "Gemini":
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-2.5-flash:generateContent?key={api_key}"
        )
        payload = {"contents": [{"parts": [{"text": prompt}]}]}
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["candidates"][0]["content"]["parts"][0]["text"]

    if provider == "OpenAI":
        url = "https://api.openai.com/v1/chat/completions"
        payload = {
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.4,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]

    raise ValueError(f"Unsupported provider: {provider}")
