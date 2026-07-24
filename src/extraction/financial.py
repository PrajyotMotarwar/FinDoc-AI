import json, re
from typing import Any

def heuristic_extract(text: str) -> dict[str, Any]:
    lines=[x.strip() for x in text.splitlines() if x.strip()]
    amounts=re.findall(r"(?:[$€£]?\s?\d[\d,]*(?:\.\d{1,2})?)", text)
    return {"company": lines[0] if lines else "", "statement": "Financial document", "period": "", "rows": [{"label":"Detected numeric values", "current_period": amounts[0] if amounts else "", "prior_period": amounts[1] if len(amounts)>1 else "", "confidence":"heuristic"}]}

def extract_financial(text: str, provider: str="none") -> dict[str, Any]:
    # Deterministic local fallback keeps the application useful without an API key.
    return heuristic_extract(text)

def chart_extract(text: str) -> dict[str, Any]:
    lowered = text.lower()
    chart_type = next((kind for kind in ("bar", "line", "pie", "area", "scatter") if kind in lowered), "unknown")
    numbers = re.findall(r"-?\d+(?:\.\d+)?", text)
    values = [float(value) for value in numbers[:30]]
    trend = "unknown"
    if len(values) >= 2:
        trend = "increasing" if values[-1] > values[0] else "decreasing" if values[-1] < values[0] else "flat"
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return {"chart_type": chart_type, "trend": trend, "x_axis": lines[0] if lines else "", "y_axis": lines[1] if len(lines) > 1 else "", "approximate_values": values, "evidence": text[:500]}

def to_json(data: dict[str, Any]) -> str: return json.dumps(data, indent=2)
