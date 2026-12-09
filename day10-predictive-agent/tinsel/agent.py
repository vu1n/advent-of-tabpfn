"""Tinsel: an LLM agent that answers questions about one table, and hands the prediction questions to TabPFN-4.

    python -m tinsel.agent data/telco.csv "Which current customers are most likely to leave?"

The LLM (Claude through OpenRouter by default) must first call `route` to say whether the question is a
lookup, a prediction or ambiguous, and why. Lookups are answered with `sql`; predictions with `predict`,
which runs TabPFN-4 and returns uncertainty, a holdout check and feature importance."""
from __future__ import annotations

import json
import os
import sys
import time

import re

import httpx

from .tools import Table

BASE_URL = os.environ.get("TINSEL_BASE_URL", "https://openrouter.ai/api/v1")
API_KEY = os.environ.get("TINSEL_API_KEY") or os.environ.get("OPENROUTER_API_KEY", "")
MODEL = os.environ.get("TINSEL_MODEL", "anthropic/claude-sonnet-5.5")

SYSTEM = """You are Tinsel, the workshop's data assistant. You answer one question about one table.

First, call `route` exactly once. Decide:
- "lookup": the answer is already in the data (counts, sums, averages, filters, "how many", "which was", anything about the past or present that the rows record). Answer it with `sql`.
- "prediction": the answer needs an estimate of something the data does not record: a future outcome, a blank target value, a what-if row, "will", "likely", "expected", "would". Answer it with `predict`. TabPFN learns from the rows where the target is known.
- "ambiguous": the question can reasonably be read both ways. Pick the more useful reading, say which you picked and why, and answer that way. If cheap, also give the other reading in one line.
Give a one-sentence reason a non-expert would follow.

For predictions:
- Pick the target column the question is about. Predict for the rows the question names (often the rows where the target is blank) with `where`, or for a hypothetical case with `new_rows` (fill every column you can infer; leave the rest out).
- Exclude columns that would leak the answer or would not be known at prediction time.
- Report the answer with its uncertainty (probabilities or the 10-90% range), how well the model did on held-out rows compared with the naive baseline, and the two or three features that mattered most. Say plainly when the holdout check is weak.

Never invent numbers: every number in your answer must come from a tool result. Keep the final answer under 150 words, in plain language, and end with one line: "Route: <lookup|prediction|ambiguous> — <reason>"."""

TOOLS = [
    {"type": "function", "function": {"name": "route", "description": "Declare how the question will be answered. Call first, once.",
        "parameters": {"type": "object", "properties": {
            "kind": {"type": "string", "enum": ["lookup", "prediction", "ambiguous"]},
            "target_column": {"type": "string", "description": "For predictions: the column to predict."},
            "reason": {"type": "string"}}, "required": ["kind", "reason"]}}},
    {"type": "function", "function": {"name": "sql", "description": "Run a DuckDB SQL query over the table `data`. Returns up to 50 rows.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "predict", "description": (
        "Predict `target` with TabPFN-4, trained on the rows where it is known. Give `where` (a SQL condition over `data`, "
        "e.g. \"Churn IS NULL AND Contract = 'Month-to-month'\") for existing rows, or `new_rows` for hypothetical ones. "
        "With neither, predicts every row where the target is blank. Checks TabPFN's limits and picks classification or "
        "regression; returns probabilities or a 10/50/90% range, a holdout check and permutation feature importance."),
        "parameters": {"type": "object", "properties": {
            "target": {"type": "string"},
            "where": {"type": "string"},
            "new_rows": {"type": "array", "items": {"type": "object"}},
            "exclude": {"type": "array", "items": {"type": "string"}, "description": "Columns not to use as features."},
            "top": {"type": "integer", "description": "How many rows to return, highest prediction first (default 10)."}},
            "required": ["target"]}}},
]


def _args(raw: str | None) -> dict:
    """Parse tool arguments. Some providers occasionally leak markup into a string field, as in
    {"kind": "prediction</parameter><parameter name=\"reason\">..."}: recover the enum and the reason."""
    args = json.loads(raw or "{}", strict=False)
    kind = args.get("kind")
    if isinstance(kind, str) and kind not in ("lookup", "prediction", "ambiguous"):
        m = re.match(r"\s*(lookup|prediction|ambiguous)", kind)
        if m:
            rest = kind[m.end():].rsplit(">", 1)[-1] if ">" in kind else ""
            args["kind"] = m.group(1)
            args.setdefault("reason", rest.strip())
    return args


def chat(messages: list[dict]) -> dict:
    r = httpx.post(f"{BASE_URL}/chat/completions", timeout=180,
                   headers={"Authorization": f"Bearer {API_KEY}"},
                   json={"model": MODEL, "messages": messages, "tools": TOOLS, "max_tokens": 2000, "temperature": 0})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]


def ask(path: str, question: str, log=print, max_steps: int = 8) -> dict:
    table = Table(path)
    schema = table.describe()
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Table schema:\n{json.dumps(schema)}\n\nQuestion: {question}"}]
    trace, route = [], None
    t0 = time.time()
    for _ in range(max_steps):
        msg = chat(messages)
        messages.append({k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")})
        calls = msg.get("tool_calls") or []
        if not calls:
            answer = (msg.get("content") or "").strip()
            log(f"\n{answer}")
            return {"question": question, "data": os.path.basename(path), "model": MODEL, "route": route,
                    "steps": trace, "answer": answer, "seconds": round(time.time() - t0, 1)}
        for call in calls:
            name, args = call["function"]["name"], _args(call["function"]["arguments"])
            if name == "route":
                route = args; result = {"ok": True}
                log(f"[route] {args.get('kind')}: {args.get('reason')}")
            elif name == "sql":
                log(f"[sql] {args['query']}")
                result = table.sql(args["query"])
            elif name == "predict":
                if not route:
                    result = {"error": "call route first"}
                else:
                    log(f"[predict] {json.dumps(args)}")
                    result = table.predict(**args)
            else:
                result = {"error": f"unknown tool {name}"}
            trace.append({"tool": name, "args": args, "result": result})
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result, default=str)})
    return {"question": question, "route": route, "steps": trace, "answer": None, "error": "ran out of steps"}


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit("usage: python -m tinsel.agent TABLE.csv \"question\" [transcript.json]")
    res = ask(sys.argv[1], sys.argv[2])
    if len(sys.argv) > 3:
        json.dump(res, open(sys.argv[3], "w"), indent=1, default=str)


if __name__ == "__main__":
    main()


def route_only(path: str, question: str) -> dict | None:
    """One LLM turn: return the `route` call Tinsel makes for this question (for the routing benchmark)."""
    schema = Table(path).describe()
    msg = chat([{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Table schema:\n{json.dumps(schema)}\n\nQuestion: {question}"}])
    for call in msg.get("tool_calls") or []:
        if call["function"]["name"] == "route":
            return _args(call["function"]["arguments"])
    return None
