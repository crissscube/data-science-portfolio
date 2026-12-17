"""Text-to-SQL agent over the BDG2 building-energy warehouse.

The loop is written by hand on purpose: it is short, and every decision an
orchestration framework would hide is visible here.

    question -> model picks a tool -> we execute it -> result goes back
             -> repeat until the model calls final_answer (or MAX_STEPS)

Usage:
    python agent.py "Which primary use category has the highest electricity use per square meter in 2017?"
    python agent.py --provider claude "..."
"""

from __future__ import annotations

import argparse
import re
import time
from dataclasses import asdict, dataclass, field

from snowflake.connector.errors import DatabaseError, ProgrammingError

import config
from llm import ToolCall, dumps, make_backend
from warehouse import AGENT_ROLE, connect

MAX_STEPS = 10           # hard stop: a confused model must not loop forever
MAX_RESULT_ROWS = 50     # rows returned to the model; the true count is reported
STATEMENT_TIMEOUT_S = 60 # a runaway cross join should fail fast, not burn credits
NOT_IN_DATA = "NOT_IN_DATA"

SYSTEM_PROMPT = f"""You are a data analyst answering business questions about building energy use.
The data lives in a Snowflake schema {config.SNOWFLAKE_DATABASE}.{config.SNOWFLAKE_SCHEMA} (Building Data Genome Project 2):
hourly meter readings for ~1,600 non-residential buildings in 2016-2017, building metadata and site weather.

How to work:
1. If you are not certain about table or column names, call list_tables and describe_table first. Never guess column names.
2. Write ONE read-only Snowflake SQL query at a time with run_sql. If it fails, read the error, fix the query and retry.
3. Check that the result answers the question actually asked (right meter, right year, right unit) before finishing.
4. Finish by calling final_answer with a short answer in plain English that includes the key numbers and units,
   and the exact SQL query whose result supports it.

Rules:
- Read the column comments: they state units and caveats. Never add up readings with different units.
- Timestamps are local site time. A "year" means the calendar year of TS.
- Missing hours have no row; do not treat gaps as zero consumption.
- If the data cannot answer the question, call final_answer with answer "{NOT_IN_DATA}" and an empty sql.
"""

TOOLS = [
    {"name": "list_tables",
     "description": "List the tables in the schema with their descriptions and row counts.",
     "input_schema": {"type": "object", "properties": {}, "required": []}},
    {"name": "describe_table",
     "description": "Show the columns of one table: name, type and comment (units and caveats).",
     "input_schema": {"type": "object",
                      "properties": {"table": {"type": "string", "description": "Table name, e.g. METER_READINGS"}},
                      "required": ["table"]}},
    {"name": "run_sql",
     "description": f"Run one read-only SELECT query and return up to {MAX_RESULT_ROWS} rows.",
     "input_schema": {"type": "object",
                      "properties": {"sql": {"type": "string", "description": "A single SELECT or WITH query"}},
                      "required": ["sql"]}},
    {"name": "final_answer",
     "description": "Give the final answer and the SQL query that supports it. Ends the task.",
     "input_schema": {"type": "object",
                      "properties": {"answer": {"type": "string"},
                                     "sql": {"type": "string", "description": "The query whose result supports the answer"}},
                      "required": ["answer", "sql"]}},
]

# --- SQL guard ----------------------------------------------------------------
# Defence in depth: the AGENT_READER role already has SELECT-only grants, so the
# warehouse would refuse writes anyway. The guard exists to fail fast with a
# message the model can learn from, instead of a permissions error mid-run.
_FORBIDDEN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|MERGE|CREATE|DROP|ALTER|TRUNCATE|GRANT|REVOKE|COPY|PUT|GET|CALL|USE|EXECUTE)\b",
    re.IGNORECASE)


def _strip_sql(sql: str) -> str:
    sql = re.sub(r"--[^\n]*", " ", sql)
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    sql = re.sub(r"'(?:[^']|'')*'", "''", sql)  # string literals can't trigger keywords
    return sql.strip().rstrip(";").strip()


def check_sql(sql: str) -> str | None:
    """Return an error message if the query is not a single read-only statement."""
    body = _strip_sql(sql)
    if not body:
        return "Empty query."
    if ";" in body:
        return "Only one statement per call is allowed."
    if not re.match(r"^\(?\s*(SELECT|WITH)\b", body, re.IGNORECASE):
        return "Only SELECT or WITH queries are allowed."
    if m := _FORBIDDEN.search(body):
        return f"Keyword {m.group(1).upper()} is not allowed: queries must be read-only."
    return None


# --- Tools ----------------------------------------------------------------------
class Tools:
    def __init__(self):
        self.conn = connect(role=AGENT_ROLE)
        self.conn.cursor().execute(f"ALTER SESSION SET STATEMENT_TIMEOUT_IN_SECONDS = {STATEMENT_TIMEOUT_S}")

    def list_tables(self) -> str:
        cur = self.conn.cursor()
        cur.execute("""SELECT table_name, row_count, comment FROM information_schema.tables
                       WHERE table_schema = CURRENT_SCHEMA() ORDER BY table_name""")
        return dumps([{"table": t, "rows": n, "description": c} for t, n, c in cur.fetchall()])

    def describe_table(self, table: str) -> str:
        cur = self.conn.cursor()
        cur.execute("""SELECT column_name, data_type, comment FROM information_schema.columns
                       WHERE table_schema = CURRENT_SCHEMA() AND table_name = %s
                       ORDER BY ordinal_position""", (table.strip().upper(),))
        rows = cur.fetchall()
        if not rows:
            return dumps({"error": f"Table {table} not found. Call list_tables to see valid names."})
        return dumps([{"column": c, "type": t, "comment": m} for c, t, m in rows])

    def run_sql(self, sql: str) -> str:
        if err := check_sql(sql):
            return dumps({"error": err})
        cur = self.conn.cursor()
        try:
            cur.execute(sql)
        except (ProgrammingError, DatabaseError) as exc:
            # The raw Snowflake message is the most useful thing the model can
            # see here: it names the bad column or the syntax position.
            return dumps({"error": str(exc.msg or exc)})
        cols = [d[0] for d in cur.description]
        rows = cur.fetchmany(MAX_RESULT_ROWS)
        out = {"columns": cols, "rows": rows, "row_count": cur.rowcount}
        if cur.rowcount and cur.rowcount > MAX_RESULT_ROWS:
            out["note"] = f"Showing first {MAX_RESULT_ROWS} of {cur.rowcount} rows; aggregate if you need all."
        return dumps(out)

    def close(self) -> None:
        self.conn.close()


# --- Agent loop -------------------------------------------------------------------
@dataclass
class Trace:
    question: str
    provider: str
    answer: str = ""
    sql: str = ""
    finished: bool = False
    steps: int = 0
    sql_calls: int = 0
    sql_errors: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    events: list[dict] = field(default_factory=list)


def run(question: str, provider: str | None = None, tools: Tools | None = None, verbose: bool = False) -> Trace:
    provider = provider or config.LLM_PROVIDER
    own_tools = tools is None
    tools = tools or Tools()
    backend = make_backend(TOOLS, provider)
    backend.start(SYSTEM_PROMPT, question)
    trace = Trace(question=question, provider=provider)
    t0 = time.perf_counter()

    try:
        for _ in range(MAX_STEPS):
            turn = backend.step()
            trace.steps += 1
            trace.input_tokens += turn.input_tokens
            trace.output_tokens += turn.output_tokens

            if not turn.tool_calls:
                # A model that answers in prose without final_answer still
                # gets one nudge; small models do this regularly.
                trace.events.append({"type": "text", "text": turn.text})
                backend.add_user_message("Call final_answer to finish (answer + sql).")
                continue

            results = []
            for call in turn.tool_calls:
                if call.name == "final_answer":
                    trace.answer = str(call.arguments.get("answer", ""))
                    trace.sql = str(call.arguments.get("sql", ""))
                    trace.finished = True
                    trace.events.append({"type": "final_answer", **call.arguments})
                    break
                output = _dispatch(tools, call)
                if call.name == "run_sql":
                    trace.sql_calls += 1
                    trace.sql_errors += '"error"' in output[:20]
                trace.events.append({"type": "tool", "name": call.name, "args": call.arguments,
                                     "output": output[:2000]})
                if verbose:
                    print(f"\n[{call.name}] {dumps(call.arguments)[:400]}\n  -> {output[:400]}")
                results.append((call, output))
            if trace.finished:
                break
            backend.add_tool_results(results)
    finally:
        trace.seconds = round(time.perf_counter() - t0, 1)
        if own_tools:
            tools.close()
    return trace


def _dispatch(tools: Tools, call: ToolCall) -> str:
    try:
        if call.name == "list_tables":
            return tools.list_tables()
        if call.name == "describe_table":
            return tools.describe_table(call.arguments.get("table", ""))
        if call.name == "run_sql":
            return tools.run_sql(call.arguments.get("sql", ""))
        return dumps({"error": f"Unknown tool {call.name}"})
    except Exception as exc:  # a tool crash must reach the model, not kill the run
        return dumps({"error": f"{type(exc).__name__}: {exc}"})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--provider", choices=["ollama", "claude"])
    args = ap.parse_args()
    trace = run(args.question, provider=args.provider, verbose=True)
    print("\n" + "=" * 70)
    print(f"ANSWER: {trace.answer or '(no final answer)'}")
    print(f"SQL:\n{trace.sql}")
    print(f"steps={trace.steps} sql_calls={trace.sql_calls} sql_errors={trace.sql_errors} "
          f"tokens={trace.input_tokens}+{trace.output_tokens} time={trace.seconds}s")


if __name__ == "__main__":
    main()
