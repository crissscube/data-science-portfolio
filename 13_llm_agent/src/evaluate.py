"""Run the golden set through the agent and grade every answer.

For each question:
  1. the agent answers it (answer text + final SQL, plus steps, tokens, time);
  2. the agent's SQL and the reference SQL both run in Snowflake, under the
     same read-only role the agent uses;
  3. two scores with the agreed rules (see scoring.py): sql_ok (the SQL result
     matches) and the answer score (does the text state the right values);
     answers whose text is right but whose SQL does not show it go to a human,
     whose verdicts live in evals/reviews.yaml;
  4. one JSON line is appended to the results file immediately.

Writing line by line makes long runs resumable: a full run on the local model
takes over 20 minutes, and a crash at question 25 should not cost the first 24.
Questions already in the results file are skipped unless --fresh is given.

Usage (from the project folder):
    python src/evaluate.py --only q01,q02,q25        # quick smoke test
    python src/evaluate.py                            # full run, local model
    python src/evaluate.py --provider claude --model claude-haiku-5-5
    python src/evaluate.py --provider claude --model claude-haiku-5-5 --run 2
    python src/evaluate.py --regrade                  # re-score saved runs, no model calls
    python src/evaluate.py --report                   # summaries of every saved run
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import yaml
from snowflake.connector.errors import DatabaseError, ProgrammingError

import agent
import config
from scoring import grade, grade_answer

GOLDEN_SET = config.PROJECT_ROOT / "evals" / "golden_set.yaml"
REVIEWS = config.PROJECT_ROOT / "evals" / "reviews.yaml"
MAX_COMPARE_ROWS = 1000  # reference answers have 1-2 rows; more means a wrong query
SAVED_AGENT_ROWS = 50    # enough to re-grade later (ranked lists are checked on row 1)


def model_name(provider: str) -> str:
    return config.CLAUDE_MODEL if provider == "claude" else config.OLLAMA_MODEL


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """What the API charged for these tokens; None for the free local model."""
    if model not in config.CLAUDE_PRICES:
        return None
    price_in, price_out = config.CLAUDE_PRICES[model]
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


def results_path(provider: str, run: int = 1) -> Path:
    # One file per model and run, so different runs never mix.
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", model_name(provider))
    suffix = f"_run{run}" if run > 1 else ""
    return config.EVAL_RESULTS_DIR / f"{provider}_{slug}{suffix}.jsonl"


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, default=str, ensure_ascii=False) + "\n")


def fetch(conn, sql: str) -> tuple[list[tuple] | None, str]:
    """Run a query for grading. Returns (rows, error); rows is None on failure."""
    sql = (sql or "").strip().rstrip(";").strip()
    if not sql:
        return None, "no SQL given"
    if err := agent.check_sql(sql):  # the agent's final SQL is untrusted input too
        return None, err
    cur = conn.cursor()
    try:
        cur.execute(sql)
    except (ProgrammingError, DatabaseError) as exc:
        return None, str(exc.msg or exc)
    return [tuple(r) for r in cur.fetchmany(MAX_COMPARE_ROWS)], ""


def reference_rows(q: dict, conn) -> list[tuple] | None:
    if not q["sql"]:
        return None
    rows, err = fetch(conn, q["sql"])
    if rows is None:
        # A broken reference is our bug, not the agent's: stop loudly.
        raise RuntimeError(f"{q['id']}: reference SQL failed: {err}")
    return rows


# --- Grading ------------------------------------------------------------------------
def score(q: dict, answer: str, finished: bool, ref_rows, agent_rows, agent_error: str = "") -> dict:
    """Both scores for one answer. Shared by live runs and --regrade."""
    sql_ok, reason = grade(q["expected"], answer, ref_rows, agent_rows)
    if not finished:
        # Graded the same (wrong), but say what really happened.
        reason = f"no final answer within {agent.MAX_STEPS} steps"
    elif agent_error and not sql_ok:
        reason = f"{reason} ({agent_error[:200]})"
    answer_auto, answer_reason = grade_answer(q["expected"], answer, ref_rows, sql_ok)
    return {"sql_ok": sql_ok, "answer_auto": answer_auto, "reason": reason, "answer_reason": answer_reason}


def load_reviews() -> dict[tuple[str, str], dict]:
    """Human verdicts for answers the automatic check cannot settle.

    Keyed by (run, id), where run is the results file name without .jsonl: the
    same question gets a different answer in every run, so a verdict belongs to
    one run only.
    """
    if not REVIEWS.exists():
        return {}
    data = yaml.safe_load(REVIEWS.read_text(encoding="utf-8")) or {}
    return {(r["run"], r["id"]): r for r in data.get("reviews", [])}


def final_answer_ok(row: dict, run: str, reviews: dict) -> bool | None:
    """The answer score after human review; None while a review is pending."""
    if row["answer_auto"] is not None:
        return row["answer_auto"]
    review = reviews.get((run, row["id"]))
    return None if review is None else review["verdict"] == "correct"


def evaluate_one(q: dict, provider: str, tools: agent.Tools) -> dict:
    trace = agent.run(q["question"], provider=provider, tools=tools)
    ref_rows = reference_rows(q, tools.conn)

    agent_rows, agent_error = (None, "")
    if trace.sql and agent.NOT_IN_DATA not in trace.answer:
        agent_rows, agent_error = fetch(tools.conn, trace.sql)

    return {
        "id": q["id"],
        "type": q["type"],
        "provider": provider,
        "model": model_name(provider),
        **score(q, trace.answer, trace.finished, ref_rows, agent_rows, agent_error),
        "question": q["question"],
        "answer": trace.answer,
        "sql": trace.sql,
        "ref_rows": ref_rows,
        "agent_rows": agent_rows[:SAVED_AGENT_ROWS] if agent_rows else agent_rows,
        "agent_row_count": len(agent_rows) if agent_rows is not None else None,
        "agent_error": agent_error,
        "finished": trace.finished,
        "steps": trace.steps,
        "sql_calls": trace.sql_calls,
        "sql_errors": trace.sql_errors,
        "input_tokens": trace.input_tokens,
        "output_tokens": trace.output_tokens,
        "cost_usd": cost_usd(model_name(provider), trace.input_tokens, trace.output_tokens),
        "seconds": trace.seconds,
        "events": trace.events,
    }


def regrade_all() -> None:
    """Re-score every saved run with the current rules, without calling any model.

    Reference results are fetched live (so timestamps keep their type); the agent's
    saved rows are used as they were. Saved rows were capped (10 in the first runs,
    50 now), which is enough because a long ranked list is judged on its first row.
    """
    gold = {q["id"]: q for q in yaml.safe_load(GOLDEN_SET.read_text(encoding="utf-8"))["questions"]}
    tools = agent.Tools()
    try:
        refs = {qid: reference_rows(q, tools.conn) for qid, q in gold.items()}
    finally:
        tools.close()
    for path in sorted(config.EVAL_RESULTS_DIR.glob("*.jsonl")):
        rows = read_rows(path)
        for r in rows:
            agent_rows = [tuple(x) for x in r["agent_rows"]] if r["agent_rows"] is not None else None
            r.pop("passed", None)
            r.pop("answer_ok", None)  # older field, now derived from answer_auto + reviews
            r.update(score(gold[r["id"]], r["answer"], r["finished"], refs[r["id"]], agent_rows,
                           r.get("agent_error", "")))
        write_rows(path, rows)
        print(f"regraded {path.name}")


# --- Reporting ----------------------------------------------------------------------
def summarize(path: Path) -> None:
    rows = read_rows(path)
    reviews = load_reviews()
    for r in rows:
        r["answer_final"] = final_answer_ok(r, path.stem, reviews)
    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)

    def fmt(group: list[dict], key: str) -> str:
        return f"{sum(bool(r[key]) for r in group)}/{len(group)}"

    n = len(rows)
    print("\n" + "=" * 60)
    print(f"{path.stem}  ({n} questions)")
    print(f"  {'':<10} {'SQL':>6} {'ANSWER':>8}")
    for t in ("simple", "join", "multistep", "trap"):
        if t in by_type:
            print(f"  {t:<10} {fmt(by_type[t], 'sql_ok'):>6} {fmt(by_type[t], 'answer_final'):>8}")
    sql_total = sum(r["sql_ok"] for r in rows)
    ans_total = sum(bool(r["answer_final"]) for r in rows)
    print(f"  {'TOTAL':<10} {sql_total}/{n:<4} {ans_total}/{n:<4}"
          f"  ({100 * sql_total / n:.0f}% / {100 * ans_total / n:.0f}%)")
    secs = sum(r["seconds"] for r in rows)
    toks = sum(r["input_tokens"] + r["output_tokens"] for r in rows)
    print(f"  time {secs / 60:.1f} min  ·  avg {secs / n:.0f} s/question  ·  tokens {toks:,}")
    costs = [r.get("cost_usd") for r in rows if r.get("cost_usd") is not None]
    if costs:
        print(f"  cost ${sum(costs):.2f}  ·  avg ${sum(costs) / len(costs):.3f}/question")

    pending = [r["id"] for r in rows if r["answer_final"] is None]
    if pending:
        print(f"  PENDING REVIEW ({len(pending)}): {', '.join(pending)}  -> add verdicts to evals/reviews.yaml")
    failed = [f"{r['id']}: SQL - {r['reason']}" for r in rows if not r["sql_ok"]]
    failed += [f"{r['id']}: ANSWER - {r['answer_reason']}" for r in rows
               if r["sql_ok"] and r["answer_final"] is False]
    if failed:
        print("  failed:")
        for line in sorted(failed):
            print(f"    {line}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["ollama", "claude"], default=config.LLM_PROVIDER)
    ap.add_argument("--model", choices=sorted(config.CLAUDE_PRICES), help="Claude model (with --provider claude)")
    ap.add_argument("--run", type=int, default=1, help="run number, to repeat a model (Claude is not deterministic)")
    ap.add_argument("--only", help="comma-separated ids, e.g. q01,q25")
    ap.add_argument("--fresh", action="store_true", help="delete previous results for this model and run first")
    ap.add_argument("--max-cost", type=float, default=2.0,
                    help="stop before the next question once this run has cost this many USD")
    ap.add_argument("--regrade", action="store_true", help="re-score every saved run, no model calls")
    ap.add_argument("--report", action="store_true", help="print the summary of every saved run")
    args = ap.parse_args()
    if args.model:
        config.CLAUDE_MODEL = args.model

    if args.regrade or args.report:
        if args.regrade:
            regrade_all()
        for path in sorted(config.EVAL_RESULTS_DIR.glob("*.jsonl")):
            summarize(path)
        return

    questions = yaml.safe_load(GOLDEN_SET.read_text(encoding="utf-8"))["questions"]
    if args.only:
        wanted = {s.strip() for s in args.only.split(",")}
        questions = [q for q in questions if q["id"] in wanted]

    out = results_path(args.provider, args.run)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.fresh and out.exists():
        out.unlink()
    done = {r["id"] for r in read_rows(out)}
    todo = [q for q in questions if q["id"] not in done]
    print(f"{len(todo)} to run, {len(questions) - len(todo)} already in {out.name}")

    reviews = load_reviews()
    tools = agent.Tools()  # one read-only connection for the whole run
    try:
        for i, q in enumerate(todo, 1):
            spent = sum(r.get("cost_usd") or 0.0 for r in read_rows(out))
            if spent >= args.max_cost:
                print(f"STOP: ${spent:.2f} spent, budget is ${args.max_cost:.2f}. Rerun to continue.")
                break
            print(f"[{i}/{len(todo)}] {q['id']} ({q['type']}) ...", end=" ", flush=True)
            try:
                result = evaluate_one(q, args.provider, tools)
            except RuntimeError:
                raise
            except Exception as exc:
                # Not written to the file, so the next run retries this question.
                print(f"ERROR {type(exc).__name__}: {exc}")
                continue
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(result, default=str, ensure_ascii=False) + "\n")
            sql_mark = "PASS" if result["sql_ok"] else "FAIL"
            ans = final_answer_ok(result, out.stem, reviews)
            ans_mark = {True: "PASS", False: "FAIL", None: "REVIEW"}[ans]
            print(f"SQL {sql_mark} · ANSWER {ans_mark}  {result['seconds']}s  "
                  f"{result['reason']} / {result['answer_reason']}")
    finally:
        tools.close()

    if out.exists():
        summarize(out)


if __name__ == "__main__":
    main()
