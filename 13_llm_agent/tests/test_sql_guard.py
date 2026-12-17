"""Tests for the read-only SQL guard. Run from 13_llm_agent/: python -m pytest tests"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from agent import check_sql  # noqa: E402

ALLOWED = [
    "SELECT * FROM BUILDINGS",
    "with x as (select 1) select * from x;",          # trailing semicolon is fine
    "SELECT * FROM BUILDINGS WHERE PRIMARY_USE = 'Office; DROP TABLE x'",  # inside a literal
    "SELECT * FROM BUILDINGS -- ; drop",               # inside a comment
    "SELECT updated_at FROM t",                        # keyword as part of a name
    "(SELECT 1)",
]

BLOCKED = [
    "SELECT 1; DROP TABLE BUILDINGS",                  # stacked statements
    "DELETE FROM BUILDINGS",
    "CREATE TABLE t AS SELECT 1",
    "WITH x AS (SELECT 1) DELETE FROM BUILDINGS",
    "SELECT * FROM t /* */ ; UPDATE t SET a = 1",
    "",
]


@pytest.mark.parametrize("sql", ALLOWED)
def test_allows_read_only(sql):
    assert check_sql(sql) is None


@pytest.mark.parametrize("sql", BLOCKED)
def test_blocks_writes_and_stacking(sql):
    assert check_sql(sql) is not None
