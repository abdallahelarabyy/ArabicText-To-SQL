import sqlite3

import pytest

from sql_eval import exact_match, execution_match, normalize_sql


def test_normalize_whitespace_case_and_semicolon():
    assert normalize_sql("SELECT  count(*)  FROM head WHERE age  >  56 ;") == \
        normalize_sql("select count( * ) from head where age>56")


def test_exact_match_quotes_and_commas():
    assert exact_match("SELECT name ,  age FROM t WHERE x = \"a\"",
                       "select name, age from t where x='a'")
    assert not exact_match("SELECT name FROM t", "SELECT age FROM t")


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "test.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE head (name TEXT, age INTEGER);
        INSERT INTO head VALUES ('a', 50), ('b', 60), ('c', 70);
    """)
    conn.commit()
    conn.close()
    return str(path)


def test_execution_match_equivalent_queries(db):
    assert execution_match("SELECT count(*) FROM head WHERE age > 56",
                           "SELECT COUNT(name) FROM head WHERE NOT age <= 56", db)


def test_execution_match_order_matters_only_with_order_by(db):
    assert execution_match("SELECT name FROM head ORDER BY age DESC",
                           "SELECT name FROM head", db)
    assert not execution_match("SELECT name FROM head ORDER BY age DESC",
                               "SELECT name FROM head ORDER BY age", db)


def test_execution_match_errors(db):
    assert execution_match("SELECT nope FROM head", "SELECT name FROM head", db) is False
    assert execution_match("SELECT name FROM head", "SELECT nope FROM head", db) is None
