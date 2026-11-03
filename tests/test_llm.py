from types import SimpleNamespace

import pytest

import llm as llm_module
from llm import GeminiLLM


class FakeModels:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def generate_content(self, model, contents, config=None):
        self.calls.append({"model": model, "contents": contents, "config": config})
        return SimpleNamespace(text=self.reply)


@pytest.fixture
def make_llm(monkeypatch):
    def _make(reply="SELECT 1", model_name=None):
        fake = FakeModels(reply)
        monkeypatch.setattr(llm_module.genai, "Client",
                            lambda api_key: SimpleNamespace(models=fake))
        return GeminiLLM(api_key="test-key", model_name=model_name), fake
    return _make


CHUNKS = [{"chunk": {"question": "How many heads are older than 56?",
                     "arabic": "كم عدد رؤساء الأقسام الذين تزيد أعمارهم عن 56 سنة؟",
                     "query": "SELECT count(*) FROM head WHERE age > 56",
                     "db_id": "department_management"}, "score": 0.12}]


@pytest.mark.parametrize("reply,expected", [
    ("SELECT * FROM t", "SELECT * FROM t"),
    ("```sql\nSELECT * FROM t\n```", "SELECT * FROM t"),
    ("```\nSELECT * FROM t;\n```", "SELECT * FROM t;"),
    ("Here you go:\n```SQL\nSELECT a FROM b\n```\nDone", "SELECT a FROM b"),
])
def test_extract_sql(reply, expected):
    assert GeminiLLM.extract_sql(reply) == expected


def test_generate_response_uses_model_and_context(make_llm):
    llm, fake = make_llm(reply="```sql\nSELECT count(*) FROM head\n```", model_name="gemini-test")
    sql = llm.generate_response("كم عدد الرؤساء؟", CHUNKS)
    assert sql == "SELECT count(*) FROM head"
    call = fake.calls[0]
    assert call["model"] == "gemini-test"
    assert "SELECT count(*) FROM head WHERE age > 56" in call["contents"]
    assert call["config"].temperature == 0.0


def test_model_name_from_env(make_llm, monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "gemini-from-env")
    llm, _ = make_llm()
    assert llm.model_name == "gemini-from-env"


def test_detect_language(make_llm):
    llm, _ = make_llm()
    assert llm.detect_language("كم عدد الطلاب؟") == "arabic"
    assert llm.detect_language("How many students?") == "english"
