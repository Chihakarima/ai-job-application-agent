import os

os.environ.setdefault("GROQ_API_KEY", "test")

from unittest.mock import Mock

from langchain_core.messages import AIMessage, ToolMessage

import agent.graph as g
from tools.cv_tools import extract_skills, set_current_cv, set_current_offer


def usage(n):
    return {"input_tokens": n, "output_tokens": 1, "total_tokens": n + 1}


def run(monkeypatch, question):
    fake_agent = Mock()
    fake_agent.invoke.return_value = AIMessage(content="", usage_metadata=usage(10))
    fake_final = Mock()
    fake_final.invoke.return_value = AIMessage(content="ok", usage_metadata=usage(20))
    monkeypatch.setattr(g, "llm_with_tools", fake_agent)
    monkeypatch.setattr(g, "llm", fake_final)
    set_current_cv("Python, GitHub")
    set_current_offer("Python, Git, Power BI")
    try:
        result = g.graph.invoke({
            "user_question": question,
            "messages": [],
            "used_tools": [],
            "errors": [],
            "trace": ["START"],
        })
    finally:
        set_current_offer(None)
    return result


def test_comparison_keeps_results_and_counts_all_tokens(monkeypatch):
    result = run(monkeypatch, "compare mon cv avec l'offre")
    outputs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert [m.name for m in outputs] == ["get_cv_skills", "get_job_offer", "compare_skills"]
    assert "Power BI" in outputs[2].content.split("manquantes")[1]
    assert result["total_tokens"] == 32
    assert result["review"] == "DONE"
    assert result["errors"] == []


def test_failing_tool_is_reported_and_retries_stop(monkeypatch):
    def fail(query):
        raise RuntimeError("Ollama indisponible")

    monkeypatch.setattr(g.search_knowledge_base, "func", fail)
    result = run(monkeypatch, "comment devenir data scientist ?")
    assert result["review"] == "FAILED"
    assert result["retry_count"] == g.MAX_RETRIES
    assert "Ollama indisponible" in result["errors"][0]


def test_skills_are_whole_words():
    assert extract_skills("JavaScript, storage, digital") == {"JavaScript"}
    assert extract_skills("Machine\nLearning, C++, MySQL") == {"Machine Learning", "C++", "SQL"}


def test_web_question_calls_web_search(monkeypatch):
    queries = []

    def fake_search(query):
        queries.append(query)
        return "résultat web"

    monkeypatch.setattr(g.web_search, "func", fake_search)
    question = "cherche sur internet les tendances IA"
    result = run(monkeypatch, question)
    assert queries == [question]
    assert "web_search" in result["used_tools"]
    assert result["review"] == "DONE"
