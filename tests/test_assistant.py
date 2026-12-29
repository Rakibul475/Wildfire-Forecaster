"""Tests for the assistant. None of them call the real API or need a key."""
from types import SimpleNamespace as NS

import pytest

from assistant import tools
from assistant.agent import ask


# ------------------------------------------------------------------ tools

def test_metrics_match_csv():
    m = tools.get_model_metrics()
    names = [r["model"] for r in m["models"]]
    assert "Gradient boosting" in names and len(names) == 3


def test_coverage():
    c = tools.get_forecast_coverage()
    assert c["first_forecast_week"] == "2023-01-09"
    assert c["grid_cells"] == 306


def test_top_risk_cells_sorted_and_snapped_to_monday():
    r = tools.top_risk_cells("2024-07-25", 5)   # a Thursday
    assert r["forecast_week"] == "2024-07-22"
    probs = [c["fire_probability"] for c in r["cells"]]
    assert len(probs) == 5 and probs == sorted(probs, reverse=True)


def test_week_summary_counts():
    s = tools.week_summary("2024-07-22")
    df = tools.load_predictions()
    wk = df[df.forecast_week == "2024-07-22"]
    assert s["cells_that_burned"] == int(wk.target.sum())
    assert s["grid_cells"] == 306


def test_cell_history_finds_nearest_cell():
    h = tools.cell_history(40.3, -124.2)
    assert h["cell_center"] == {"lat": 40.25, "lon": -124.25}
    with pytest.raises(ValueError):
        tools.cell_history(0, 0)      # middle of the ocean


def test_dates_outside_test_period_are_errors():
    out, is_error = tools.run_tool("week_summary", {"week": "2019-06-01"})
    assert is_error and "No forecast" in out["error"]


def test_run_tool_rejects_bad_arguments():
    _, is_error = tools.run_tool("week_summary", {"date": "2024-07-22"})
    assert is_error
    _, is_error = tools.run_tool("not_a_tool", {})
    assert is_error


def test_tool_definitions_are_valid_for_the_api():
    for t in tools.tool_definitions():
        assert set(t) == {"name", "strict", "description", "input_schema"}
        assert t["input_schema"]["additionalProperties"] is False


# ------------------------------------------------- the loop, with a fake API

class FakeClient:
    """Plays back scripted responses and records what was sent."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kwargs):
        # Copy the message list: the loop keeps appending to the same list.
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        return self.responses.pop(0)


def tool_call(name, args, id_="t1"):
    return NS(stop_reason="tool_use",
              content=[NS(type="tool_use", id=id_, name=name, input=args)])


def text(s):
    return NS(stop_reason="end_turn", content=[NS(type="text", text=s)])


def test_loop_runs_the_tool_and_returns_the_answer():
    client = FakeClient([tool_call("week_summary", {"week": "2024-07-22"}),
                         text("37 cells burned that week.")])
    answer, messages = ask("How many burned?", client)
    assert answer == "37 cells burned that week."
    # Second request carried the tool result back to the model.
    result = client.calls[1]["messages"][-1]["content"][0]
    assert result["type"] == "tool_result" and result["tool_use_id"] == "t1"
    assert '"cells_that_burned"' in result["content"]
    assert result["is_error"] is False


def test_loop_reports_tool_errors_to_the_model():
    client = FakeClient([tool_call("week_summary", {"week": "1999-01-01"}), text("No data.")])
    ask("1999?", client)
    assert client.calls[1]["messages"][-1]["content"][0]["is_error"] is True


def test_loop_stops_on_refusal():
    client = FakeClient([NS(stop_reason="refusal", content=[])])
    with pytest.raises(RuntimeError):
        ask("?", client)
