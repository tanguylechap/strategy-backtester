"""Tests for the searchable Help & Concepts third top-level tab."""
import ast
from pathlib import Path

from quant_research.ui.help import (
    HELP_TOPICS,
    TOOLTIP_KEYS,
    HelpPanel,
    get_entries,
    search_help,
)


def test_help_entries_have_required_fields_and_unique_keys():
    entries = get_entries()
    keys = [entry["key"] for entry in entries]
    assert len(keys) == len(set(keys))
    assert len(HELP_TOPICS) >= 30
    for entry in entries:
        assert entry["title"]
        assert entry["category"]
        assert entry["definition"]
        assert len(entry["definition"]) > 20


def test_help_panel_filters_by_query_and_category():
    panel = HelpPanel()
    assert panel.widget is not None
    assert panel.category_dropdown.value == "All"
    total = len(get_entries())
    assert f"of {total} entries" in panel.count_html.value
    assert "Sharpe Ratio" in panel.results_html.value

    panel.search_input.value = "deflated sharpe"
    assert "Deflated Sharpe Ratio" in panel.results_html.value
    panel.category_dropdown.value = "Metrics"
    assert "Deflated Sharpe Ratio" not in panel.results_html.value
    assert search_help("hmm", "Regimes")

    panel.search_input.value = "zzzz-no-such-concept"
    assert "No matching concepts" in panel.results_html.value
    panel.search_input.value = ""
    panel.category_dropdown.value = "All"
    assert "Showing" in panel.count_html.value


def _tooltip_control_keys(source: str):
    tree = ast.parse(source)
    keys = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        value = node.value
        if not isinstance(value, ast.Call):
            continue
        if not any(kw.arg == "tooltip" for kw in value.keywords):
            continue
        for target in node.targets:
            if (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "self"
            ):
                keys.add(target.attr)
    return keys


def test_every_widget_tooltip_is_covered_by_help():
    ui_dir = Path(__file__).resolve().parents[1] / "quant_research" / "ui"
    widgets_source = (ui_dir / "widgets.py").read_text(encoding="utf-8")
    control_keys = _tooltip_control_keys(widgets_source)
    assert control_keys, "expected tooltip-bearing controls in widgets.py"
    missing = control_keys - set(TOOLTIP_KEYS)
    assert not missing, f"Tooltips missing from TOOLTIP_KEYS: {sorted(missing)}"
    tooltip_entries = [e for e in get_entries() if e["category"] == "Control help"]
    assert len(tooltip_entries) == len(TOOLTIP_KEYS)


def test_help_panel_is_third_top_level_tab(monkeypatch):
    from quant_research.ui import notebook as notebook_module

    bt = notebook_module.HedgeFundBacktester()
    monkeypatch.setattr(notebook_module, "display", lambda obj: None)
    bt.display_interface()
    assert bt._main_tabs.titles == ["Backtester", "Live Paper Fund", "Help & Concepts"]
    assert isinstance(bt.help_panel, HelpPanel)
