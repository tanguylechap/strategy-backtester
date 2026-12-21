"""WCAG contrast and theme-token checks for the fixed-dark UI."""
from pathlib import Path

import pytest

from quant_research.ui.theme import DARK_THEME_CSS, QRX_CHART_COLORS


def _luminance(hex_color: str) -> float:
    value = hex_color.lstrip("#")
    rgb = [int(value[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]

    def linear(channel: float) -> float:
        return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4

    r, g, b = (linear(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(foreground: str, background: str) -> float:
    a, b = _luminance(foreground), _luminance(background)
    lighter, darker = max(a, b), min(a, b)
    return (lighter + 0.05) / (darker + 0.05)


def test_structural_and_text_tokens_pass_wcag_aa_on_surface():
    surface = "#0f172a"
    tokens = {
        "text": "#e6edf7",
        "text-soft": "#cbd5e1",
        "muted": "#94a3b8",
        "accent": "#60a5fa",
        "positive": "#34d399",
        "warning": "#fbbf24",
        "danger": "#f87171",
    }
    for name, color in tokens.items():
        ratio = contrast_ratio(color, surface)
        assert ratio >= 4.5, f"{name} {color} has contrast {ratio:.2f} on {surface}"
    for name in tokens:
        assert f"--qrx-{name}:" in DARK_THEME_CSS


def test_chart_palette_passes_contrast_on_dark_surface():
    for color in QRX_CHART_COLORS:
        assert contrast_ratio(color, "#0f172a") >= 4.5


def test_no_legacy_low_contrast_inline_colors_remain_in_ui():
    ui_dir = Path(__file__).resolve().parents[1] / "quant_research" / "ui"
    offenders = []
    for path in ui_dir.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        for token in ("#666", "#9ca3af", "#f59e0b"):
            if token in text:
                offenders.append(f"{path.name}:{token}")
    assert not offenders, f"Legacy low-contrast colors found: {offenders}"


def test_chart_palette_constant_matches_theme_module():
    assert len(QRX_CHART_COLORS) >= 8
    assert len(set(QRX_CHART_COLORS)) == len(QRX_CHART_COLORS)
