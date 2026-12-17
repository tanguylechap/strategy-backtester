"""Validation results formatting and reporting."""
import json
import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field, asdict

from .runner import ValidationReport

logger = logging.getLogger(__name__)


def _fmt(val, spec):
    if not isinstance(val, (int, float)):
        return f"{val:>8}"
    try:
        return f"{val:{spec}}"
    except (ValueError, TypeError):
        return f"{val:>8}"


class ValidationReporter:
    """Formats ValidationReport into human-readable and machine-parseable outputs."""

    @staticmethod
    def summary_text(report: ValidationReport) -> str:
        lines = []
        lines.append(f"{'='*60}")
        lines.append(f"Validation Report – {report.strategy_name} (Level {report.level})")
        lines.append(f"{'='*60}")
        lines.append(f"Overall: {'PASS' if report.overall_pass else 'FAIL'}")
        lines.append("")

        if report.level_1:
            lines.append("--- Level 1: Basic Health ---")
            l1 = report.level_1
            lines.append(f"  Sharpe Ratio:       {_fmt(l1.get('sharpe_ratio', 'N/A'), '>8.2f')}")
            lines.append(f"  CAGR:               {_fmt(l1.get('cagr', 'N/A'), '>8.2%')}")
            lines.append(f"  Max Drawdown:       {_fmt(l1.get('max_drawdown', 'N/A'), '>8.2%')}")
            lines.append(f"  Survives Cost Shock: {l1.get('shocked_sharpe', 'N/A')}")
            if 'checks' in l1:
                for k, v in l1['checks'].items():
                    lines.append(f"    {k}: {'PASS' if v else 'FAIL'}")
            lines.append(f"  Level 1: {'PASS' if l1.get('pass') else 'FAIL'}")
            lines.append("")

        if report.level_2:
            lines.append("--- Level 2: Cross-Validation ---")
            l2 = report.level_2
            cpcv = l2.get('cpcv', {})
            lines.append(f"  CPCV OOS Sharpe:    {_fmt(cpcv.get('mean', 'N/A'), '>8.2f')} "
                         f"(std={_fmt(cpcv.get('std', 'N/A'), '.2f')})")
            lines.append(f"  CPCV Paths:         {cpcv.get('paths', 'N/A')}")

            pbo = l2.get('pbo', {})
            lines.append(f"  PBO:                {_fmt(pbo.get('pbo', 'N/A'), '>8.3f')} "
                         f"(pass={pbo.get('passes', 'N/A')})")

            dsr_val = l2.get('dsr', {})
            lines.append(f"  DSR:                {_fmt(dsr_val.get('dsr', 'N/A'), '>8.2f')} "
                         f"(pval={_fmt(dsr_val.get('dsr_pvalue', 'N/A'), '')})")
            lines.append(f"  Level 2: {'PASS' if l2.get('pass') else 'FAIL'}")
            lines.append("")

        if report.level_3:
            lines.append("--- Level 3: Advanced Stress ---")
            l3 = report.level_3
            regime = l3.get('regime', {})
            lines.append(f"  Regime Analysis:    {'PASS' if regime.get('pass') else 'FAIL'}")
            for r, m in regime.get('regime_metrics', {}).items():
                lines.append(f"    {r}: sharpe={m.get('mean_sharpe', 0):.2f} "
                             f"(n={m.get('count', 0)})")

            synth = l3.get('synthetic', {})
            lines.append(f"  Synthetic Stress:   {'PASS' if synth.get('pass') else 'FAIL'}")
            lines.append(f"    Mean Sharpe:  {synth.get('synthetic_sharpe_mean', 'N/A')}")
            lines.append(f"    P5 Sharpe:    {synth.get('synthetic_sharpe_p5', 'N/A')}")
            lines.append(f"  Level 3: {'PASS' if l3.get('pass') else 'FAIL'}")
            lines.append("")

        lines.append(f"{'='*60}")
        return "\n".join(lines)

    @staticmethod
    def to_dataframe(reports: List[ValidationReport]) -> pd.DataFrame:
        rows = []
        for r in reports:
            row = {
                'strategy': r.strategy_name,
                'level': r.level,
                'overall_pass': r.overall_pass,
            }
            if r.level_1:
                row.update({
                    'l1_sharpe': r.level_1.get('sharpe_ratio'),
                    'l1_cagr': r.level_1.get('cagr'),
                    'l1_max_dd': r.level_1.get('max_drawdown'),
                    'l1_pass': r.level_1.get('pass'),
                })
            if r.level_2:
                cpcv = r.level_2.get('cpcv', {})
                pbo = r.level_2.get('pbo', {})
                dsr_val = r.level_2.get('dsr', {})
                row.update({
                    'l2_cpcv_mean': cpcv.get('mean'),
                    'l2_cpcv_std': cpcv.get('std'),
                    'l2_pbo': pbo.get('pbo'),
                    'l2_dsr': dsr_val.get('dsr'),
                    'l2_pass': r.level_2.get('pass'),
                })
            rows.append(row)
        return pd.DataFrame(rows)

    @staticmethod
    def to_json(report: ValidationReport, indent: int = 2) -> str:
        return json.dumps(report.to_dict(), indent=indent, default=str)

    @staticmethod
    def ranking_table(reports: List[ValidationReport]) -> pd.DataFrame:
        df = ValidationReporter.to_dataframe(reports)
        if df.empty:
            return df
        sort_cols = [c for c in ['l2_cpcv_mean', 'l1_sharpe', 'l2_dsr'] if c in df.columns]
        if sort_cols:
            df = df.sort_values(sort_cols, ascending=False)
        df['rank'] = range(1, len(df) + 1)
        return df.set_index('rank')
