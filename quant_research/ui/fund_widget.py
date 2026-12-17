"""Fund Widget - UI for multi-strategy fund operations."""
import logging
from typing import Dict, Any, Optional, List

logger = logging.getLogger(__name__)

try:
    import ipywidgets as widgets
    from ipywidgets import VBox, HBox, Output, Layout, Dropdown, IntText, FloatText, Button
    from IPython.display import display, HTML
    IPYWIDGETS_AVAILABLE = True
except ImportError:
    IPYWIDGETS_AVAILABLE = False
    logger.info("ipywidgets not available. FundWidget will use basic interface.")


class FundWidget:
    """Widget for multi-strategy fund configuration and execution.

    Parameters
    ----------
    fund_name : str
        Default fund name.
    initial_capital : float
        Default initial capital.
    allocation_methods : list
        Available allocation methods.
    """

    def __init__(self, fund_name: str = "Multi-Strategy Fund",
                 initial_capital: float = 1_000_000,
                 allocation_methods: Optional[List[str]] = None):
        self.fund_name = fund_name
        self.initial_capital = initial_capital
        self.allocation_methods = allocation_methods or ['equal_weight', 'risk_parity', 'kelly_criterion']
        self.output = Output()
        self._fund = None

        if IPYWIDGETS_AVAILABLE:
            self._build_widgets()

    def _build_widgets(self) -> None:
        """Build ipywidgets UI."""
        self.fund_name_widget = widgets.Text(
            value=self.fund_name,
            description='Fund Name:',
            style={'description_width': '100px'}
        )

        self.capital_widget = FloatText(
            value=self.initial_capital,
            description='Capital:',
            style={'description_width': '100px'}
        )

        self.allocation_widget = Dropdown(
            options=self.allocation_methods,
            value='risk_parity',
            description='Allocation:',
            style={'description_width': '100px'}
        )

        self.max_drawdown_widget = FloatText(
            value=-0.10,
            description='Max DD:',
            style={'description_width': '100px'}
        )

        self.max_leverage_widget = FloatText(
            value=2.0,
            description='Max Leverage:',
            style={'description_width': '100px'}
        )

        self.run_button = Button(
            description='Run Fund',
            button_style='primary',
            layout=Layout(width='150px')
        )
        self.run_button.on_click(self._on_run_click)

        self.status_output = Output()

        config_box = VBox([
            self.fund_name_widget,
            self.capital_widget,
            self.allocation_widget,
            self.max_drawdown_widget,
            self.max_leverage_widget,
            self.run_button,
        ], layout=Layout(width='300px'))

        self.main_layout = HBox([config_box, self.output, self.status_output])

    def _on_run_click(self, button) -> None:
        """Handle run button click."""
        with self.status_output:
            self.status_output.clear_output()
            print("Fund execution started...")

    def display(self) -> None:
        """Display the widget."""
        if IPYWIDGETS_AVAILABLE:
            display(self.main_layout)
        else:
            print(f"Fund: {self.fund_name}")
            print(f"Capital: ${self.initial_capital:,.0f}")
            print(f"Allocation: {self.allocation_methods[0]}")

    def get_config(self) -> Dict[str, Any]:
        """Get current widget configuration."""
        if IPYWIDGETS_AVAILABLE:
            return {
                'fund_name': self.fund_name_widget.value,
                'initial_capital': self.capital_widget.value,
                'allocation_method': self.allocation_widget.value,
                'fund_limits': {
                    'max_drawdown': self.max_drawdown_widget.value,
                    'max_leverage': self.max_leverage_widget.value,
                }
            }
        return {
            'fund_name': self.fund_name,
            'initial_capital': self.initial_capital,
            'allocation_method': self.allocation_methods[0],
        }

    def display_results(self, fund_result: Any) -> None:
        """Display fund execution results."""
        if not IPYWIDGETS_AVAILABLE:
            print("Fund execution complete.")
            return

        with self.output:
            self.output.clear_output()

            if hasattr(fund_result, 'fund_returns'):
                returns = fund_result.fund_returns
                if len(returns) > 0:
                    total_return = (1 + returns).prod() - 1
                    annual_return = (1 + total_return) ** (252 / len(returns)) - 1
                    annual_vol = returns.std() * (252 ** 0.5)
                    sharpe = annual_return / annual_vol if annual_vol > 0 else 0

                    html = f"""
                    <div style="padding: 10px; background: #f8f9fa; border-radius: 5px;">
                        <h3>Fund Results</h3>
                        <p><strong>Total Return:</strong> {total_return:.2%}</p>
                        <p><strong>Annual Return:</strong> {annual_return:.2%}</p>
                        <p><strong>Annual Volatility:</strong> {annual_vol:.2%}</p>
                        <p><strong>Sharpe Ratio:</strong> {sharpe:.2f}</p>
                    </div>
                    """
                    display(HTML(html))

            if hasattr(fund_result, 'fund_risk'):
                risk = fund_result.fund_risk
                if risk.breaches:
                    html = "<div style='padding: 10px; background: #fff3cd; border-radius: 5px;'><h4>Risk Breaches</h4><ul>"
                    for breach in risk.breaches:
                        html += f"<li>{breach.message}</li>"
                    html += "</ul></div>"
                    display(HTML(html))
