"""Multi-Strategy Fund - top-level orchestrator."""
import logging
import pandas as pd
from typing import Dict, Optional, List
from dataclasses import dataclass, field
from datetime import datetime
from .book import StrategyBook, BookResult
from .nav import NAVCalculator, NAVResult
from ..strategies.multi_strategy.allocator import CapitalAllocator, AllocationResult
from ..strategies.multi_strategy.risk_overlay import RiskOverlay
from ..strategies.multi_strategy.rebalancer import Rebalancer, RebalanceSignal
from ..risk.fund_risk import FundRiskManager, FundRisk
from ..risk.limits import LimitConfig, load_limits
from ..risk.policy import RiskPolicy
from .portfolio_constructor import ConstructionInput, PortfolioConstructor

logger = logging.getLogger(__name__)


@dataclass
class FundResult:
    """Result of running the fund."""
    book_results: Dict[str, BookResult]
    fund_returns: pd.Series
    fund_equity: pd.Series
    nav_result: NAVResult
    allocation: AllocationResult
    fund_risk: FundRisk
    rebalance_signals: Dict[str, RebalanceSignal]
    failed_books: Dict[str, str] = field(default_factory=dict)
    is_in_sample: bool = True


class MultiStrategyFund:
    """Top-level multi-strategy fund orchestrator.

    Parameters
    ----------
    name : str
        Fund name.
    initial_capital : float
        Initial capital.
    allocation_method : str
        Capital allocation method.
    fund_limits_overrides : dict, optional
        Override fund risk limits.
    """

    def __init__(self, name: str = "Multi-Strategy Fund",
                 initial_capital: float = 1_000_000,
                 allocation_method: str = 'risk_parity',
                 fund_limits_overrides: Optional[Dict] = None,
                 limits: Optional[LimitConfig] = None):
        self.name = name
        self.initial_capital = initial_capital
        self.allocation_method = allocation_method

        self._books: Dict[str, StrategyBook] = {}
        self._allocator = CapitalAllocator()
        self._risk_overlay = RiskOverlay()
        self._rebalancer = Rebalancer()
        if limits is not None:
            self._limits = limits
        else:
            self._limits = load_limits(
                {'fund': fund_limits_overrides} if fund_limits_overrides else None)
        self._policy = RiskPolicy(self._limits)
        self._fund_risk_manager = FundRiskManager(policy=self._policy)
        self._constructor = PortfolioConstructor(
            policy=self._policy,
            allocator=self._allocator,
            overlay=self._risk_overlay,
            rebalancer=self._rebalancer)
        self._nav_calculator = NAVCalculator(initial_nav=1.0)

    def add_book(self, name: str, book: StrategyBook) -> None:
        """Add a book to the fund."""
        self._books[name] = book

    def remove_book(self, name: str) -> None:
        """Remove a book from the fund."""
        if name in self._books:
            del self._books[name]

    def get_book_names(self) -> List[str]:
        """Get list of book names."""
        return list(self._books.keys())

    def run(self, data: Dict[str, Dict[str, pd.DataFrame]],
            **kwargs) -> FundResult:
        """Run the fund.

        Portfolio weights are computed once over the supplied history and are
        therefore in-sample (`FundResult.is_in_sample=True`; see LIMITATIONS.md).

        Each book is executed exactly ONCE at a reference capital of
        ``initial_capital / n_books`` (``initial_capital`` if no books).
        Per-book capital is then rescaled arithmetically from the final
        allocation weights, so strategy returns are capital-independent and
        no second run at allocation-sized capital is performed. Books that
        raise are recorded in ``failed_books`` (name -> error string), get
        weight 0.0, and are excluded from allocation and NAV.

        Parameters
        ----------
        data : dict
            Mapping of book name to data dict (ticker -> DataFrame).
        **kwargs
            Additional parameters.

        Returns
        -------
        FundResult
        """
        if kwargs.get('use_market_impact', False):
            logger.warning(
                "Fund mode: book returns are computed at reference capital "
                "(%s / %d) and are approximations when use_market_impact=True",
                self.initial_capital, len(self._books)
            )

        reference_capital = self.initial_capital / len(self._books) if self._books else self.initial_capital
        failed_books: Dict[str, str] = {}

        book_results = {}
        book_returns = {}
        for book_name, book in self._books.items():
            book_data = data.get(book_name, {})
            try:
                result = book.run(book_data, reference_capital, **kwargs)
                book_results[book_name] = result
                if hasattr(result, 'book_returns') and len(result.book_returns) > 0:
                    book_returns[book_name] = result.book_returns
            except Exception as e:
                failed_books[book_name] = str(e)
                logger.error("Book %s failed: %s", book_name, e)

        construction = self._constructor.construct(ConstructionInput(
            pod_returns=book_returns,
            capital=self.initial_capital,
            method=self.allocation_method,
            current_date=kwargs.get('current_date'),
        ))
        allocation = construction.allocation
        overlay_adjustments = (construction.overlay.adjustments
                               if construction.overlay is not None else {})
        adjusted_allocation = AllocationResult(
            weights=construction.weights,
            method=allocation.method,
            metadata={**(allocation.metadata or {}),
                      'overlay_adjustments': overlay_adjustments,
                      'pre_trade': construction.pre_trade.to_dict()}
        )

        final_book_results = {}
        for book_name, result in book_results.items():
            allocated_capital = self.initial_capital * adjusted_allocation.weights.get(book_name, 0.0)
            result.book_equity = allocated_capital * (1 + result.book_returns).cumprod()
            final_book_results[book_name] = result

        nav_result = self._nav_calculator.calculate(book_returns, adjusted_allocation.weights)

        fund_risk = self._fund_risk_manager.check(
            book_returns,
            adjusted_allocation.weights,
            benchmark_returns=kwargs.get('benchmark_returns'),
        )

        current_date: Optional[datetime] = kwargs.get('current_date')
        # Portfolio-level signal from the constructor (single call, shared
        # across books); current = pre-overlay weights, target = scaled.
        signal = construction.rebalance
        if signal.should_rebalance and current_date is not None:
            self._rebalancer.record_rebalance(current_date)
        # Every book maps to the same portfolio-level signal (weights span the full fund)
        rebalance_signals = {book_name: signal for book_name in self._books}

        return FundResult(
            book_results=final_book_results,
            fund_returns=nav_result.daily_returns,
            fund_equity=nav_result.nav_curve * self.initial_capital,
            nav_result=nav_result,
            allocation=adjusted_allocation,
            fund_risk=fund_risk,
            rebalance_signals=rebalance_signals,
            failed_books=failed_books
        )
