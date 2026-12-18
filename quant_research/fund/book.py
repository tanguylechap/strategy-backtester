"""Strategy Book - holds strategies, aggregates P&L and risk."""
import logging
import pandas as pd
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field
from ..risk.strategy_risk import StrategyRiskMonitor, StrategyRiskBreach
from ..risk.book_risk import BookRisk, BookRiskAggregator
from ..risk.policy import RiskPolicy

logger = logging.getLogger(__name__)


@dataclass
class StrategyAllocation:
    """Allocation for a single strategy in a book."""
    name: str
    strategy_class: type
    params: Dict[str, Any] = field(default_factory=dict)
    weight: float = 0.0
    result: Optional[Dict[str, Any]] = None


@dataclass
class BookResult:
    """Result of running a book."""
    book_name: str
    strategy_results: Dict[str, Dict[str, Any]]
    book_returns: pd.Series
    book_equity: pd.Series
    book_risk: BookRisk
    strategy_breaches: List[StrategyRiskBreach]
    failed_strategies: Dict[str, str] = field(default_factory=dict)


class StrategyBook:
    """Holds strategies and aggregates their results.

    Parameters
    ----------
    name : str
        Name of the book.
    asset_class : str
        Asset class for the book (equity, prediction_market, etc.).
    """

    def __init__(self, name: str, asset_class: str = 'equity',
                 policy: Optional[RiskPolicy] = None):
        self.name = name
        self.asset_class = asset_class
        self._strategies: Dict[str, StrategyAllocation] = {}
        self._policy = RiskPolicy.from_any(policy)
        self._risk_monitor = StrategyRiskMonitor(policy=self._policy)
        self._book_risk_aggregator = BookRiskAggregator(policy=self._policy)

    def add_strategy(self, name: str, strategy_class: type,
                     params: Optional[Dict[str, Any]] = None,
                     weight: float = 0.0) -> None:
        """Add a strategy to the book."""
        self._strategies[name] = StrategyAllocation(
            name=name,
            strategy_class=strategy_class,
            params=params or {},
            weight=weight
        )

    def remove_strategy(self, name: str) -> None:
        """Remove a strategy from the book."""
        if name in self._strategies:
            del self._strategies[name]

    def get_strategy_names(self) -> List[str]:
        """Get list of strategy names."""
        return list(self._strategies.keys())

    def run(self, data: Dict[str, pd.DataFrame],
            capital: float, **kwargs) -> BookResult:
        """Run all strategies in the book.

        Parameters
        ----------
        data : dict
            Mapping of ticker to DataFrame.
        capital : float
            Capital allocated to this book.

        Returns
        -------
        BookResult
        """
        strategy_results = {}
        all_breaches = []
        failed_strategies: Dict[str, str] = {}

        for name, allocation in self._strategies.items():
            if allocation.weight <= 0:
                continue
            try:
                strategy_capital = capital * allocation.weight
                # Contract: strategy-named key wins; else single-ticker book gets that
                # ticker's frame; else multi-ticker book gets the full data dict.
                if name in data:
                    strategy_data = data[name]
                elif isinstance(data, dict):
                    if len(data) == 1:
                        strategy_data = next(iter(data.values()))
                    else:
                        strategy_data = data
                else:
                    strategy_data = data

                strategy = allocation.strategy_class()
                strategy_params = {**kwargs, **allocation.params}
                result = strategy.run(strategy_data, strategy_capital, **strategy_params)
                allocation.result = result

                if result and 'returns' in result:
                    # Risk-check FIRST: if the check raises, the strategy must
                    # not silently remain in the book results.
                    breaches = self._risk_monitor.check(name, result['returns'])
                    all_breaches.extend(breaches)
                    strategy_results[name] = result

            except Exception as e:
                failed_strategies[name] = str(e)
                logger.error("Strategy %s failed in book %s: %s", name, self.name, e)

        book_returns = self._aggregate_returns(strategy_results)
        book_equity = capital * (1 + book_returns).cumprod()

        strategy_returns = {k: v['returns'] for k, v in strategy_results.items() if 'returns' in v}
        strategy_weights = {k: self._strategies[k].weight for k in strategy_results if k in self._strategies}

        book_risk = self._book_risk_aggregator.aggregate(
            self.name, strategy_returns, strategy_weights)

        return BookResult(
            book_name=self.name,
            strategy_results=strategy_results,
            book_returns=book_returns,
            book_equity=book_equity,
            book_risk=book_risk,
            strategy_breaches=all_breaches,
            failed_strategies=failed_strategies,
        )

    def _aggregate_returns(self, strategy_results: Dict[str, Dict]) -> pd.Series:
        """Aggregate strategy returns by weight."""
        if not strategy_results:
            return pd.Series(dtype=float)

        returns_list = []
        for name, result in strategy_results.items():
            if 'returns' in result and name in self._strategies:
                weight = self._strategies[name].weight
                if weight > 0:
                    returns_list.append(result['returns'] * weight)

        if not returns_list:
            return pd.Series(dtype=float)

        returns_df = pd.concat(returns_list, axis=1)
        return returns_df.sum(axis=1)
