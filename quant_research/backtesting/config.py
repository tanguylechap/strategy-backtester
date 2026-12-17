"""BacktestConfig dataclass — bundles all parameters for backtesting runs.

Replaces the 70+ parameter tuple passed to BacktestRunner.run() and
PluginBacktestRunner.run() with a single typed config object.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..config.constants import TRADING_DAYS


# ---------------------------------------------------------------------------
# Sub-configs — each covers one logical concern
# ---------------------------------------------------------------------------

@dataclass
class MLConfig:
    model_type: str = 'xgb'
    n_estimators: int = 100
    max_depth: int = 5
    train_window: int = 756
    test_window: int = 21
    purge_window: int = 10
    embargo_window: int = 5
    regime_checkbox: bool = True
    n_regimes: int = 3
    vol_scale: bool = False
    vol_window: int = 20
    signal_type: str = 'continuous'
    threshold: float = 0.5
    tune_checkbox: bool = False
    tune_n_estimators: str = '50,100,200'
    tune_max_depth: str = '3,4,5'
    retune_every: int = 4
    signal_smoothing: int = 0
    target_vol: float = 0.15
    target_type: str = 'vol_adj_21d'
    use_cross_sectional: bool = True


@dataclass
class EnsembleConfig:
    use_ensemble: bool = True
    weighting: str = 'sharpe'
    validation_pct: float = 0.2
    stability_floor: float = 0.1
    regime_adapt: bool = True
    max_correlation: float = 0.7
    diversity_force: bool = True


@dataclass
class WalkForwardConfig:
    use_expanding_window: bool = False


@dataclass
class RankingConfig:
    loss_type: str = 'spearman'
    score_threshold: float = 0.0
    sector_neutral: bool = True


@dataclass
class StateMachineConfig:
    use_state_machine: bool = False
    min_hold: int = 5
    entry_threshold: float = 0.3
    exit_threshold: float = 0.15


@dataclass
class RebalanceConfig:
    rebalance_freq: str = 'W'
    ls_rebalance_freq: str = 'ME'


@dataclass
class OrchestratorConfig:
    use_orchestrator: bool = False
    strategies: List[str] = field(default_factory=list)
    lookback: int = TRADING_DAYS
    max_weight: float = 0.4
    rebalance_freq: int = 63
    window_type: str = 'expanding'


@dataclass
class RiskConfig:
    mc_checkbox: bool = False
    risk_free_rate: float = 0.0
    leverage_cost: float = 0.0
    max_drawdown_kill: float = 0.0
    regime_multipliers: Dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Top-level config
# ---------------------------------------------------------------------------

@dataclass
class BacktestConfig:
    ml: MLConfig = field(default_factory=MLConfig)
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)
    walk_forward: WalkForwardConfig = field(default_factory=WalkForwardConfig)
    ranking: RankingConfig = field(default_factory=RankingConfig)
    state_machine: StateMachineConfig = field(default_factory=StateMachineConfig)
    rebalance: RebalanceConfig = field(default_factory=RebalanceConfig)
    orchestrator: OrchestratorConfig = field(default_factory=OrchestratorConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)

    @classmethod
    def from_kwargs(cls, **kwargs) -> 'BacktestConfig':
        """Build from flat keyword arguments (legacy compat)."""
        ml = MLConfig(
            model_type=kwargs.get('ml_model_type', 'xgb'),
            n_estimators=kwargs.get('ml_n_estimators', 100),
            max_depth=kwargs.get('ml_max_depth', 5),
            train_window=kwargs.get('ml_train_window', 756),
            test_window=kwargs.get('ml_test_window', 21),
            purge_window=kwargs.get('ml_purge_window', 10),
            embargo_window=kwargs.get('ml_embargo_window', 5),
            regime_checkbox=kwargs.get('ml_regime_checkbox', True),
            n_regimes=kwargs.get('ml_n_regimes', 3),
            vol_scale=kwargs.get('ml_vol_scale', False),
            vol_window=kwargs.get('ml_vol_window', 20),
            signal_type=kwargs.get('ml_signal_type', 'continuous'),
            threshold=kwargs.get('ml_threshold', 0.5),
            tune_checkbox=kwargs.get('ml_tune_checkbox', False),
            tune_n_estimators=kwargs.get('ml_tune_n_estimators', '50,100,200'),
            tune_max_depth=kwargs.get('ml_tune_max_depth', '3,4,5'),
            retune_every=kwargs.get('ml_retune_every', 4),
            signal_smoothing=kwargs.get('ml_signal_smoothing', 0),
            target_vol=kwargs.get('ml_target_vol', 0.15),
            target_type=kwargs.get('target_type', 'vol_adj_21d'),
            use_cross_sectional=kwargs.get('use_cross_sectional', True),
        )
        ensemble = EnsembleConfig(
            use_ensemble=kwargs.get('use_ensemble', True),
            weighting=kwargs.get('ensemble_weighting', 'sharpe'),
            validation_pct=kwargs.get('ensemble_validation_pct', 0.2),
            stability_floor=kwargs.get('ensemble_stability_floor', 0.1),
            regime_adapt=kwargs.get('ensemble_regime_adapt', True),
            max_correlation=kwargs.get('ensemble_max_correlation', 0.7),
            diversity_force=kwargs.get('ensemble_diversity_force', True),
        )
        ranking = RankingConfig(
            loss_type=kwargs.get('ranking_loss_type', 'spearman'),
            score_threshold=kwargs.get('ranking_score_threshold', 0.0),
            sector_neutral=kwargs.get('sector_neutral', True),
        )
        state_machine = StateMachineConfig(
            use_state_machine=kwargs.get('use_state_machine', False),
            min_hold=kwargs.get('state_min_hold', 5),
            entry_threshold=kwargs.get('state_entry_threshold', 0.3),
            exit_threshold=kwargs.get('state_exit_threshold', 0.15),
        )
        rebalance = RebalanceConfig(
            rebalance_freq=kwargs.get('rebalance_freq', 'W'),
            ls_rebalance_freq=kwargs.get('ls_rebalance_freq', 'ME'),
        )
        orchestrator = OrchestratorConfig(
            use_orchestrator=kwargs.get('use_orchestrator', False),
            strategies=kwargs.get('orchestrator_strategies') or [],
            lookback=kwargs.get('orchestrator_lookback', TRADING_DAYS),
            max_weight=kwargs.get('orchestrator_max_weight', 0.4),
            rebalance_freq=kwargs.get('orchestrator_rebalance_freq', 63),
            window_type=kwargs.get('orchestrator_window_type', 'expanding'),
        )
        risk = RiskConfig(
            mc_checkbox=kwargs.get('mc_checkbox', False),
            risk_free_rate=kwargs.get('risk_free_rate', 0.0),
            leverage_cost=kwargs.get('leverage_cost', 0.0),
            max_drawdown_kill=kwargs.get('max_drawdown_kill', 0.0),
            regime_multipliers=kwargs.get('regime_multipliers') or {},
        )
        walk_forward = WalkForwardConfig(
            use_expanding_window=kwargs.get('use_expanding_window', False),
        )
        return cls(ml=ml, ensemble=ensemble, walk_forward=walk_forward,
                   ranking=ranking, state_machine=state_machine,
                   rebalance=rebalance, orchestrator=orchestrator, risk=risk)

    def to_kwargs(self) -> Dict[str, object]:
        """Flatten into the legacy keyword-argument names used by ``run()``."""
        return {
            'ml_model_type': self.ml.model_type,
            'ml_n_estimators': self.ml.n_estimators,
            'ml_max_depth': self.ml.max_depth,
            'ml_train_window': self.ml.train_window,
            'ml_test_window': self.ml.test_window,
            'ml_purge_window': self.ml.purge_window,
            'ml_embargo_window': self.ml.embargo_window,
            'ml_regime_checkbox': self.ml.regime_checkbox,
            'ml_n_regimes': self.ml.n_regimes,
            'ml_vol_scale': self.ml.vol_scale,
            'ml_vol_window': self.ml.vol_window,
            'ml_signal_type': self.ml.signal_type,
            'ml_threshold': self.ml.threshold,
            'ml_tune_checkbox': self.ml.tune_checkbox,
            'ml_tune_n_estimators': self.ml.tune_n_estimators,
            'ml_tune_max_depth': self.ml.tune_max_depth,
            'ml_retune_every': self.ml.retune_every,
            'ml_signal_smoothing': self.ml.signal_smoothing,
            'ml_target_vol': self.ml.target_vol,
            'target_type': self.ml.target_type,
            'use_cross_sectional': self.ml.use_cross_sectional,
            'use_ensemble': self.ensemble.use_ensemble,
            'ensemble_weighting': self.ensemble.weighting,
            'ensemble_validation_pct': self.ensemble.validation_pct,
            'ensemble_stability_floor': self.ensemble.stability_floor,
            'ensemble_regime_adapt': self.ensemble.regime_adapt,
            'ensemble_max_correlation': self.ensemble.max_correlation,
            'ensemble_diversity_force': self.ensemble.diversity_force,
            'use_expanding_window': self.walk_forward.use_expanding_window,
            'ranking_loss_type': self.ranking.loss_type,
            'ranking_score_threshold': self.ranking.score_threshold,
            'sector_neutral': self.ranking.sector_neutral,
            'use_state_machine': self.state_machine.use_state_machine,
            'state_min_hold': self.state_machine.min_hold,
            'state_entry_threshold': self.state_machine.entry_threshold,
            'state_exit_threshold': self.state_machine.exit_threshold,
            'rebalance_freq': self.rebalance.rebalance_freq,
            'ls_rebalance_freq': self.rebalance.ls_rebalance_freq,
            'use_orchestrator': self.orchestrator.use_orchestrator,
            'orchestrator_strategies': list(self.orchestrator.strategies),
            'orchestrator_lookback': self.orchestrator.lookback,
            'orchestrator_max_weight': self.orchestrator.max_weight,
            'orchestrator_rebalance_freq': self.orchestrator.rebalance_freq,
            'orchestrator_window_type': self.orchestrator.window_type,
            'mc_checkbox': self.risk.mc_checkbox,
            'risk_free_rate': self.risk.risk_free_rate,
            'leverage_cost': self.risk.leverage_cost,
            'max_drawdown_kill': self.risk.max_drawdown_kill,
            'regime_multipliers': dict(self.risk.regime_multipliers),
        }
