"""UI package: widget stack is imported lazily so headless core stays light."""
__all__ = ["HedgeFundBacktester"]


def __getattr__(name):
    if name == "HedgeFundBacktester":
        from .notebook import HedgeFundBacktester
        return HedgeFundBacktester
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
