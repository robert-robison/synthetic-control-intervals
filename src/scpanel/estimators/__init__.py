from scpanel.estimators.nnls import SimplexSC, SCFit

__all__ = ["SimplexSC", "SCFit", "CausalPySC", "BayesARSC", "BayesLocalLevelSC", "BayesReducedFormSC"]

# Every MCMC-backed estimator is lazy, so importing this package never pulls
# pymc/pytensor and the fast NNLS path stays installable without them.
_LAZY = {
    "CausalPySC": "scpanel.estimators.causalpy_sc",
    "BayesARSC": "scpanel.estimators.bayes_ar",
    "BayesLocalLevelSC": "scpanel.estimators.bayes_ll",
    "BayesReducedFormSC": "scpanel.estimators.bayes_reduced",
}


def __getattr__(name):
    if name in _LAZY:
        import importlib

        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
