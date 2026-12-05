# Linear epigraph of the absolute values, also valid for affine investment expressions.
function _absolute_values!(w)
    model = _owner_model(w)
    x = collect(w)
    t = @variable(model, [1:length(x)], lower_bound=0)
    @constraint(model, t .>= x)
    @constraint(model, t .>= -x)
    return t
end

"""
    GrossLeverage()

Gross exposure ``\\lVert w \\rVert_1 = \\sum_i |w_i|``. With auxiliary variables
``t_i \\geq w_i``, ``t_i \\geq -w_i`` and ``t_i \\geq 0``, returns ``\\sum_i t_i``.

Use `RiskConstraint(GrossLeverage(), LessThan(L))` to impose ``\\lVert w \\rVert_1 \\leq L``,
or penalize it with a negative objective weight in a maximization (positive in a minimization).
This is a convex epigraph: a lower bound or an equality does not enforce the norm's value.
An unpenalized recorded expression may exceed the actual norm.

The limit is in invested amounts, or portfolio weights when the budget is one. Existing market
constraints still apply: [`VolumeMarket`](@ref) also caps gross investment by its budget.
"""
struct GrossLeverage <: AbstractPortfolioTerm end

calculate_measure!(::GrossLeverage, w) = sum(_absolute_values!(w))
