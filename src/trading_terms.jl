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

"""
    Turnover(w0::AbstractVector)

Total traded amount relative to current holdings `w0`,

```math
T(w) = \\lVert w - w_0 \\rVert_1 = \\sum_i |w_i - w_{0,i}|.
```

Uses nonnegative auxiliary variables ``t_i \\geq \\pm(w_i - w_{0,i})`` and returns
``\\sum_i t_i``. Use `RiskConstraint(Turnover(w0), LessThan(τ))` for a turnover limit, or a
negative objective weight in a maximization (positive in a minimization). Lower bounds and
equalities do not enforce the norm's value; an unpenalized recorded value may be slack.

`w0` must be finite, have length `length(w)`, and use the same units as `w`. This is the full
sum of purchases and sales, without a factor of one half. Holdings are a snapshot; construct
a new term after each rebalance, including any intervening price drift in `w0`.
"""
struct Turnover{V<:AbstractVector{<:Real}} <: AbstractPortfolioTerm
    w0::V

    function Turnover(w0::AbstractVector{<:Real})
        all(isfinite, w0) || throw(ArgumentError("current holdings must be finite"))
        holdings = collect(w0)
        return new{typeof(holdings)}(holdings)
    end
end

function calculate_measure!(m::Turnover, w)
    _check_portfolio_length(w, m.w0)
    return sum(_absolute_values!(collect(w) .- m.w0))
end
