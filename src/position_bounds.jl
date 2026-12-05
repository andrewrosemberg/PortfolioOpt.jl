"""
    PositionBounds(lower::AbstractVector, upper::AbstractVector)

Hard per-asset bounds on the invested amounts,

```math
\\ell_i \\leq w_i \\leq u_i, \\qquad i = 1, \\ldots, N.
```

Both vectors must have length `length(w)` and ordered, non-NaN entries. Infinite endpoints
omit that side of the bound. Long-only positions use `lower = zeros(N)`.

[`calculate_measure!`](@ref) adds the bounds and returns the constant zero expression. Include
them as `RiskConstraint(PositionBounds(lower, upper), EqualTo(0.0))`. They are hard constraints
even when used in an objective. Bounds intersect the feasible set of the market; they do not
enable short selling in a long-only market. Amounts are weights only when the budget is one.
"""
struct PositionBounds{L<:AbstractVector{<:Real},U<:AbstractVector{<:Real}} <:
       AbstractPortfolioTerm
    lower::L
    upper::U

    function PositionBounds(lower::AbstractVector{<:Real}, upper::AbstractVector{<:Real})
        length(lower) == length(upper) ||
            throw(DimensionMismatch("lower and upper must have the same length"))
        all(l <= u && l < Inf && u > -Inf for (l, u) in zip(lower, upper)) ||
            throw(ArgumentError("bounds must be ordered with lower < Inf and upper > -Inf"))
        l, u = collect(lower), collect(upper)
        return new{typeof(l),typeof(u)}(l, u)
    end
end

function _check_portfolio_length(w, data)
    length(w) == length(data) ||
        throw(DimensionMismatch("term data and portfolio must have the same length"))
    return nothing
end

function calculate_measure!(m::PositionBounds, w)
    _check_portfolio_length(w, m.lower)
    model = _owner_model(w)
    for (wi, l, u) in zip(w, m.lower, m.upper)
        isfinite(l) && @constraint(model, wi >= l)
        isfinite(u) && @constraint(model, wi <= u)
    end
    return zero(AffExpr)
end
