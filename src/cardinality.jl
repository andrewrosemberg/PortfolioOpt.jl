"""
    Cardinality(bounds::PositionBounds)
    Cardinality(lower::AbstractVector, upper::AbstractVector)

Number of selected positions using binary variables and finite per-asset bounds. Adds the hard
bounds ``\\ell_i \\leq w_i \\leq u_i`` and the bound-derived big-M constraints

```math
\\ell_i z_i \\leq w_i \\leq u_i z_i, \\qquad z_i \\in \\{0,1\\},
```

and returns ``\\sum_i z_i``. Thus
`RiskConstraint(Cardinality(lower, upper), LessThan(K))` imposes at most `K` nonzero positions.
No arbitrary big-M is used: both bounds must be finite and match the portfolio length.
A bound interval excluding zero forces that asset to be selected; a zero interval fixes it
to zero. Bounds intersect the market's constraints, including its short-selling policy.

Requires a **MIP-capable solver** (e.g. HiGHS for linear formulations). The solver must also
support the other terms in the formulation; HiGHS does not handle mixed-integer conic models.
Nonzero positions require selection, but selected positions may be zero. Consequently the
returned value can exceed the actual nonzero count unless minimized; use `LessThan(K)` for an
upper limit, not a lower bound or equality to request exactly `K` nonzero positions.
"""
struct Cardinality <: AbstractPortfolioTerm
    bounds::PositionBounds

    function Cardinality(bounds::PositionBounds)
        all(isfinite, bounds.lower) && all(isfinite, bounds.upper) ||
            throw(ArgumentError("cardinality requires finite lower and upper bounds"))
        return new(bounds)
    end
end

function Cardinality(lower::AbstractVector{<:Real}, upper::AbstractVector{<:Real})
    return Cardinality(PositionBounds(lower, upper))
end

function calculate_measure!(m::Cardinality, w)
    _check_portfolio_length(w, m.bounds.lower)
    model = _owner_model(w)
    x = collect(w)
    calculate_measure!(m.bounds, x)
    z = @variable(model, [1:length(x)], binary=true)
    @constraint(model, x .>= m.bounds.lower .* z)
    @constraint(model, x .<= m.bounds.upper .* z)
    return sum(z)
end
