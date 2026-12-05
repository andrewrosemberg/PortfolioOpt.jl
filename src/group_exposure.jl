"""
    GroupExposure(indices)

Net investment in a group (e.g. a sector) with asset index set `indices`,

```math
G_I(w) = \\sum_{i \\in I} w_i.
```

Use `RiskConstraint(GroupExposure(indices), GreaterThan(lower))` and
`RiskConstraint(GroupExposure(indices), LessThan(upper))` for lower and upper limits.
The expression is affine, so equality and either objective direction are also supported.
Different groups may overlap, but each index must occur only once within a group. Indices must
be positive integers within `1:length(w)`. An empty group has zero exposure.

Limits use the same units as `w` (amounts of money, or weights for a budget of one). Short
positions subtract from group exposure; this term is a net sum, not a gross exposure limit.
"""
struct GroupExposure <: AbstractPortfolioTerm
    indices::Vector{Int}

    function GroupExposure(indices)
        idx = collect(indices)
        all(i -> i isa Integer && !(i isa Bool) && i >= 1, idx) ||
            throw(ArgumentError("group indices must be positive integers"))
        allunique(idx) || throw(ArgumentError("group indices must be unique"))
        return new(Int.(idx))
    end
end

function calculate_measure!(m::GroupExposure, w)
    all(i -> i <= length(w), m.indices) ||
        throw(ArgumentError("group indices must be within 1:length(w)"))
    x = collect(w)
    return sum((x[i] for i in m.indices); init=zero(AffExpr))
end
