# Group limits

[`GroupExposure`](@ref) returns the affine net investment in an asset index set ``I``. Sector
limits use one term with lower and upper scalar constraints:

```math
\ell_I \leq \sum_{i \in I} w_i \leq u_I.
```

Groups may overlap, allowing an asset to participate in several classifications. Each index
must be unique within its own group. The indices are positive integer positions in `w`.

```@example group_limits
using PortfolioOpt, Clarabel

d = DeterministicSamples(reshape([0.4, 0.3, 0.2, 0.05], 4, 1))
sector = GroupExposure([1, 2])
formulation = PortfolioFormulation(MAX_SENSE,
    ObjectiveTerm(ExpectedReturn(d)),
    [RiskConstraint(sector, GreaterThan(0.2)),
     RiskConstraint(sector, LessThan(0.6)),
     RiskConstraint(GroupExposure([2, 4]), GreaterThan(0.2))],
)
optimizer = optimizer_with_attributes(Clarabel.Optimizer, "verbose" => false)
portfolio_weights(formulation, 4, optimizer)
```

The optimal portfolio is ``(0.4, 0.2, 0.4, 0)``. The first group reaches its upper limit
0.6 and the overlapping group's lower limit forces 0.2 into asset 2.

These are net sums: a short position reduces a group's exposure. Limits use invested amounts;
multiply fractional limits by the budget when it differs from one. An empty group has zero
exposure. Because the expression is affine, `EqualTo` and either objective direction are valid.

See [Constraints and transaction costs](../examples/constraints_and_costs.md) for a combined example.
