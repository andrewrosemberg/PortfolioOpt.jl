# Position bounds

[`PositionBounds`](@ref) adds per-asset lower and upper limits to the invested amounts:

```math
\ell_i \leq w_i \leq u_i, \qquad i = 1, \ldots, N.
```

The two vectors must match the portfolio length. Use `-Inf` or `Inf` to omit an endpoint.
The term adds hard linear constraints and returns zero, so its scalar wrapper is
`RiskConstraint(PositionBounds(lower, upper), EqualTo(0.0))`.

```@example position_bounds
using PortfolioOpt, Clarabel

d = DeterministicSamples(reshape([0.3, 0.2, -0.1], 3, 1))
formulation = PortfolioFormulation(MAX_SENSE,
    ObjectiveTerm(ExpectedReturn(d)),
    RiskConstraint(PositionBounds([0.0, 0.1, 0.0], [0.4, 0.8, 1.0]), EqualTo(0.0)),
)
optimizer = optimizer_with_attributes(Clarabel.Optimizer, "verbose" => false)
portfolio_weights(formulation, 3, optimizer)
```

The optimal portfolio is ``(0.4, 0.6, 0)``: the highest-return asset reaches its upper bound
and the remaining budget goes to the second asset. A positive lower bound forces investment
even when that asset has a negative forecast return.

Both the default [`PortfolioMarket`](@ref) model and [`VolumeMarket`](@ref) are already long
only. Explicit `PositionBounds(zeros(N), upper)` also applies this restriction on custom market
variables. Negative lower bounds permit short positions only when the market permits them too.
Bounds are amounts of money; multiply weight limits by the budget when it differs from one.

See [Constraints and transaction costs](../examples/constraints_and_costs.md) for a combined example.
