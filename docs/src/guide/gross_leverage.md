# Gross leverage

[`GrossLeverage`](@ref) measures the sum of absolute invested amounts. A gross limit is

```math
\lVert w \rVert_1 \leq L.
```

The term adds nonnegative auxiliary variables ``t_i`` with ``t_i \geq w_i`` and
``t_i \geq -w_i``, returning ``\sum_i t_i``. Thus a scalar `LessThan(L)` constraint enforces
the norm limit using only linear constraints. The returned expression is a convex epigraph:
minimize it or constrain it from above. A lower bound or equality can leave auxiliary slack.

```@example gross_leverage
using PortfolioOpt, Clarabel

# A custom feasible set permits net investment 1 with gross investment above 1.
optimizer = optimizer_with_attributes(Clarabel.Optimizer, "verbose" => false)
model = Model(optimizer)
w = @variable(model, [1:2])
@constraint(model, sum(w) == 1.0)
d = DeterministicSamples(reshape([0.3, -0.2], 2, 1))
formulation = PortfolioFormulation(MAX_SENSE,
    ObjectiveTerm(ExpectedReturn(d)),
    RiskConstraint(GrossLeverage(), LessThan(1.4)),
)
portfolio_model!(model, formulation, w)
optimize!(model)
value.(w)
```

The answer is ``(1.2, -0.2)``: net investment is 1 and gross investment is 1.4. The limit
binds because increasing the first position and shorting more of the second increases return.

Limits use money amounts, becoming weight limits when the budget is one. [`VolumeMarket`](@ref)
already caps gross investment by its budget, including when short selling is enabled. A
`GrossLeverage` constraint can tighten that cap; increasing `L` does not relax the market cap.
Use a custom [`market_model`](@ref) or direct JuMP variables, as above, for a different feasible
set. An unpenalized recorded epigraph value can exceed the actual norm, so compute
`sum(abs, value.(w))` when reporting realized exposure.

See [Constraints and transaction costs](../examples/constraints_and_costs.md) for a combined example.
