# Turnover

[`Turnover`](@ref) measures the total purchases and sales relative to current holdings ``w_0``:

```math
T(w) = \lVert w - w_0 \rVert_1.
```

The full traded amount is used, without dividing by two. Nonnegative auxiliary variables
``t_i \geq \pm(w_i - w_{0,i})`` and ``\sum_i t_i \leq \tau`` give a linear formulation.
Use the term in `LessThan(τ)`, or penalize it in the objective with a negative weight for
`MAX_SENSE` and a positive weight for `MIN_SENSE`.

```@example turnover
using PortfolioOpt, Clarabel

w0 = [0.4, 0.6]
d = DeterministicSamples(reshape([0.3, 0.1], 2, 1))
formulation = PortfolioFormulation(MAX_SENSE,
    ObjectiveTerm(ExpectedReturn(d)),
    RiskConstraint(Turnover(w0), LessThan(0.4)),
)
optimizer = optimizer_with_attributes(Clarabel.Optimizer, "verbose" => false)
w = portfolio_weights(formulation, 2, optimizer)
w, sum(abs, w - w0)
```

The optimal portfolio is ``(0.6, 0.4)``. Moving 0.2 from the second asset to the first trades
0.4 in total. A zero limit keeps the current holdings, provided they satisfy the market's
other constraints.

Holdings are finite snapshots in the same units as `w`. In a sequence of decisions, construct
a new `Turnover` with the holdings at that decision date, including price drift since the last
rebalance. The term does not update a market's holdings or change its profit calculation.
As with other convex epigraphs, lower bounds and equalities do not enforce a turnover value,
and a recorded expression can be slack when it is not penalized.

See [Constraints and transaction costs](../examples/constraints_and_costs.md) for a combined example.
