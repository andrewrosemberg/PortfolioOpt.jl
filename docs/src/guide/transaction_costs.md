# Proportional transaction costs

[`ProportionalTransactionCost`](@ref) uses nonnegative per-asset rates ``c_i`` and current
holdings ``w_0``:

```math
C(w) = \sum_i c_i |w_i - w_{0,i}|.
```

This is an **objective penalty**. For expected profit maximization, the resulting objective is

```math
\max_w \quad \mathbb{E}[r^\top w] - \sum_i c_i |w_i - w_{0,i}|.
```

Nonnegative auxiliary variables ``t_i \geq \pm(w_i - w_{0,i})`` represent the absolute trades.
The returned expression is ``c^\top t``. Subtract it in a maximization, or add it in a
minimization, to make the cost epigraph tight. A `LessThan` wrapper instead caps costs.

```@example transaction_costs
using PortfolioOpt, Clarabel

w0 = [0.4, 0.6]
c = [0.05, 0.10]
d = DeterministicSamples(reshape([0.3, 0.1], 2, 1))
cost = ObjectiveTerm(ProportionalTransactionCost(w0, c), -1.0)
formulation = PortfolioFormulation(MAX_SENSE,
    [ObjectiveTerm(ExpectedReturn(d)), cost],
)
optimizer = optimizer_with_attributes(Clarabel.Optimizer, "verbose" => false)
model, w, pointers = build_portfolio_model(
    VolumeMarket(2), formulation, optimizer; record_measures=true,
)
optimize!(model)
value.(w), value(pointers[uid(cost)]), objective_value(model)
```

The optimum is ``(1, 0)``: trades of 0.6 in both assets cost
``0.6(0.05 + 0.10) = 0.09``, leaving objective value 0.21. Raising the first rate to 0.15
makes the trading cost exceed the return improvement, so keeping ``(0.4, 0.6)`` is optimal.

`w0` and `w` are money amounts and `c` is cost per unit traded; use return-valued objectives
with compatible units. The penalty does not debit the market budget, realized profit or
backtest wealth. [`market_volume_fee`](@ref) is a separate existing model fee on amounts held.
For a backtest with realized trade costs, implement the corresponding accounting in the
[`PortfolioMarket`](@ref) interface. Build a fresh holdings snapshot at each decision date.

Lower bounds and equalities on the epigraph do not enforce the cost's value. Compute
`sum(c .* abs.(w - w0))` for reporting when the expression is not penalized.

See [Constraints and transaction costs](../examples/constraints_and_costs.md) for a combined example.
