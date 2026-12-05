# Cardinality

[`Cardinality`](@ref) limits the number of nonzero positions with binary selection variables.
Finite per-asset bounds provide the big-M coefficients:

```math
\begin{aligned}
\ell_i &\leq w_i \leq u_i, \\
\ell_i z_i &\leq w_i \leq u_i z_i, \qquad z_i \in \{0,1\}, \\
\sum_i z_i &\leq K.
\end{aligned}
```

The term adds the bounds and binary links, returning ``\sum_i z_i``. Every nonzero position
requires ``z_i=1``, so `LessThan(K)` enforces at most ``K`` nonzeros. Both positive and negative
positions count. The bounds are unconditional: an interval excluding zero requires that asset
to be held, while a zero interval fixes it to zero. Supply tight valid finite bounds rather
than an arbitrary large constant.

!!! note "Solver support"
    Cardinality requires a MIP-capable solver. HiGHS supports the linear example below. The solver
    must also support every other term in the formulation: HiGHS does not support mixed-integer
    second order, exponential or semidefinite cones. Clarabel does not support binaries.

```@example cardinality
using PortfolioOpt, HiGHS

d = DeterministicSamples(reshape([0.3, 0.2, 0.1], 3, 1))
bounds = PositionBounds(zeros(3), fill(0.6, 3))
formulation = PortfolioFormulation(MAX_SENSE,
    ObjectiveTerm(ExpectedReturn(d)),
    RiskConstraint(Cardinality(bounds), LessThan(1)),
)
optimizer = optimizer_with_attributes(HiGHS.Optimizer, "output_flag" => false)
portfolio_weights(formulation, 3, optimizer)
```

The best single holding is 0.6 in the first asset, leaving 0.4 uninvested. Allowing two
positions gives ``(0.6, 0.4, 0)``. With ``K=0``, all positions are zero if the bounds allow it.

Selected positions may be zero; the returned sum can exceed the actual nonzero count unless
minimized. An equality or lower limit on the sum does not require that many nonzero positions.
Existing market limits remain in force, including the default long-only policy. To trade shorts
with HiGHS, use a custom linear market model or direct JuMP variables with an explicit
[`GrossLeverage`](@ref) limit.

See [Constraints and transaction costs](../examples/constraints_and_costs.md) for a combined example
with an existing empirical tail-return measure.
