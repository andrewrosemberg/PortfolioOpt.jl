# # Constraints and transaction costs
#
# A single-period rebalance combines position bounds, gross exposure, turnover, sector limits,
# and a transaction-cost penalty with the existing empirical expected and tail-return measures.
# All amounts below are portfolio weights because the budget is one.

using PortfolioOpt
using HiGHS
using Test

# ## Returns and current holdings
#
# Each column is one joint scenario. The cost rates are per unit purchased or sold, and the
# holdings are the amounts immediately before this rebalance.

samples = DeterministicSamples(
    [
        0.08 0.04 -0.02 0.06
        0.04 0.03 -0.01 0.02
        0.02 -0.01 0.02 0.01
    ]
)
w0 = [0.3, 0.3, 0.4]
rates = [0.005, 0.005, 0.002]
bounds = PositionBounds(zeros(3), fill(0.6, 3))
sector = GroupExposure([1, 2])
cost = ObjectiveTerm(ProportionalTransactionCost(w0, rates), -1.0)

# ## Continuous formulation
#
# Turnover counts purchases and sales in full. Group exposure is a net sum. Bounds add hard
# constraints and return zero; the other limits wrap scalar term values as usual.

constraints = [
    RiskConstraint(bounds, EqualTo(0.0)),
    RiskConstraint(GrossLeverage(), LessThan(1.0)),
    RiskConstraint(Turnover(w0), LessThan(0.4)),
    RiskConstraint(sector, GreaterThan(0.2)),
    RiskConstraint(sector, LessThan(0.7)),
    RiskConstraint(ConditionalExpectedReturn(samples; α=0.5), GreaterThan(-0.005)),
]
objectives = [ObjectiveTerm(ExpectedReturn(samples)), cost]
formulation = PortfolioFormulation(MAX_SENSE, objectives, constraints)
optimizer = optimizer_with_attributes(HiGHS.Optimizer, "output_flag" => false)
model, w, pointers = build_portfolio_model(
    VolumeMarket(3), formulation, optimizer; record_measures=true
)
optimize!(model)
allocation = value.(w)

@test termination_status(model) == MOI.OPTIMAL #src
@test all(-1e-7 .<= allocation .<= bounds.upper .+ 1e-7) #src
@test sum(abs, allocation) <= 1.0 + 1e-7 #src
@test sum(abs, allocation - w0) <= 0.4 + 1e-7 #src
@test 0.2 - 1e-7 <= sum(allocation[1:2]) <= 0.7 + 1e-7 #src
@test isapprox(allocation, [0.5, 0.2, 0.3]; atol=1e-7) #src

# The allocation is ``(0.5, 0.2, 0.3)``. The turnover limit and the sector upper limit bind.
# The expected profit less the trading penalty is:

trading_cost = sum(rates .* abs.(allocation - w0))
net_expected_profit = objective_value(model)
@test isapprox(value(pointers[uid(cost)]), trading_cost; atol=1e-7) #src
@test isapprox(trading_cost, 0.0017; atol=1e-7) #src
@test isapprox(net_expected_profit, 0.0253; atol=1e-7) #src

# The penalty changes the optimization objective; it does not debit the market budget or
# backtest wealth. A sequence of rebalances needs a fresh current-holdings vector each time.

# ## At most two positions
#
# Add a binary cardinality term and allow enough turnover to leave one initial position.
# The empirical tail-return constraint remains linear, so HiGHS can solve the resulting MIP.
# For measures with cones, choose a solver supporting both the cones and integer variables.

discrete_constraints = [
    constraints[1:2]...
    RiskConstraint(Turnover(w0), LessThan(0.6))
    constraints[4:end]...
    RiskConstraint(Cardinality(bounds), LessThan(2))
]
discrete = PortfolioFormulation(MAX_SENSE, objectives, discrete_constraints)
model_mip, w_mip, _ = build_portfolio_model(VolumeMarket(3), discrete, optimizer)
optimize!(model_mip)
sparse_allocation = value.(w_mip)

@test termination_status(model_mip) == MOI.OPTIMAL #src
@test count(x -> abs(x) > 1e-7, sparse_allocation) <= 2 #src
@test sum(abs, sparse_allocation - w0) <= 0.6 + 1e-7 #src
@test sum(sparse_allocation[1:2]) <= 0.7 + 1e-7 #src

# The individual method pages give the math and units for [position bounds](../guide/position_bounds.md),
# [gross leverage](../guide/gross_leverage.md), [turnover](../guide/turnover.md),
# [transaction costs](../guide/transaction_costs.md), [group limits](../guide/group_limits.md),
# and [cardinality](../guide/cardinality.md).
