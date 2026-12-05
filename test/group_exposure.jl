@testset "GroupExposure" begin
    d = DeterministicSamples(reshape([0.4, 0.3, 0.2, 0.05], 4, 1))
    group = GroupExposure([1, 2])
    lower = RiskConstraint(group, GreaterThan(0.2))
    upper = RiskConstraint(group, LessThan(0.6))
    other = RiskConstraint(GroupExposure([3, 4]), GreaterThan(0.3))
    # Groups may overlap; the second group's floor forces w2 = .2.
    overlap = RiskConstraint(GroupExposure([2, 4]), GreaterThan(0.2))
    f = PortfolioFormulation(
        MAX_SENSE, ObjectiveTerm(ExpectedReturn(d)), [lower, upper, other, overlap]
    )
    model, w, pointers = build_portfolio_model(
        VolumeMarket(4), f, DEFAULT_SOLVER; record_measures=true
    )
    optimize!(model)
    @test termination_status(model) == MOI.OPTIMAL
    @test isapprox(value.(w), [0.4, 0.2, 0.4, 0.0]; atol=1e-6)
    @test isapprox(value(pointers[uid(upper)]), 0.6; atol=1e-6)
    @test isapprox(value(pointers[uid(overlap)]), 0.2; atol=1e-6)
    @test isapprox(objective_value(model), 0.30; atol=1e-6)
    fix.(w, [0.5, 0.2, 0.3, 0.0]; force=true)
    optimize!(model)
    @test termination_status(model) == MOI.INFEASIBLE

    # A lower limit on a less profitable sector binds.
    f_lower = PortfolioFormulation(
        MAX_SENSE,
        ObjectiveTerm(ExpectedReturn(d)),
        RiskConstraint(GroupExposure(3:4), GreaterThan(0.3)),
    )
    @test isapprox(
        portfolio_weights(f_lower, 4, DEFAULT_SOLVER), [0.7, 0.0, 0.3, 0.0]; atol=1e-6
    )

    model = Model(DEFAULT_SOLVER)
    x = @variable(model, [1:2])
    fix.(x, [0.5, -0.2])
    net = calculate_measure!(GroupExposure(1:2), x .+ 0.0)
    empty_group = calculate_measure!(GroupExposure(Int[]), x)
    @objective(model, Max, net)
    optimize!(model)
    @test termination_status(model) == MOI.OPTIMAL
    @test isapprox(value(net), 0.3; atol=1e-6)
    @test value(empty_group) == 0.0
    @test_throws ArgumentError GroupExposure([1, 1])
    @test_throws ArgumentError GroupExposure([0])
    @test_throws ArgumentError GroupExposure([1.5])
    @test_throws ArgumentError GroupExposure([true])
    @test_throws ArgumentError calculate_measure!(GroupExposure([3]), x)
end
