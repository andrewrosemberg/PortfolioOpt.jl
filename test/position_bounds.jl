@testset "PositionBounds" begin
    d = DeterministicSamples(reshape([0.3, 0.2, -0.1], 3, 1))
    bounds = PositionBounds([0.0, 0.1, 0.0], [0.4, 0.8, 1.0])
    con = RiskConstraint(bounds, EqualTo(0.0))
    f = PortfolioFormulation(MAX_SENSE, ObjectiveTerm(ExpectedReturn(d)), con)
    market = VolumeMarket(3)
    model, w, pointers = build_portfolio_model(
        market, f, DEFAULT_SOLVER; record_measures=true
    )
    optimize!(model)
    @test termination_status(model) == MOI.OPTIMAL
    @test isapprox(value.(w), [0.4, 0.6, 0.0]; atol=1e-6)
    @test all(bounds.lower .- 1e-6 .<= value.(w) .<= bounds.upper .+ 1e-6)
    @test isapprox(objective_value(model), 0.24; atol=1e-6)
    @test value(pointers[uid(con)]) == 0.0

    # A lower bound on the asset with negative return binds.
    f_lower = PortfolioFormulation(
        MAX_SENSE,
        ObjectiveTerm(ExpectedReturn(d)),
        RiskConstraint(PositionBounds([0.0, 0.0, 0.2], [0.4, 0.8, Inf]), EqualTo(0.0)),
    )
    @test isapprox(
        portfolio_weights(f_lower, 3, DEFAULT_SOLVER), [0.4, 0.4, 0.2]; atol=1e-6
    )

    # Explicit long-only bounds also work on unrestricted variables and affine expressions.
    model = Model(DEFAULT_SOLVER)
    w = @variable(model, [1:2])
    calculate_measure!(PositionBounds(zeros(2), fill(Inf, 2)), 2 .* w)
    calculate_measure!(PositionBounds(fill(-Inf, 2), [0.6, 0.4]), w)
    @objective(model, Max, sum(w))
    optimize!(model)
    @test termination_status(model) == MOI.OPTIMAL
    @test isapprox(value.(w), [0.6, 0.4]; atol=1e-6)
    fix(w[1], -0.1; force=true)
    optimize!(model)
    @test termination_status(model) == MOI.INFEASIBLE

    @test_throws DimensionMismatch PositionBounds([0.0], ones(2))
    @test_throws ArgumentError PositionBounds([1.0], [0.0])
    @test_throws ArgumentError PositionBounds([NaN], [1.0])
    @test_throws ArgumentError PositionBounds([Inf], [Inf])
    @test_throws ArgumentError PositionBounds([-Inf], [-Inf])
    @test_throws DimensionMismatch calculate_measure!(bounds, w)
end
