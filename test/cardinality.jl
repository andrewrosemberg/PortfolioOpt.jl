using HiGHS

@testset "Cardinality" begin
    optimizer = optimizer_with_attributes(HiGHS.Optimizer, "output_flag" => false)
    d = DeterministicSamples(reshape([0.3, 0.2, 0.1], 3, 1))
    bounds = PositionBounds(zeros(3), fill(0.6, 3))
    for (K, expected, obj) in (
        (0, zeros(3), 0.0),
        (1, [0.6, 0.0, 0.0], 0.18),
        (2, [0.6, 0.4, 0.0], 0.26),
        (3, [0.6, 0.4, 0.0], 0.26),
    )
        con = RiskConstraint(Cardinality(bounds), LessThan(K))
        f = PortfolioFormulation(MAX_SENSE, ObjectiveTerm(ExpectedReturn(d)), con)
        model, w, pointers = build_portfolio_model(
            VolumeMarket(3), f, optimizer; record_measures=true
        )
        optimize!(model)
        @test termination_status(model) == MOI.OPTIMAL
        @test isapprox(value.(w), expected; atol=1e-7)
        @test count(x -> abs(x) > 1e-7, value.(w)) <= K
        @test all(-1e-7 .<= value.(w) .<= bounds.upper .+ 1e-7)
        @test value(pointers[uid(con)]) <= K + 1e-7
        @test isapprox(objective_value(model), obj; atol=1e-7)
        if K == 1
            fix.(w, [0.3, 0.3, 0.0]; force=true)
            optimize!(model)
            @test termination_status(model) == MOI.INFEASIBLE
        end
    end

    # Signed bounds supply distinct big-M values; shorting the first asset is optimal.
    model = Model(optimizer)
    w = @variable(model, [1:2])
    d_short = DeterministicSamples(reshape([-0.3, 0.2], 2, 1))
    cardinality = RiskConstraint(Cardinality([-0.8, -0.6], [0.4, 0.5]), LessThan(1))
    f = PortfolioFormulation(MAX_SENSE, ObjectiveTerm(ExpectedReturn(d_short)), cardinality)
    portfolio_model!(model, f, w)
    optimize!(model)
    @test termination_status(model) == MOI.OPTIMAL
    @test isapprox(value.(w), [-0.8, 0.0]; atol=1e-7)
    @test isapprox(objective_value(model), 0.24; atol=1e-7)

    # Positive lower bounds remain unconditional: they require selection.
    for (l, u, expected_status) in
        (([0.1, 0.0], [0.6, 0.0], MOI.INFEASIBLE), (zeros(2), zeros(2), MOI.OPTIMAL))
        f = PortfolioFormulation(
            MAX_SENSE,
            ObjectiveTerm(ExpectedReturn(d_short)),
            RiskConstraint(Cardinality(l, u), LessThan(0)),
        )
        model, _, _ = build_portfolio_model(VolumeMarket(2), f, optimizer)
        optimize!(model)
        @test termination_status(model) == expected_status
    end

    # Repeated use and affine inputs do not register named model objects.
    model = Model(optimizer)
    x = @variable(model, [1:2])
    fix.(x, [0.2, 0.0])
    term = Cardinality(zeros(2), ones(2))
    p1 = calculate_measure!(term, x)
    p2 = calculate_measure!(term, x .+ 0.0)
    @objective(model, Min, p1 + p2)
    optimize!(model)
    @test termination_status(model) == MOI.OPTIMAL
    @test value(p1) == 1.0
    @test value(p2) == 1.0
    @test_throws ArgumentError Cardinality([0.0], [Inf])
    @test_throws ArgumentError Cardinality([-Inf], [1.0])
    @test_throws DimensionMismatch Cardinality([0.0], ones(2))
    @test_throws ArgumentError Cardinality([1.0], [0.0])
    @test_throws DimensionMismatch calculate_measure!(Cardinality(zeros(3), ones(3)), x)
end
