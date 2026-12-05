@testset "trading terms" begin
    @testset "GrossLeverage" begin
        model = Model(DEFAULT_SOLVER)
        w = @variable(model, [1:2])
        @constraint(model, sum(w) == 1.0)
        d = DeterministicSamples(reshape([0.3, -0.2], 2, 1))
        con = RiskConstraint(GrossLeverage(), LessThan(1.4))
        f = PortfolioFormulation(MAX_SENSE, ObjectiveTerm(ExpectedReturn(d)), con)
        pointers = portfolio_model!(model, f, w; record_measures=true)
        optimize!(model)
        @test termination_status(model) == MOI.OPTIMAL
        @test isapprox(value.(w), [1.2, -0.2]; atol=1e-6)
        @test isapprox(norm(value.(w), 1), 1.4; atol=1e-6)
        @test isapprox(value(pointers[uid(con)]), 1.4; atol=1e-6)
        @test isapprox(objective_value(model), 0.4; atol=1e-6)
        fix.(w, [1.3, -0.3])
        optimize!(model)
        @test termination_status(model) == MOI.INFEASIBLE

        # Two uses on affine expressions; minimizing makes both epigraphs tight.
        model = Model(DEFAULT_SOLVER)
        w = @variable(model, [1:2])
        fix.(w, [0.3, -0.2])
        p1 = calculate_measure!(GrossLeverage(), 2 .* w)
        p2 = calculate_measure!(GrossLeverage(), view(w, 1:2))
        @objective(model, Min, p1 + p2)
        optimize!(model)
        @test termination_status(model) == MOI.OPTIMAL
        @test isapprox(value(p1), 1.0; atol=1e-6)
        @test isapprox(value(p2), 0.5; atol=1e-6)

        f_zero = PortfolioFormulation(
            MAX_SENSE,
            ObjectiveTerm(ExpectedReturn(d)),
            RiskConstraint(GrossLeverage(), LessThan(0.0)),
        )
        @test isapprox(portfolio_weights(f_zero, 2, DEFAULT_SOLVER), zeros(2); atol=1e-6)
    end

    @testset "Turnover" begin
        w0 = [0.4, 0.6]
        d = DeterministicSamples(reshape([0.3, 0.1], 2, 1))
        con = RiskConstraint(Turnover(w0), LessThan(0.4))
        f = PortfolioFormulation(MAX_SENSE, ObjectiveTerm(ExpectedReturn(d)), con)
        model, w, pointers = build_portfolio_model(
            VolumeMarket(2), f, DEFAULT_SOLVER; record_measures=true
        )
        optimize!(model)
        @test termination_status(model) == MOI.OPTIMAL
        @test isapprox(value.(w), [0.6, 0.4]; atol=1e-6)
        @test isapprox(norm(value.(w) - w0, 1), 0.4; atol=1e-6)
        @test isapprox(value(pointers[uid(con)]), 0.4; atol=1e-6)
        @test isapprox(objective_value(model), 0.22; atol=1e-6)
        fix.(w, [0.7, 0.3]; force=true)
        optimize!(model)
        @test termination_status(model) == MOI.INFEASIBLE

        f_zero = PortfolioFormulation(
            MAX_SENSE,
            ObjectiveTerm(ExpectedReturn(d)),
            RiskConstraint(Turnover(w0), LessThan(0.0)),
        )
        @test isapprox(portfolio_weights(f_zero, 2, DEFAULT_SOLVER), w0; atol=1e-6)

        model = Model(DEFAULT_SOLVER)
        w = @variable(model, [1:2])
        fix.(w, [0.1, -0.1])
        p1 = calculate_measure!(Turnover([-0.2, 0.3]), w)
        p2 = calculate_measure!(Turnover([-0.2, 0.3]), w .+ 0.0)
        @objective(model, Min, p1 + p2)
        optimize!(model)
        @test termination_status(model) == MOI.OPTIMAL
        @test isapprox(value(p1), 0.7; atol=1e-6)
        @test isapprox(value(p2), 0.7; atol=1e-6)
        @test_throws DimensionMismatch calculate_measure!(Turnover([0.0]), w)
        @test_throws ArgumentError Turnover([Inf])
        @test_throws ArgumentError Turnover([NaN])
    end

    @testset "ProportionalTransactionCost" begin
        w0 = [0.4, 0.6]
        d = DeterministicSamples(reshape([0.3, 0.1], 2, 1))
        for (c, expected, net) in (([0.15, 0.1], w0, 0.18), ([0.05, 0.1], [1.0, 0.0], 0.21))
            cost = ObjectiveTerm(ProportionalTransactionCost(w0, c), -1.0)
            f = PortfolioFormulation(MAX_SENSE, [ObjectiveTerm(ExpectedReturn(d)), cost])
            model, w, pointers = build_portfolio_model(
                VolumeMarket(2), f, DEFAULT_SOLVER; record_measures=true
            )
            optimize!(model)
            @test termination_status(model) == MOI.OPTIMAL
            @test isapprox(value.(w), expected; atol=1e-6)
            @test isapprox(
                value(pointers[uid(cost)]), dot(c, abs.(expected - w0)); atol=1e-6
            )
            @test isapprox(objective_value(model), net; atol=1e-6)
        end

        # Fixed purchases/sales, affine inputs, unequal rates and minimization sign.
        model = Model(DEFAULT_SOLVER)
        w = @variable(model, [1:2])
        fix.(w, [0.1, -0.1])
        cost = ProportionalTransactionCost([-0.2, 0.3], [0.02, 0.03])
        p1 = calculate_measure!(cost, w)
        p2 = calculate_measure!(cost, w .+ 0.0)
        @objective(model, Min, p1 + p2)
        optimize!(model)
        @test termination_status(model) == MOI.OPTIMAL
        @test isapprox(value(p1), 0.018; atol=1e-6)
        @test isapprox(value(p2), 0.018; atol=1e-6)

        # A cost cap binds at w = (0.6, 0.4), with cost .2*.1 + .2*.2 = .06.
        capped = PortfolioFormulation(
            MAX_SENSE,
            ObjectiveTerm(ExpectedReturn(d)),
            RiskConstraint(ProportionalTransactionCost(w0, [0.1, 0.2]), LessThan(0.06)),
        )
        @test isapprox(portfolio_weights(capped, 2, DEFAULT_SOLVER), [0.6, 0.4]; atol=1e-6)

        free = PortfolioFormulation(
            MAX_SENSE,
            [
                ObjectiveTerm(ExpectedReturn(d)),
                ObjectiveTerm(ProportionalTransactionCost(w0, zeros(2)), -1.0),
            ],
        )
        @test isapprox(portfolio_weights(free, 2, DEFAULT_SOLVER), [1.0, 0.0]; atol=1e-6)
        @test_throws DimensionMismatch ProportionalTransactionCost(w0, [0.1])
        @test_throws DimensionMismatch calculate_measure!(
            ProportionalTransactionCost([0.0], [0.1]), w
        )
        @test_throws ArgumentError ProportionalTransactionCost(w0, [-0.1, 0.1])
        @test_throws ArgumentError ProportionalTransactionCost(w0, [NaN, 0.1])
        @test_throws ArgumentError ProportionalTransactionCost(w0, [Inf, 0.1])
        @test_throws ArgumentError ProportionalTransactionCost([NaN], [0.1])
    end
end
