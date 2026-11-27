void force_win(ft::Runtime& model, unsigned requested) {
    for (unsigned slot = 0; slot < ft::groups; ++slot)
        if (model.bank[slot].active)
            model.bank[slot].residual = slot == requested ? ft::Residual{} : ft::Residual{.55f, .55f};
}

ft::Runtime configured(const fs::path& path, const ft::ApoptosisConfig& settings) {
    auto model = load_free(path);
    require(model.configure_apoptosis(settings), "systems settings rejected");
    model.growth = model.consolidate = false;
    return model;
}

unsigned ticket_test(const fs::path& path, unsigned policy) {
    unsigned rejected = 0;
    for (bool reuse : {false, true}) {
        auto settings = config(policy);
        if (policy == 1) settings.ttl_ticks = 0;
        else settings.r_death = .9f;
        auto model = configured(path, settings);
        model.context_routing = ft::ContextRouting::disabled;
        require(model.recruit({}), "ticket test recruitment failed");
        model.chosen = 1;
        model.step_and_learn({});
        const auto first_generation = model.bank[1].generation;
        model.states[16][0] = 1.f;
        model.bank[1].cues.size = 1;
        model.bank[1].learner.center[0][0] = 1.f;
        model.chosen = 0;
        if (policy == 3) model.bank[1].idle_ticks = 200;
        model.step_and_learn({});
        const auto& dead = model.bank[1];
        require(model.natural_deaths == 1 && model.open_group == ft::groups && !dead.active &&
            dead.generation == first_generation + 1 && !dead.cues.size && dead.learner.center[0][0] == 0.f &&
            dead.learner.covariance == ft::Vec<ft::width + 1>{} && model.states[16] == ft::Feature{},
            "retirement did not clear slot");
        if (reuse) {
            require(model.recruit({}) && model.bank[1].active && model.bank[1].generation == first_generation + 2,
                    "dead slot was not reused with fresh generation");
            model.chosen = 1;
        }
        auto control = model;
        const ft::Delivery delayed{0, true, {.05f, -.07f}, 5};
        const auto expected = control.step_and_learn({});
        const auto actual = model.step_and_learn({}, &delayed);
        require(model.dead_or_recycled_deliveries == 1 && !model.stale && !model.frozen_deliveries,
                "wrong rejection path for obsolete ticket");
        require(frozen_portfolio(model, 1) == frozen_portfolio(control, 1) &&
            model.states == control.states && std::memcmp(expected.data(), actual.data(), sizeof(expected)) == 0,
            "obsolete ticket changed the new bank or output");
        model.step_and_learn({}, &delayed);
        require(model.dead_or_recycled_deliveries == 1 && model.stale == 1, "rejected ticket was replayable");
        ++rejected;
    }
    return rejected;
}

void sparse_test(const fs::path& path) {
    auto s = config(1);
    s.ttl_ticks = 1000;
    auto m = configured(path, s);
    for (unsigned slot = 1; slot < ft::groups; ++slot) require(m.recruit({}), "full fixture recruitment failed");
    m.context_routing = ft::ContextRouting::disabled;
    m.chosen = 4;
    m.bank[2].idle_ticks = 1000;
    m.step({});
    require(m.allocated == 4 && !m.bank[2].active && m.bank[4].active && m.columns() == 28,
            "sparse slot lifecycle failed");
    m.context_routing = ft::ContextRouting::joint;
    force_win(m, 4);
    m.step({});
    require(m.chosen == 4, "routing ignored high sparse slot");
    require(m.recruit({}) && m.bank[2].active && m.open_group == 2 && m.bank[2].generation == 3,
            "recruitment ignored low sparse slot");
    m.bank[4].idle_ticks = 105;
    m.bank[1].idle_ticks = 104;
    m.bank[3].idle_ticks = 106;
    require(m.recruit({}) && m.open_group == 3 && m.pressure_evictions == 1 &&
        m.bank[4].generation == 1 && m.bank[0].pinned, "TTL pressure ranking failed");

    auto curve = configured(path, config(3));
    for (unsigned slot = 1; slot < ft::groups; ++slot) require(curve.recruit({}), "curve fixture recruitment failed");
    curve.chosen = 4;
    curve.bank[4].idle_ticks = 9000;
    curve.bank[1].idle_ticks = 1000;
    curve.bank[1].stability = 5600.f;
    curve.bank[2].idle_ticks = 900;
    require(curve.recruit({}) && curve.open_group == 2 && curve.pressure_evictions == 1 &&
        curve.bank[4].generation == 1 && curve.bank[0].pinned, "curve pressure ranking failed");
}

void open_protection(const fs::path& path) {
    auto settings = config(3);
    settings.r_death = .9f;
    settings.fresh_feedback_ticks = 5;
    settings.probation_timeout = 3;
    auto model = configured(path, settings);
    model.context_routing = ft::ContextRouting::disabled;
    require(model.recruit({}), "probation recruitment failed");
    model.chosen = 1;
    model.step_and_learn({});
    model.chosen = 0;
    model.bank[1].idle_ticks = 200;
    const ft::Delivery d{0, true, {0.f, 0.f}, 0};
    model.step_and_learn({}, &d);
    require(model.bank[1].active && model.bank[1].learner.physical == 1, "fresh feedback did not protect acquisition");
    model.step({});
    require(model.bank[1].active, "acquisition expired before timeout");
    model.step({});
    require(model.natural_deaths == 1 && !model.bank[1].active, "stalled acquisition survived timeout");

    auto freeze = configured(path, config(3));
    require(freeze.recruit({}), "consolidation recruitment failed");
    force_win(freeze, 1);
    freeze.consolidate = true;
    freeze.tick = ft::min_age - 1;
    freeze.bank[1].learner.physical = ft::min_physical;
    freeze.bank[1].learner.covered = ft::classes;
    freeze.step_and_learn({});
    require(freeze.bank[1].freeze == ft::min_age && !freeze.bank[1].capped &&
        freeze.bank[1].stability == config(3).s_cons, "consolidation did not promote stability");
}

std::array<float, 4> spacing_test(const fs::path& path) {
    const auto settings = config(3);
    auto model = configured(path, settings);
    require(model.recruit({}), "spacing recruitment failed");
    const auto s = model.bank[1].stability;
    force_win(model, 1);
    for (unsigned t = 0; t < settings.min_gap * 2; ++t) model.step({});
    const float continuous = model.bank[1].stability - s;
    require(continuous == 0.f && !model.spacing_boosts, "continuous selection raised stability");

    model.bank[1].idle_ticks = 4533;
    model.step({});
    require(model.bank[1].confirm_streak == 1, "glitch did not stage confirmation");
    force_win(model, 0);
    // Hold the bank just above the threshold after the glitch.
    --model.bank[1].idle_ticks;
    model.step({});
    const float glitch = model.bank[1].stability - s;
    require(!model.bank[1].confirm_streak && glitch == 0.f && !model.spacing_boosts,
            "one-tick glitch raised stability or survived debounce");

    auto recall = [&](unsigned idle) {
        auto trial = model;
        trial.bank[1].idle_ticks = idle;
        force_win(trial, 1);
        for (unsigned i = 0; i < settings.confirm_ticks; ++i) trial.step({});
        require(trial.spacing_boosts == 1 && trial.bank[1].idle_ticks == 0 && trial.bank[1].confirm_streak == 0,
                "verified recall did not boost and clear idle");
        return trial.bank[1].stability - s;
    };
    const auto early = recall(343), near = recall(4533);
    require(near > early && early > 0.f, "spacing boost ordering failed");

    auto physical = model;
    physical.context_routing = ft::ContextRouting::disabled;
    physical.chosen = 1;
    for (unsigned i = 0; i < settings.confirm_ticks; ++i) {
        auto snapshot = physical;
        const auto y = snapshot.step({});
        const ft::Delivery d{physical.tick, true, {y[ft::classes], y[ft::classes + 1]}, -1};
        physical.step_and_learn({}, &d);
    }
    require(physical.spacing_boosts == 1 && physical.bank[1].stability - s == near,
            "causally aligned physical agreement did not corroborate recall");
    return {continuous, glitch, early, near};
}

void parity_fixture(const fs::path& path, const fs::path& raw) {
    std::ofstream out(raw / "lifecycle.parity.raw");
    require(out.good(), "cannot open lifecycle parity trace");
    out << std::setprecision(10);
    for (unsigned p : {1u, 3u}) {
        auto c = config(p);
        c.ttl_ticks = 11;
        c.s_prob = 8.f;
        c.s_cons = 32.f;
        c.s_max = 200.f;
        c.min_gap = 3;
        c.confirm_ticks = 4;
        auto model = configured(path, c);
        Random random{0x212bc19fu};
        unsigned wanted = 0, hold = 0;
        for (unsigned t = 0; t < 12000; ++t) {
            const bool attempt = random.next() % 17 == 0 || t < 5;
            if (attempt) model.recruit({});
            if (!hold) {
                wanted = random.next() % ft::groups;
                hold = 1 + random.next() % 12;
            }
            --hold;
            force_win(model, model.bank[wanted].active ? wanted : 0);
            model.step({});
            out << p << ' ' << t << ' ' << attempt << ' ' << wanted << ' ' << model.chosen << ' '
                << model.allocated << ' ' << model.natural_deaths << ' ' << model.pressure_evictions << ' '
                << model.spacing_boosts << ' ' << static_cast<int>(model.last_apoptosis_event.kind) << ' '
                << model.last_apoptosis_event.tick << ' ' << model.last_apoptosis_event.slot;
            for (const auto& b : model.bank)
                out << ' ' << b.active << ' ' << b.generation << ' ' << b.idle_ticks << ' ' << b.confirm_streak
                    << ' ' << b.stability << ' ' << b.retrievability() << ' ' << b.wakeup_r << ' ' << b.quality_sum;
            out << '\n';
        }
    }
    out.flush();
    require(out.good(), "lifecycle parity write failed");
}

unsigned allocator_control() {
    void* (*volatile cpp)(std::size_t) = ::operator new;
    void* (*volatile malloc_call)(std::size_t) = std::malloc;
    void* (*volatile calloc_call)(std::size_t, std::size_t) = std::calloc;
    void* (*volatile realloc_call)(void*, std::size_t) = std::realloc;
    void* (*volatile aligned_call)(std::size_t, std::size_t) = std::aligned_alloc;
    int (*volatile posix_call)(void**, std::size_t, std::size_t) = ::posix_memalign;
    const auto before = allocations;
    void* p = nullptr;
    measure = true;
    std::array<void*, 5> controls{cpp(64), malloc_call(64), calloc_call(1, 64), realloc_call(nullptr, 64),
        aligned_call(64, 64)};
    const bool positive = posix_call(&p, 64, 64) == 0;
    measure = false;
    ::operator delete(controls[0]);
    for (unsigned i = 1; i < controls.size(); ++i) std::free(controls[i]);
    std::free(p);
    require(positive && allocations - before == 6, "allocator positive control failed");
    return allocations - before;
}

void systems(const fs::path& weights, const fs::path& raw) {
    unsigned rejected = 0;
    constexpr unsigned idle = 105001;
    std::cout << "{\"spacing_deltas\":[";
    for (unsigned seed = 0; seed < 3; ++seed) {
        const auto path = free_checkpoint(weights, seed);
        rejected += ticket_test(path, 1) + ticket_test(path, 3);
        sparse_test(path);
        open_protection(path);
        if (seed) std::cout << ',';
        array_json(spacing_test(path));
        auto model = configured(path, config(3));
        require(model.recruit({}), "immortality test recruitment failed");
        model.context_routing = ft::ContextRouting::disabled;
        model.chosen = 1;
        model.states[0][0] = -1.f;
        const auto pinned = frozen_portfolio(model, 0);
        for (unsigned t = 0; t < idle; ++t) model.step({});
        const auto& b = model.bank[0];
        require(b.active && b.pinned && !b.generation && !b.idle_ticks && b.retrievability() == 1.f &&
            model.states[0][0] == -1.f && pinned == frozen_portfolio(model, 0), "bank zero changed while idle");
    }
    parity_fixture(free_checkpoint(weights, 0), raw);
    std::cout << "],\"spacing_wakeup_early_r\":" << 800.f / 1143.f
              << ",\"spacing_wakeup_near_r\":" << 800.f / 5333.f
              << ",\"pinned_idle_ticks_per_seed\":" << idle << ",\"pinned_seeds\":3,\"tickets_tested\":"
              << rejected << ",\"tickets_rejected\":" << rejected << ",\"ticket_corruption_bits\":0"
              << ",\"sparse_pressure_consolidation_and_protection_seeds\":3,\"allocator_controls\":"
              << allocator_control() << ",\"runtime_bytes\":" << sizeof(ft::Runtime) << "}\n";
}

void timing(const fs::path& weights, const fs::path& raw, unsigned core) {
    bind_cpu(core);
    std::ofstream samples(raw / "timing.bin", std::ios::binary);
    require(samples.good(), "cannot open timing samples");
    constexpr unsigned n = 16384, sweeps = 4, shuffle_seed = 14660401u;
    std::mt19937 random(shuffle_seed);
    std::vector<uint64_t> clock_cost;
    clock_cost.reserve(16384);
    for (unsigned k = 0; k < 16384; ++k) {
        const auto begin = std::chrono::steady_clock::now();
        const auto end = std::chrono::steady_clock::now();
        clock_cost.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count());
    }
    std::cout << "{\"core\":" << core << ",\"shuffle_seed\":" << shuffle_seed << ",\"clock_pair_ns\":";
    array_json(quantiles(clock_cost));
    std::cout << ",\"runs\":[";
    uint64_t offset = 0;
    for (unsigned rep = 0; rep < sweeps; ++rep) {
        std::vector<TimingCell> cells;
        for (unsigned seed = 0; seed < 3; ++seed)
            for (unsigned cap = 1; cap <= ft::groups; ++cap)
                for (const bool learn : {false, true})
                    for (const bool curve : {false, true})
                        cells.push_back({seed, rep, cap, curve, learn});
        std::shuffle(cells.begin(), cells.end(), random);
        for (const auto& cell : cells) {
            if (offset) std::cout << ',';
            auto model = configured(free_checkpoint(weights, cell.seed), config(cell.candidate ? 3 : 0));
            prepare(model, cell.capacity, true);
            for (unsigned g = 1; g < cell.capacity; ++g) {
                model.bank[g].freeze = 1;
                if (cell.candidate) model.bank[g].stability = model.apoptosis_config().s_cons;
            }
            time_cell(model, cell, n, samples, offset, true);
            require(model.allocated == cell.capacity && !model.natural_deaths && !model.pressure_evictions,
                    "timing capacity or events changed");
            offset += 2ull * n * sizeof(uint64_t);
        }
    }
    samples.flush();
    require(samples.good(), "timing write failed");
    rusage usage{};
    require(!getrusage(RUSAGE_SELF, &usage), "resource usage unavailable");
    std::cout << "],\"process_peak_rss_kib\":" << usage.ru_maxrss
              << ",\"cpu_core_end\":" << sched_getcpu() << "}\n";
}
