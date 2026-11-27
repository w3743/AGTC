void force_win(ft::Runtime& model, unsigned requested, bool matched = true) {
    for (unsigned slot = 0; slot < ft::groups; ++slot)
        if (model.bank[slot].active)
            model.bank[slot].residual = slot == requested ? ft::Residual{matched ? 0.f : .1f, 0.f} : ft::Residual{.55f, .55f};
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
        const auto settings = config(policy);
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
        model.bank[1].idle_ticks = policy == 3 ? 4533 : settings.ttl_ticks;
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
    const auto s = config(1);
    auto m = configured(path, s);
    for (unsigned slot = 1; slot < ft::groups; ++slot) require(m.recruit({}), "full fixture recruitment failed");
    m.context_routing = ft::ContextRouting::disabled;
    m.chosen = 4;
    m.bank[2].idle_ticks = s.ttl_ticks;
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
    for (unsigned slot = 1; slot < ft::groups; ++slot)
        require(curve.recruit({}), "curve fixture recruitment failed");
    curve.chosen = 4;
    for (const unsigned slot : {1u, 2u}) {
        curve.bank[slot].freeze = 1;
        curve.bank[slot].stability = curve.apoptosis_config().s_cons;
    }
    curve.bank[1].stability *= 2.f;
    curve.bank[1].idle_ticks = 96000;
    curve.bank[2].idle_ticks = 6000;
    require(curve.bank[1].retrievability() < curve.bank[2].retrievability(), "pressure fixture R order");
    // Fresh probation loses first, then the one-shot despite its higher raw R.
    require(curve.recruit({}) && curve.open_group == 3 && curve.pressure_evictions == 1,
            "pressure did not prefer probation");
    curve.bank[3].freeze = 1;
    curve.bank[3].stability = curve.apoptosis_config().s_cons;
    require(curve.recruit({}) && curve.open_group == 2 && curve.pressure_evictions == 2 &&
        curve.bank[1].generation == 1 && curve.bank[4].generation == 1 && curve.bank[0].pinned,
        "pressure did not protect spaced expert over one-shot");
}

void open_protection(const fs::path& path) {
    const auto settings = config(3);
    auto model = configured(path, settings);
    model.context_routing = ft::ContextRouting::disabled;
    require(model.recruit({}), "probation recruitment failed");
    model.chosen = 1;
    model.step_and_learn({});
    model.chosen = 0;
    model.bank[1].idle_ticks = 4533;
    const ft::Delivery d{0, true, {0.f, 0.f}, 0};
    model.step_and_learn({}, &d);
    require(model.bank[1].active && model.bank[1].learner.physical == 1, "fresh feedback did not protect acquisition");
    model.step({});
    require(model.bank[1].active, "acquisition expired before timeout");
    model.tick = settings.probation_timeout;
    model.bank[1].feedback_tick = model.tick;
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

void promote_for_fixture(ft::Runtime& model, unsigned slot) {
    model.bank[slot].freeze = model.tick + 1;
    model.bank[slot].stability = model.apoptosis_config().s_cons;
    model.open_group = ft::groups;
}

ft::Runtime consolidated_fixture(const fs::path& path) {
    auto model = configured(path, config(3));
    require(model.recruit({}), "spacing recruitment failed");
    promote_for_fixture(model, 1);
    model.context_routing = ft::ContextRouting::residual_only;
    return model;
}

void cue_rehearsal_test(const fs::path& path) {
    auto model = consolidated_fixture(path);
    model.context_routing = ft::ContextRouting::joint;
    model.bank[0].cues.size = model.bank[1].cues.size = 1;
    model.bank[0].cues.center[0][2] = 1.f;
    model.bank[1].cues.center[0][0] = 1.f;
    force_win(model, 1);
    const auto write = [&](unsigned dimension) {
        ft::Frame frame{};
        frame[47] = 1.f;
        frame[18 + dimension] = frame[31 + dimension] = 1.f;
        for (unsigned i = 0; i < 8; ++i) model.step(frame);
        model.step({});
        model.step({});
    };
    write(0);
    auto& bank = model.bank[1];
    bank.idle_ticks = 10000;
    const auto& settings = model.apoptosis_config();
    for (unsigned i = 0; i < settings.confirm_ticks * 2; ++i) model.step({});
    require(model.chosen == 1 && bank.confirm_streak == settings.confirm_ticks &&
            !bank.spacing_evidence && !model.spacing_boosts && bank.idle_ticks > 10000,
            "stale cue awarded a boost without a completed write");
    write(1);
    require(model.chosen == 1 && !bank.confirm_streak && !bank.spacing_evidence &&
            !model.spacing_boosts && bank.idle_ticks > 10000 && bank.stability == settings.s_cons,
            "wrong-regime fallback cleared idle or awarded a boost");
    write(0);
    require(model.chosen == 1 && bank.spacing_evidence && bank.confirm_streak,
            "matched completed cue did not latch evidence");
    for (unsigned i = 0; i < settings.confirm_ticks; ++i) model.step({});
    require(model.spacing_boosts == 1 && !bank.idle_ticks && bank.stability > settings.s_cons,
            "verified cue did not confirm recall");
}

std::array<float, 5> spacing_test(const fs::path& path) {
    auto model = consolidated_fixture(path);
    const auto& settings = model.apoptosis_config();
    auto& bank = model.bank[1];
    const float s = bank.stability;
    force_win(model, 1);
    for (unsigned t = 0; t < settings.min_gap * 2; ++t) model.step({});
    const float continuous = bank.stability - s;
    require(continuous == 0.f && !model.spacing_boosts, "continuous selection raised stability");

    bank.idle_ticks = 10000;
    model.step({});
    require(bank.confirm_streak == 1, "glitch did not stage confirmation");
    force_win(model, 0);
    model.step({});
    const float glitch = bank.stability - s;
    require(!bank.confirm_streak && glitch == 0.f && !model.spacing_boosts && bank.idle_ticks == 10002,
            "one-tick glitch raised stability or reset idle");

    force_win(model, 1);
    model.step({});
    require(bank.confirm_streak == 1, "innovation mismatch fixture missed candidate");
    force_win(model, 1, false);
    for (unsigned i = 0; i < settings.confirm_ticks * 2; ++i) model.step({});
    const float mismatch = bank.stability - s;
    require(model.chosen == 1 && !bank.confirm_streak && mismatch == 0.f && !model.spacing_boosts,
            "wrong physical fallback raised stability");

    auto open = model;
    require(open.recruit({}), "open-acquisition fixture failed to recruit");
    force_win(open, 1);
    for (unsigned i = 0; i < settings.confirm_ticks * 2; ++i) open.step({});
    require(open.chosen == 1 && !open.bank[1].confirm_streak &&
            open.bank[1].idle_ticks > bank.idle_ticks && !open.spacing_boosts,
            "reactivation occurred during open acquisition");

    const auto recall = [&](unsigned idle) {
        auto trial = model;
        trial.bank[1].idle_ticks = idle;
        force_win(trial, 1);
        for (unsigned i = 0; i < settings.confirm_ticks; ++i) trial.step({});
        require(trial.spacing_boosts == 1 && !trial.bank[1].idle_ticks && !trial.bank[1].confirm_streak,
                "verified recall did not boost and clear idle");
        return trial.bank[1].stability - s;
    };
    const auto early = recall(5143), near = recall(107950);
    require(near > early && early > 0.f, "spacing boost ordering failed");
    cue_rehearsal_test(path);
    return {continuous, glitch, mismatch, early, near};
}

void dormancy(const fs::path& weights) {
    constexpr unsigned recall_gap = 105000, gap = 120001;
    std::cout << '[';
    bool first = true;
    for (unsigned seed = 0; seed < 3; ++seed) {
        const auto path = free_checkpoint(weights, seed);
        for (const bool rehearse : {false, true}) {
            auto model = consolidated_fixture(path);
            const auto s_cons = model.apoptosis_config().s_cons;
            float recall_r = 0.f;
            const Observation quiet{};
            if (rehearse) {
                force_win(model, 0);
                for (unsigned i = 0; i < recall_gap; ++i) model.step(quiet.frame);
                require(model.bank[1].active && !model.spacing_boosts &&
                        model.bank[1].idle_ticks == recall_gap, "near-death fixture prelude failed");
                recall_r = model.bank[1].retrievability();
                force_win(model, 1);
                for (unsigned i = 0; i < model.apoptosis_config().confirm_ticks; ++i) model.step(quiet.frame);
                require(model.spacing_boosts == 1 && !model.bank[1].idle_ticks && model.bank[1].stability > s_cons,
                        "near-death rehearsal failed");
            }
            const float stability = model.bank[1].stability;
            force_win(model, 0);
            Replay audit(3);
            unsigned death_idle = 0;
            float death_r = 0.f;
            for (unsigned i = 1; i <= gap; ++i) {
                audit.run(model, quiet, false, nullptr);
                if (!death_idle && !model.bank[1].active) {
                    death_idle = i;
                    death_r = model.last_apoptosis_event.retrievability;
                }
            }
            audit.finish(model);
            if (!first) std::cout << ',';
            first = false;
            std::cout << "{\"seed\":" << seed << ",\"rehearsed\":" << rehearse
                      << ",\"gap\":" << gap << ",\"recall_gap\":" << (rehearse ? recall_gap : 0)
                      << ",\"recall_r\":" << recall_r << ",\"pre_dormancy_s\":" << stability
                      << ",\"death_idle\":" << death_idle << ",\"death_r\":" << death_r
                      << ",\"final_r\":" << model.bank[1].retrievability()
                      << ",\"pinned\":" << (model.bank[0].active && model.bank[0].pinned)
                      << ",\"lifecycle\":";
            audit.stats();
            std::cout << '}';
        }
    }
    std::cout << "]\n";
}

void parity_fixture(const fs::path& path, const fs::path& raw) {
    std::ofstream out(raw / "lifecycle.parity.raw");
    require(out.good(), "cannot open lifecycle parity trace");
    out << std::setprecision(17);
    for (const unsigned p : {1u, 3u}) {
        auto model = configured(path, config(p));
        model.context_routing = ft::ContextRouting::residual_only;
        Random random{0x212bc19fu};
        unsigned wanted = 0, hold = 0;
        for (unsigned t = 0; t < 12000; ++t) {
            const bool attempt = random.next() % 71 == 0 || t < 5;
            const bool promote = random.next() % 2 == 0;
            if (attempt && model.recruit({})) {
                if (p == 3 && promote) promote_for_fixture(model, model.open_group);
                model.open_group = ft::groups;
            }
            if (!hold) {
                wanted = random.next() % ft::groups;
                hold = 1 + random.next() % 64;
            }
            --hold;
            const bool matched = random.next() % 31 != 0;
            const unsigned age_bank = 1 + random.next() % (ft::groups - 1);
            const unsigned gap = random.next() % 31 == 0 ? 128 + random.next() % 120000 : 0;
            if (model.bank[age_bank].active) model.bank[age_bank].idle_ticks += gap;
            force_win(model, model.bank[wanted].active ? wanted : 0, matched);
            model.step({});
            out << p << ' ' << t << ' ' << attempt << ' ' << promote << ' ' << wanted << ' ' << matched << ' '
                << age_bank << ' ' << gap << ' ' << model.chosen << ' ' << model.allocated << ' '
                << model.natural_deaths << ' ' << model.pressure_evictions << ' ' << model.spacing_boosts << ' '
                << static_cast<int>(model.last_apoptosis_event.kind) << ' ' << model.last_apoptosis_event.tick
                << ' ' << model.last_apoptosis_event.slot << ' ' << model.last_apoptosis_event.generation;
            for (const auto& b : model.bank)
                out << ' ' << b.active << ' ' << (b.freeze != 0) << ' ' << b.generation << ' ' << b.idle_ticks
                    << ' ' << b.confirm_streak << ' ' << b.spacing_evidence << ' ' << b.stability << ' '
                    << b.retrievability() << ' ' << b.wakeup_r << ' ' << b.quality_sum;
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
    constexpr unsigned idle = 120001;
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
    std::cout << "],\"spacing_wakeup_early_r\":" << 12000.f / 17143.f
              << ",\"spacing_wakeup_near_r\":" << 12000.f / 119950.f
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
