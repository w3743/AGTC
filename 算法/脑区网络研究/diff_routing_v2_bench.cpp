// Share the exact Scale world, generator, metric and serialization helpers.
#define main edge_scale_reference_entry
#include "edge_scale_v1_bench.cpp"
#undef main
#include "diff_routing_v2_runtime.hpp"

#if defined(DIFF_ROUTING_V8)
using Candidate = diff_routing_v2::CandidateImpl<diff_routing_v5::kind,
    diff_routing_v2::MGUCentring::gate_only, 55, DIFF_ROUTING_V8>;
#elif defined(DIFF_ROUTING_V7)
using Candidate = diff_routing_v2::CandidateImpl<diff_routing_v5::kind,
    diff_routing_v2::MGUCentring::gate_only, DIFF_ROUTING_V7>;
#elif defined(DIFF_ROUTING_V6)
using Candidate = diff_routing_v2::CandidateImpl<diff_routing_v5::kind,
    diff_routing_v2::MGUCentring::DIFF_ROUTING_V6>;
#elif defined(DIFF_ROUTING_V5)
using Candidate = diff_routing_v2::CandidateImpl<diff_routing_v5::kind>;
#elif defined(DIFF_ROUTING_V4)
using Candidate = diff_routing_v2::CandidateImpl<diff_routing_v4::kind>;
#elif defined(DIFF_ROUTING_V3)
using Candidate = diff_routing_v2::CandidateImpl<diff_routing_v2::bounded_kind>;
#else
using diff_routing_v2::Candidate;
#endif

#if defined(DIFF_ROUTING_V3) || defined(DIFF_ROUTING_V4) || defined(DIFF_ROUTING_V5) \
 || defined(DIFF_ROUTING_V6) || defined(DIFF_ROUTING_V7) || defined(DIFF_ROUTING_V8)
#define DIFF_ROUTING_AUDIT_BOUNDS
#endif
#if defined(DIFF_ROUTING_V6) || defined(DIFF_ROUTING_V7) || defined(DIFF_ROUTING_V8)
#define DIFF_ROUTING_AUDIT_TRANSITION
#endif
#if defined(DIFF_ROUTING_V7) || defined(DIFF_ROUTING_V8)
#define DIFF_ROUTING_AUDIT_GATE_FLOOR
#endif

void audit_route(diff_routing_v2::RoutingAudit& audit, const Candidate& model) {
    audit.record(model.last_route, model.slot[model.chosen], model.gated(), model.entmax(),
                 model.normalized_readout(), model.floored_fast_gate());
}

Candidate load_candidate(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path.string());
    return Candidate(in);
}

std::string frozen_bytes(const diff_routing_v2::Slot& slot) {
    std::string bytes;
    auto append = [&](const auto& field) {
        bytes.append(reinterpret_cast<const char*>(&field), sizeof(field));
    };
    append(slot.prototype);
    append(slot.learner.center);
    append(slot.learner.hits);
    append(slot.learner.correction);
    append(slot.learner.covariance);
    append(slot.learner.samples);
    for (size_t i = 0; i < slot.size; ++i) {
        const auto& c = slot.columns[i];
        const auto& row = slot.router[i];
        append(c.drive.weight); append(c.drive.bias); append(row.weight); append(row.bias);
        append(c.tau); append(c.write); append(c.edges);
        if (slot.modulation) {
            const auto& m = slot.modulation[i];
            append(m.gate.weight); append(m.gate.bias); append(m.rate);
        }
    }
    return bytes;
}

void activity(std::ostream& out, const std::array<uint64_t, 4>& hist) {
    const auto total = std::accumulate(hist.begin(), hist.end(), uint64_t{0});
    if (!total) { out << "null"; return; }
    const auto quantile = [&](unsigned pct) {
        uint64_t accum = 0;
        for (unsigned i = 0; i < hist.size(); ++i) {
            accum += hist[i];
            if (accum * 100 >= total * pct) return i;
        }
        throw std::runtime_error("invalid activity histogram");
    };
    out << "{\"histogram\":[" << hist[0] << ',' << hist[1] << ',' << hist[2] << ',' << hist[3]
        << "],\"mean\":" << static_cast<double>(hist[1] + 2 * hist[2] + 3 * hist[3]) / total
        << ",\"p95\":" << quantile(95) << ",\"p99\":" << quantile(99) << ",\"max\":" << quantile(100) << '}';
}

void routing_report(const diff_routing_v2::RoutingAudit& audit) {
    activity(std::cout, audit.active_histogram);
    const auto total = std::accumulate(audit.native_histogram.begin(), audit.native_histogram.end(), uint64_t{0});
    const auto allowed = audit.native_histogram[1] + audit.native_histogram[2];
    auto list = [](const auto& values) {
        std::cout << '[';
        for (size_t i = 0; i < values.size(); ++i) std::cout << (i ? "," : "") << values[i];
        std::cout << ']';
    };
    std::cout << ",\"native_fast_support\":";
    list(audit.native_histogram);
    std::cout << ",\"native_le2_fraction\":" << static_cast<double>(allowed) / total
              << ",\"clipped_ticks\":" << total - allowed
              << ",\"mean_forward_macs\":" << static_cast<double>(audit.forward_macs) / total
              << ",\"reachable_initial_fast\":"
              << std::ranges::count_if(audit.initial_visits, [](uint64_t n) { return n > 0; })
              << ",\"initial_fast_visits\":";
    list(audit.initial_visits);
}

void rewire(Candidate& model, unsigned draw) {
    Random rng{(974563u + draw * 19837u) | 1u};
    for (size_t c = 0; c < model.slot[0].size; ++c) {
        auto& edges = model.slot[0].columns[c].edges;
        for (int k = 0; k < 256; ++k) {
            auto& a = edges[rng.next() % edges.size()];
            auto& b = edges[rng.next() % edges.size()];
            if (a.source == b.source || a.target == b.target) continue;
            const auto occupied = [&](uint32_t source, uint32_t target) {
                return std::ranges::any_of(edges, [&](const Edge& e) { return e.source == source && e.target == target; });
            };
            if (!occupied(b.source, a.target) && !occupied(a.source, b.target)) std::swap(a.source, b.source);
        }
    }
}

void diff_ood(const fs::path& weights, unsigned seed, int impairment, int lesion, unsigned draw, bool calibrated) {
    auto model = load_candidate(weights);
    const auto fault = static_cast<Fault>(impairment);
    if (calibrated) {
        World train(8521971u + seed * 4019u);
        for (unsigned t = 0; t < diff_routing_v2::default_credit; ++t) {
            const auto o = train.next(0);
            model.step_and_learn(o.frame, {o.target, o.label});
        }
    }
    model.lesion = static_cast<Lesion>(lesion);
    if (model.lesion == Lesion::rewire) rewire(model, draw);
    diff_routing_v2::RoutingAudit audit;
    World world(1723283u + seed * 4289u, fault);
    Metric full, phase, nonvisual, impulse;
    uint64_t nonzero_visual = 0, nonvisual_writes = 0;
    std::array<unsigned, classes> label_count{};
    for (unsigned t = 0; t < 16384; ++t) {
        const auto impulse_count = world.impulses;
        const auto o = world.next(0);
        const auto y = model.step(o.frame);
        audit_route(audit, model);
        full.add(y, o);
        if (world.impulses > impulse_count) impulse.add(y, o);
        if (t % 240 < 120) phase.add(y, o);
        const bool in_fault = fault != Fault::nominal &&
            (fault != Fault::freeze || (t % 240 < 120 && world.last_write > t / 240 * 240));
        if (in_fault) {
            nonvisual_writes += t == world.last_write && o.frame[47] > .5f;
            nonzero_visual += std::count_if(o.frame.begin() + 31, o.frame.begin() + 44,
                                            [](float x) { return x != 0.f; });
            if (o.label >= 0) {
                nonvisual.add(y, o);
                ++label_count[o.label];
            }
        }
    }
    std::cout << "{\"seed\":" << seed << ",\"model\":" << model.kind << ",\"fault\":" << impairment
              << ",\"lesion\":" << lesion << ",\"draw\":" << draw << ",\"calibrated\":"
              << (calibrated ? "true" : "false") << ",\"full\":";
    full.print(std::cout);
    if (impairment) {
        std::cout << ",\"impulse_ticks\":";
        impulse.print(std::cout);
    }
    std::cout << ",\"phase120\":";
    phase.print(std::cout);
    if (fault != Fault::nominal) {
        if (!nonvisual.queries || !nonzero_visual || !nonvisual_writes) throw std::runtime_error("empty fault cohort");
        std::cout << ",\"nonvisual\":";
        nonvisual.print(std::cout);
        std::cout << ",\"nonvisual_majority_fraction\":"
                  << static_cast<double>(*std::max_element(label_count.begin(), label_count.end())) / nonvisual.queries
                  << ",\"in_fault_writes\":" << nonvisual_writes << ",\"nonzero_visual_samples\":" << nonzero_visual;
    }
    std::cout << ",\"sensor_slots\":" << world.observed_slots << ",\"dropout_draws\":" << world.dropped
              << ",\"impulse_draws\":" << world.impulses << ",\"frozen_slots\":" << world.frozen << ",\"activity\":";
    routing_report(audit);
    std::cout << "}\n";
}

#ifdef DIFF_ROUTING_AUDIT_TRANSITION
struct TransitionProbe {
    Metric base, no_intercept;
    uint64_t fast_gates = 0, sigmoid_tails = 0;
    std::array<double, 2> intercept_squares{};
#ifdef DIFF_ROUTING_AUDIT_GATE_FLOOR
    uint64_t sigmoid_low_tails = 0;
    float min_modulation = 1.f, max_modulation = 0.f;
#endif

    void record(const Candidate& model, const Frame& x, const Output& y, const Observation& o) {
        const auto& slot = model.slot[model.chosen];
        base.add(model.head(model.last_feature), o);
        auto without_intercept = y;
        for (int axis = 0; axis < 2; ++axis) {
            const float intercept = slot.learner.correction[axis][width];
            intercept_squares[axis] += static_cast<double>(intercept) * intercept;
            without_intercept[classes + axis] -= intercept;
        }
        no_intercept.add(without_intercept, o);
        if (!model.chosen || !model.bounded()) return;
        Frame local;
        const auto& gate_input = model.fast_gate_input(x, slot, local);
        for (int lane = 0; lane < 2; ++lane) {
            const int id = model.last_route.ids[lane];
            if (id < 0) continue;
            const float gate = sigmoid(slot.modulation[id].gate(gate_input)[0]);
            ++fast_gates;
            sigmoid_tails += gate <= .05f || gate >= .95f;
#ifdef DIFF_ROUTING_AUDIT_GATE_FLOOR
            sigmoid_low_tails += gate <= .05f;
            const float modulation = model.fast_gate_modulation(gate);
            min_modulation = std::min(min_modulation, modulation);
            max_modulation = std::max(max_modulation, modulation);
#endif
        }
    }

    void print(std::ostream& out) const {
        out << ",\"stage0_base\":";
        base.print(out);
        out << ",\"without_frozen_intercept\":";
        no_intercept.print(out);
        out << ",\"intercept_rms_by_axis\":[" << std::sqrt(intercept_squares[0] / base.count)
            << ',' << std::sqrt(intercept_squares[1] / base.count) << ']'
            << ",\"recruited_fast_gates\":" << fast_gates << ",\"sigmoid_tail_gates\":" << sigmoid_tails;
#ifdef DIFF_ROUTING_AUDIT_GATE_FLOOR
        out << ",\"sigmoid_low_tail_gates\":" << sigmoid_low_tails;
        if (fast_gates)
            out << ",\"min_gate_modulation\":" << min_modulation
                << ",\"max_gate_modulation\":" << max_modulation;
#endif
    }
};
#endif

#ifdef DIFF_ROUTING_V8
bool same_fast_weights(const diff_routing_v2::Slot& bank, int index,
                       const diff_routing_v2::Slot& stage0, int source) {
    const auto& a = bank.columns[index];
    const auto& b = stage0.columns[source];
    const auto& m = bank.modulation[index];
    const auto& n = stage0.modulation[source];
    const auto equal = [](const auto& x, const auto& y) { return std::memcmp(&x, &y, sizeof(x)) == 0; };
    return equal(a.drive.weight, b.drive.weight) && equal(a.drive.bias, b.drive.bias)
        && equal(a.edges, b.edges) && equal(m.gate.weight, n.gate.weight)
        && equal(m.gate.bias, n.gate.bias) && equal(m.rate, n.rate);
}
#endif

void diff_lifetime(const fs::path& weights, unsigned seed
#ifdef DIFF_ROUTING_V8
                   , const fs::path& donor_weights = {}
#endif
                   ) {
    auto model = load_candidate(weights);
#ifdef DIFF_ROUTING_V8
    std::unique_ptr<Candidate> donor;
    if (!donor_weights.empty()) {
        donor.reset(new Candidate(load_candidate(donor_weights)));
        if (!model.bounded() || !donor->bounded())
            throw std::runtime_error("fast-weight control requires two MGU checkpoints");
    }
    unsigned exact_copies = 0, donor_copies = 0;
#endif
    World world(7654419u + seed * 92393u);
    Random schedule{(5932441u + seed * 49297u) | 1u};
    std::array<int, groups> order{0, 1, 2, 3, 4}, group_for_regime{};
    std::array<unsigned, groups> frozen_at{}, formation_at{};
    std::array<std::string, groups> frozen{};
    diff_routing_v2::RoutingAudit audit;
    for (int k = groups - 1; k > 0; --k) std::swap(order[k], order[schedule.next() % (k + 1)]);
    std::cout << "{\"seed\":" << seed << ",\"model\":" << model.kind << ",\"acquisition\":[";
    for (int regime = 0; regime < groups; ++regime) {
        const int n = 6300 + schedule.next() % 800;
        Metric first, last;
        for (int t = 0; t < n; ++t) {
            const auto o = world.next(regime);
            const auto before = model.allocated;
            const auto y = model.step_and_learn(o.frame, {o.target, o.label});
            audit_route(audit, model);
            if (model.allocated > before) {
                auto group = model.allocated - 1;
                formation_at[group] = world.tick;
#ifdef DIFF_ROUTING_V8
                if (model.bounded()) {
                    auto& bank = model.slot[group];
                    for (int i = 0; i < 3; ++i) {
                        const int source = diff_routing_v2::templates[i];
                        if (!same_fast_weights(bank, i, model.slot[0], source))
                            throw std::runtime_error("recruited fast weights differ from Stage 0");
                        ++exact_copies;
                        if (donor) {
                            bank.columns[i] = donor->slot[0].columns[source];
                            bank.modulation[i] = donor->slot[0].modulation[source];
                            if (!same_fast_weights(bank, i, donor->slot[0], source))
                                throw std::runtime_error("fast-weight swap differs from donor");
                            ++donor_copies;
                        }
                    }
                }
#endif
            }
            for (unsigned g = 0; g < model.allocated; ++g) {
                if (model.slot[g].frozen && !frozen_at[g]) {
                    frozen_at[g] = world.tick;
                    frozen[g] = frozen_bytes(model.slot[g]);
                }
            }
            if (t < n / 5) first.add(y, o);
            if (t >= n - n / 5) last.add(y, o);
        }
        group_for_regime[regime] = model.chosen;
        if (regime) std::cout << ',';
        std::cout << "{\"regime\":" << regime << ",\"ticks\":" << n << ",\"group\":" << model.chosen
                  << ",\"columns\":" << model.columns() << ",\"early\":";
        first.print(std::cout);
        std::cout << ",\"late\":";
        last.print(std::cout);
        std::cout << '}';
    }
    std::cout << "],\"tour\":[";
    for (int visit = 0; visit < groups; ++visit) {
        const int regime = order[visit], n = 6175 + schedule.next() % 900;
        Metric early, late, full;
#ifdef DIFF_ROUTING_AUDIT_BOUNDS
        std::array<Metric, 2> routing_split{};
        std::array<float, 2> state_max{}, feature_max{}, feature_rms_max{}, tracking_max{};
#endif
#ifdef DIFF_ROUTING_AUDIT_TRANSITION
        std::array<TransitionProbe, 2> probes{};
#endif
        unsigned wrong = 0, first_correct = n;
        for (int t = 0; t < n; ++t) {
            const auto o = world.next(regime);
#ifdef DIFF_ROUTING_AUDIT_TRANSITION
            auto predictor_before_step = model.predictor;
#endif
            const auto y = model.step(o.frame);
            audit_route(audit, model);
            const bool right = model.chosen == static_cast<unsigned>(group_for_regime[regime]);
            if (right && first_correct == static_cast<unsigned>(n)) first_correct = t;
            full.add(y, o);
            if (t < n / 5) {
                early.add(y, o);
                wrong += !right;
#ifdef DIFF_ROUTING_AUDIT_BOUNDS
                routing_split[right].add(y, o);
                const auto& slot = model.slot[model.chosen];
                for (const int id : model.last_route.ids)
                    if (id >= 0)
                        for (const float v : slot.states[id])
                            state_max[right] = std::max(state_max[right], std::abs(v));
                const auto& z = model.last_feature;
                for (const float v : z) feature_max[right] = std::max(feature_max[right], std::abs(v));
                feature_rms_max[right] = std::max(feature_rms_max[right], std::sqrt(dot(z, z) / width));
                for (int j = 0; j < 2; ++j)
                    tracking_max[right] = std::max(tracking_max[right], std::abs(y[classes + j] - o.target[j]));
#endif
#ifdef DIFF_ROUTING_AUDIT_TRANSITION
                probes[right].record(model, predictor_before_step.apply(o.frame), y, o);
#endif
            }
            if (t >= n - n / 5) late.add(y, o);
        }
        if (visit) std::cout << ',';
        std::cout << "{\"regime\":" << regime << ",\"visit\":" << visit << ",\"ticks\":" << n
                  << ",\"first_correct_group_tick\":" << first_correct << ",\"early_misroutes\":" << wrong
                  << ",\"early\":";
        early.print(std::cout);
        std::cout << ",\"late\":";
        late.print(std::cout);
        std::cout << ",\"full\":";
        full.print(std::cout);
#ifdef DIFF_ROUTING_AUDIT_BOUNDS
        std::cout << ",\"early_by_group\":{";
        for (int right = 0; right < 2; ++right) {
            std::cout << (right ? ",\"correct\":" : "\"wrong\":");
            if (!routing_split[right].count) {
                std::cout << "null";
                continue;
            }
            std::cout << "{\"metric\":";
            routing_split[right].print(std::cout);
            std::cout << ",\"max_abs_active_state\":" << state_max[right]
                      << ",\"max_abs_feature\":" << feature_max[right]
                      << ",\"max_feature_rms\":" << feature_rms_max[right]
                      << ",\"max_abs_tracking_error\":" << tracking_max[right];
#ifdef DIFF_ROUTING_AUDIT_TRANSITION
            probes[right].print(std::cout);
#endif
            std::cout << '}';
        }
        std::cout << '}';
#endif
        std::cout << '}';
    }
    std::cout << "],\"groups\":[";
    for (unsigned g = 0; g < model.allocated; ++g) {
        if (g) std::cout << ',';
        const auto& s = model.slot[g];
        const auto end = frozen_bytes(s);
        std::cout << "{\"id\":" << g << ",\"start\":" << formation_at[g] << ",\"frozen_at\":" << frozen_at[g]
                  << ",\"samples\":" << s.learner.samples << ",\"initial_hash\":\"" << hash_bytes(frozen[g])
                  << "\",\"end_hash\":\"" << hash_bytes(end) << "\",\"frozen_bytes_equal\":"
                  << (frozen_at[g] && frozen[g] == end ? "true" : "false")
                  << ",\"exhausted\":" << (s.exhausted ? "true" : "false") << ",\"coverage\":[";
        for (int i = 0; i < classes; ++i) std::cout << (i ? "," : "") << s.learner.hits[i];
        std::cout << "],\"prototype\":[";
        for (int i = 0; i < 4; ++i) std::cout << (i ? "," : "") << s.prototype[i];
        std::cout << "]}";
    }
    std::cout << "],\"columns\":" << model.columns() << ",\"bytes\":" << model.bytes()
              << ",\"switches\":" << model.switches << ",\"activity\":";
    routing_report(audit);
#ifdef DIFF_ROUTING_V8
    if (model.bounded())
        std::cout << ",\"recruitment\":{\"exact_stage0_fast_columns\":" << exact_copies
                  << ",\"donor_fast_columns\":" << donor_copies << '}';
#endif
    std::cout << "}\n";
}

void diff_trace(const fs::path& weights, const fs::path& fixture, const fs::path& result, unsigned capacity) {
    auto model = load_candidate(weights);
    model.verify_isolation = true;
    model.growth_enabled = false;
    model.credit_limit = std::numeric_limits<unsigned>::max();
    for (unsigned g = 1; g < capacity; ++g) {
        model.reserve();
        model.activate(g, {1.68f * (g == 1) - 1.68f * (g == 3), 1.68f * (g == 2) - 1.68f * (g == 4), 0.f, 0.f});
    }
    std::ifstream in(fixture, std::ios::binary);
    std::ofstream out(result, std::ios::binary);
#ifdef DIFF_ROUTING_AUDIT_BOUNDS
    float max_abs_state = 0.f, max_abs_feature = 0.f;
#endif
    for (;;) {
        Observation o;
        uint32_t learn;
        read(in, o.frame);
        if (in.eof()) break;
        read(in, o.target); read(in, o.label); read(in, learn);
        if (!in) throw std::runtime_error("bad fixture");
        const auto y = learn ? model.step_and_learn(o.frame, {o.target, o.label}) : model.step(o.frame);
#ifdef DIFF_ROUTING_AUDIT_BOUNDS
        for (const int id : model.last_route.ids)
            if (id >= 0)
                for (const float v : model.slot[model.chosen].states[id]) {
                    if (!std::isfinite(v)) throw std::runtime_error("nonfinite column state");
                    max_abs_state = std::max(max_abs_state, std::abs(v));
                }
        for (const float v : model.last_feature) {
            if (!std::isfinite(v)) throw std::runtime_error("nonfinite Diag-RLS feature");
            max_abs_feature = std::max(max_abs_feature, std::abs(v));
        }
#endif
        write(out, y);
        write(out, model.last_feature);
        write(out, model.chosen);
        write(out, model.last_route.ids);
        write(out, model.last_route.weights);
        write(out, model.last_route.native_fast);
        const auto& learner = model.slot[model.chosen].learner;
        write(out, learner.samples);
        write(out, learner.hits); write(out, learner.correction);
        write(out, learner.covariance); write(out, learner.center);
    }
    if (!out) throw std::runtime_error("trace write failed");
    std::cout << "{\"inactive_state_checks\":" << model.zero_checks;
#ifdef DIFF_ROUTING_AUDIT_BOUNDS
    std::cout << ",\"max_abs_state\":" << max_abs_state << ",\"max_abs_feature\":" << max_abs_feature;
#endif
    std::cout << "}\n";
}

void diff_growth(const fs::path& weights, unsigned seed) {
    std::cout << '[';
    for (unsigned before = 1; before < groups; ++before) {
        auto a = load_candidate(weights);
        auto b = load_candidate(weights);
        World world(445199u + seed * 20789u + before * 31u);
        for (unsigned i = 1; i < before; ++i) {
            a.reserve(); b.reserve();
            const Context prototype{1.7f + static_cast<float>(i), 2.f, 0.f, 0.f};
            a.activate(i, prototype); b.activate(i, prototype);
        }
        for (int i = 0; i < 400; ++i) {
            const auto o = world.next(0);
            a.step_and_learn(o.frame, {o.target, o.label});
            b.step_and_learn(o.frame, {o.target, o.label});
        }
        const auto bytes = frozen_bytes(b.slot[0]);
        b.reserve();
        // Newly admitted prototype is outside the nominal input distribution.
        b.activate(before, {-1.7f, -1.5f, 0.f, 0.f});
        int differing = 0;
        float jump = 0.f;
        for (int i = 0; i < 160; ++i) {
            const auto o = world.next(0);
            const auto x = a.step(o.frame), y = b.step(o.frame);
            differing += std::memcmp(x.data(), y.data(), sizeof(x)) != 0;
            for (int j = 0; j < outputs; ++j) jump = std::max(jump, std::abs(x[j] - y[j]));
        }
        if (before > 1) std::cout << ',';
        std::cout << "{\"before\":" << a.columns() << ",\"after\":" << b.columns()
                  << ",\"jump\":" << jump << ",\"bit_differences\":" << differing
                  << ",\"frozen_bytes_equal\":" << (bytes == frozen_bytes(b.slot[0]) ? "true" : "false") << '}';
    }
    std::cout << "]\n";
}

void diff_bench(const fs::path& weights, const fs::path& raw, unsigned seed, unsigned repeats) {
    using Clock = std::chrono::steady_clock;
    constexpr int samples = 16384, warm = 4096;
    std::ofstream out(raw, std::ios::binary);
    const int kind = load_candidate(weights).kind;
    const int capacities = groups;
    volatile float sink = 0.f;
    std::cout << "{\"compiler\":\"" << __VERSION__ << "\",\"seed\":" << seed << ",\"model\":" << kind << ",\"cells\":[";
    for (int size = 1; size <= capacities; ++size) {
        for (int online = 0; online < 2; ++online) {
            std::vector<uint32_t> times;
            times.reserve(repeats * samples);
            size_t bytes = 0;
            std::string repeats_json;
            diff_routing_v2::RoutingAudit audit;
            unsigned resident = 0;
            for (unsigned repeat = 0; repeat < repeats; ++repeat) {
                auto model = load_candidate(weights);
                model.growth_enabled = false;
                model.credit_limit = std::numeric_limits<unsigned>::max();
                for (int g = 1; g < size; ++g) {
                    model.reserve();
                    model.activate(g, {1.68f * (g == 1) - 1.68f * (g == 3), 1.68f * (g == 2) - 1.68f * (g == 4), 0.f, 0.f});
                }
                bytes = model.bytes();
                resident = model.columns();
                World world(11333749u + seed * 24989u + repeat * 4759u);
                for (int t = 0; t < warm + samples; ++t) {
                    const auto o = world.next(0);
                    const auto fb = Feedback{o.target, o.label};
                    const auto start = Clock::now();
                    const auto y = online || t < warm ? model.step_and_learn(o.frame, fb) : model.step(o.frame);
                    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
                    sink = y[classes];
                    if (t >= warm) {
                        times.push_back(static_cast<uint32_t>(elapsed));
                        audit_route(audit, model);
                    }
                }
                if (model.chosen != 0 || (online && model.slot[0].learner.samples != warm + samples))
                    throw std::runtime_error("invalid timing path");
                auto block = std::vector<uint32_t>(times.end() - samples, times.end());
                const size_t p99_index = (99 * samples + 99) / 100 - 1;
                std::nth_element(block.begin(), block.begin() + p99_index, block.end());
                repeats_json += (repeat ? "," : "") + std::to_string(block[p99_index]);
            }
            out.write(reinterpret_cast<const char*>(times.data()), times.size() * sizeof(times[0]));
            std::sort(times.begin(), times.end());
            const auto quantile = [&](unsigned p) { return times[(p * times.size() + 99) / 100 - 1]; };
            if (size != 1 || online) std::cout << ',';
            std::cout << "{\"capacity\":" << 12 + 4 * size << ",\"columns\":" << resident << ",\"operation\":\"" << (online ? "step_and_learn" : "step")
                      << "\",\"samples\":" << times.size() << ",\"bytes\":" << bytes
                      << ",\"p50_ns\":" << quantile(50) << ",\"p95_ns\":" << quantile(95)
                      << ",\"p99_ns\":" << quantile(99) << ",\"max_ns\":" << times.back()
                      << ",\"repeat_p99_ns\":[" << repeats_json << "],\"activity\":";
            routing_report(audit);
            std::cout << '}';
        }
    }
    std::cout << "],\"sink\":" << sink << "}\n";
    if (!out) throw std::runtime_error("timing write failed");
}

void consolidation(const fs::path& weights) {
    auto covered = load_candidate(weights);
    auto missing = load_candidate(weights);
    covered.growth_enabled = missing.growth_enabled = false;
    covered.slot[0].learner.hits.fill(1);
    covered.slot[0].learner.hits.back() = 0;
    World world(798739u);
    for (unsigned i = 0; i < diff_routing_v2::maximum_credit; ++i) {
        const auto o = world.next(0);
        const int label = i == diff_routing_v2::default_credit + 11 ? classes - 1 : -1;
        covered.step_and_learn(o.frame, {o.target, label});
        missing.step_and_learn(o.frame, {o.target, -1});
        if (i + 1 < diff_routing_v2::maximum_credit && missing.slot[0].frozen)
            throw std::runtime_error("premature freeze without coverage");
    }
    const auto& a = covered.slot[0];
    const auto& b = missing.slot[0];
    if (!a.frozen || a.exhausted || a.learner.samples != diff_routing_v2::default_credit + 12
        || !b.frozen || !b.exhausted || b.learner.samples != diff_routing_v2::maximum_credit)
        throw std::runtime_error("invalid coverage policy");
    std::cout << "{\"last_class_samples\":" << a.learner.samples << ",\"cap_samples\":" << b.learner.samples << "}\n";
}

int main(int argc, char** argv) try {
    std::cout << std::setprecision(10);
    if (argc < 2) throw std::runtime_error("mode missing");
    const std::string_view mode(argv[1]);
    if (mode == "dataset" && argc == 5) make_dataset(argv[2], std::stoul(argv[3]), std::stoul(argv[4]));
    else if (mode == "worldcheck" && argc == 2) worldcheck();
    else if (mode == "ood" && argc == 8)
        diff_ood(argv[2], std::stoul(argv[3]), std::stoi(argv[4]), std::stoi(argv[5]), std::stoul(argv[6]), std::stoi(argv[7]));
    else if (mode == "lifetime" && argc == 4) diff_lifetime(argv[2], std::stoul(argv[3]));
#ifdef DIFF_ROUTING_V8
    else if (mode == "lifetime" && argc == 5) diff_lifetime(argv[2], std::stoul(argv[3]), argv[4]);
#endif
    else if (mode == "trace" && argc == 6) diff_trace(argv[2], argv[3], argv[4], std::stoul(argv[5]));
    else if (mode == "growth" && argc == 4) diff_growth(argv[2], std::stoul(argv[3]));
    else if (mode == "bench" && argc == 6) diff_bench(argv[2], argv[3], std::stoul(argv[4]), std::stoul(argv[5]));
    else if (mode == "consolidation" && argc == 3) consolidation(argv[2]);
    else throw std::runtime_error("invalid arguments");
    return 0;
} catch (const std::exception& e) {
    std::cerr << "diff_routing_v2: " << e.what() << '\n';
    return 1;
}
