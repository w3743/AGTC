// Ten equiangular lines from the Seidel matrix of the Petersen graph.
constexpr std::array<Vec<5>, 10> carrier_lines{{
    {0.000000000f, 0.000000000f, 1.000000000f, 0.000000000f, 0.000000000f},
    {0.000000000f, 0.666666667f, 0.333333333f, 0.000000000f, -0.666666667f},
    {-0.201603483f, 0.003224323f, 0.333333333f, -0.859803797f, -0.330109010f},
    {0.786092666f, -0.095943778f, 0.333333333f, -0.278322047f, -0.429277111f},
    {-0.472548441f, 0.013694984f, 0.333333333f, 0.750486930f, -0.319638349f},
    {-0.674151924f, -0.649747360f, 0.333333333f, -0.109316867f, 0.016919307f},
    {0.313544225f, -0.748915461f, 0.333333333f, 0.472164883f, -0.082248794f},
    {-0.674151924f, 0.016919307f, -0.333333333f, -0.109316867f, -0.649747360f},
    {0.313544225f, -0.082248794f, -0.333333333f, 0.472164883f, -0.748915461f},
    {0.111940742f, -0.745691138f, -0.333333333f, -0.387638914f, -0.412357804f},
}};

struct NineWorld {
    using Dynamics = World::Dynamics;
    static constexpr std::array<Dynamics, 9> laws{{
        {0.f, 0.f, .055f, .018f, .075f},
        {.28f, -.16f, .115f, .048f, .114f},
        {-.48f, .21f, -.100f, -.055f, .096f},
        {.21f, .48f, .152f, .067f, .125f},
        {.16f, -.50f, -.115f, -.063f, .099f},
        {-.42f, -.27f, .076f, .041f, .073f},
        {.52f, .12f, -.172f, -.049f, .123f},
        {-.16f, .40f, .192f, .060f, .150f},
        {.47f, -.27f, .088f, -.032f, .089f},
    }};

    Random motion, events, noise;
    Vec<2> position{}, drive{};
    unsigned tick = 0, next_write, last_write = 0, query_tick = 0;
    int event_label = -1, pattern = 0, written_carrier = 0;

    explicit NineWorld(unsigned seed)
        : motion{seed | 1u}, events{(seed ^ 0x781bf561u) | 1u},
          noise{(seed ^ 0x33c485b9u) | 1u}, next_write(12 + events.next() % 13) {}

    static Vec<13> carrier(int pattern, int code) {
        Vec<13> result{};
        for (int i = 0; i < 8; ++i) {
            const float sign = std::popcount(static_cast<unsigned>(i & pattern)) % 2 ? -1.f : 1.f;
            result[i] = std::sqrt(.24f / 8.f) * sign;
        }
        const float phase = pattern % 2 ? -1.f : 1.f;
        for (int i = 0; i < 5; ++i) result[8 + i] = phase * std::sqrt(.76f) * carrier_lines[code][i];
        for (int row = 0; row < 2; ++row) {
            Vec<13> reflector{};
            for (int i = 0; i < 13; ++i)
                reflector[i] = row ? static_cast<float>((i * 7 + 5) % 17 - 8)
                                   : static_cast<float>((i * 3 + 1) % 13 - 6);
            const float projection = 2.f * ft::dot(result, reflector) / ft::dot(reflector, reflector);
            for (int i = 0; i < 13; ++i) result[i] -= projection * reflector[i];
        }
        return result;
    }

    Observation next(int regime, bool transient = false) {
        const auto& d = laws[regime];
        drive[0] = .89f * drive[0] + .13f * motion.gaussian();
        drive[1] = .88f * drive[1] + .13f * motion.gaussian();
        const float x = position[0] - d.x, y = position[1] - d.y;
        position[0] = d.x + (1.f - d.drag) * x + d.coupling * y + d.gain * drive[0] + .017f * motion.gaussian();
        position[1] = d.y + (1.f - d.drag) * y - d.coupling * x + d.gain * drive[1] + .017f * motion.gaussian();

        Observation o;
        o.target = position;
        for (int j = 0; j < 12; ++j) o.frame[j] = position[j / 6];
        for (int j = 12; j < 18; ++j) o.frame[j] = drive[(j - 12) / 3];
        if (tick == next_write) {
            pattern = static_cast<int>(events.next() % classes);
            written_carrier = transient ? 9 : regime;
            event_label = (pattern + 3 * regime + regime / classes) % classes;
            last_write = tick;
            query_tick = tick + 64 + events.next() % 32;
            next_write = tick + 107 + events.next() % 17;
        }
        const bool writing = event_label >= 0 && tick - last_write < write_length;
        o.frame[47] = writing ? 1.f : 0.f;
        if (writing) {
            const auto cue = carrier(pattern, written_carrier);
            for (int j = 0; j < 13; ++j) {
                o.frame[18 + j] = 2.25f * cue[j];
                o.frame[31 + j] = 2.25f * cue[j];
            }
        }
        if (event_label >= 0 && tick == query_tick) o.label = event_label;
        for (int j = 44; j < 47; ++j) o.frame[j] = .27f * noise.gaussian();
        for (int j = 0; j < 47; ++j) {
            const float clean = o.frame[j] + .038f * noise.gaussian();
            o.frame[j] = noise.unit() < .10f ? 0.f : clean;
        }
        ++tick;
        return o;
    }
};

struct Segment {
    int regime;
    unsigned ticks;
    bool transient = false;
};

// Durations are set before policy evaluation. The first idle gap is 31,000
// ticks, close to the analytic 31,733-tick consolidated lifetime.
constexpr std::array acquisition{
    Segment{0, 11000}, Segment{1, 11000}, Segment{2, 11000}, Segment{3, 11000},
    Segment{0, 4300}, Segment{0, 180, true}, Segment{0, 4520}, Segment{1, 4200},
    Segment{4, 11000}, Segment{5, 11000}, Segment{0, 4300}, Segment{0, 180, true},
    Segment{0, 4520}, Segment{6, 11000}, Segment{7, 11000}, Segment{8, 11000},
    Segment{6, 4600}, Segment{1, 4200}, Segment{7, 4300}, Segment{8, 4300},
    Segment{6, 4300}, Segment{0, 14000},
};
constexpr std::array tour{
    Segment{1, 6200}, Segment{6, 6200}, Segment{7, 6200}, Segment{8, 6200}, Segment{0, 6200},
};

std::array<Vec<2>, 9> noise_scales() {
    std::array<Vec<2>, 9> scales{};
    for (unsigned regime = 0; regime < scales.size(); ++regime) {
        NineWorld world(5874137u);
        std::array<double, 2> sum{}, squares{};
        constexpr unsigned n = 32768;
        for (unsigned i = 0; i < n + 1024; ++i) {
            const auto target = world.next(regime).target;
            if (i < 1024) continue;
            for (unsigned axis = 0; axis < 2; ++axis) {
                sum[axis] += target[axis];
                squares[axis] += static_cast<double>(target[axis]) * target[axis];
            }
        }
        for (unsigned axis = 0; axis < 2; ++axis) {
            const double avg = sum[axis] / n;
            scales[regime][axis] = static_cast<float>(std::sqrt(squares[axis] / n - avg * avg));
        }
    }
    return scales;
}

void lifetime_nine(const fs::path& weights, const fs::path& raw) {
    const auto scales = noise_scales();
    std::cout << '[';
    bool first = true;
    for (unsigned seed = 0; seed < 3; ++seed)
        for (unsigned tier : {2u, 3u})
            for (unsigned policy = 0; policy < policies.size(); ++policy) {
                if (!first) std::cout << ",\n";
                first = false;
                const auto trace_name = "a_s" + std::to_string(seed) + "_f" + std::to_string(tier) +
                    "_p" + std::to_string(policy) + ".bin";
                std::ofstream series(raw / trace_name, std::ios::binary);
                require(series.good(), "cannot open Suite A trace");
                Replay audit(policy, nullptr, &series);
                auto model = load_free(free_checkpoint(weights, seed));
                audit.start(model);
                NineWorld world(2605901u + 38959u * seed);
                FeedbackStream feedback(tier, 667033u + 81769u * seed);
                std::cout << "{\"seed\":" << seed << ",\"tier\":" << tier << ",\"policy\":\"" << policies[policy]
                          << "\",\"trace\":\"" << trace_name << "\",\"segments\":[";
                const auto visit = [&](const Segment& segment, bool learn) {
                    Visit result;
                    const auto start = model.tick;
                    audit.regime = segment.regime;
                    for (unsigned i = 0; i < segment.ticks; ++i) {
                        const auto o = world.next(segment.regime, segment.transient);
                        const auto* supplied = learn ? feedback.step(o, model.tick, scales[segment.regime]) : nullptr;
                        const auto d = supplied ? delivery(*supplied) : ft::Delivery{};
                        const auto y = audit.run(model, o, learn, supplied ? &d : nullptr);
                        result.add(y, o, i, segment.ticks, model.chosen, -1);
                    }
                    if (start) std::cout << ',';
                    std::cout << "{\"start\":" << start << ",\"transient\":" << segment.transient
                              << ",\"learning\":" << learn << ",\"visit\":";
                    result.print(segment.regime, model.columns());
                    std::cout << '}';
                };
                for (const auto& s : acquisition) visit(s, true);
                for (const auto& s : tour) visit(s, false);
                series.flush();
                require(series.good(), "Suite A trace write failed");
                audit.finish(model);
                std::cout << "],\"lifecycle\":";
                audit.stats();
                std::cout << ",\"feedback\":{\"physical_sent\":" << feedback.physical_sent
                          << ",\"labels_sent\":" << feedback.label_sent << ",\"target_outliers\":" << feedback.physical_bad
                          << ",\"label_flips\":" << feedback.label_bad << ",\"physical_delivered\":" << feedback.delivered_physical
                          << ",\"labels_delivered\":" << feedback.delivered_labels << "}}";
            }
    std::cout << "]\n";
}
