#include "arch_select_v1_runtime.hpp"
#include <bit>
#include <cstdlib>
#include <ctime>
#include <iostream>
#include <vector>

using namespace arch_select;

struct Sample {
    Vec<X> x;
    Vec<Y> target;
    uint32_t flags;
};
uint64_t clock_ns() {
    timespec now{};
    clock_gettime(CLOCK_MONOTONIC_RAW,&now);
    return uint64_t(now.tv_sec)*1000000000ull + uint64_t(now.tv_nsec);
}

int main(int argc, char** argv) {
    try {
        static_assert(std::endian::native==std::endian::little);
        if (argc!=10) throw std::runtime_error(
            "usage: model.ftbin input output mode columns lesion growth wiring repeats");
        const std::string mode=argv[4];
        const bool timed=mode=="bench" || mode=="bench-learn";
        const bool online=mode=="learn" || mode=="forced" || mode=="bench-learn";
        if (!online && !timed && mode!="step") throw std::runtime_error("invalid mode");
        Runtime model(argv[1],std::stoi(argv[5]));
        model.lesion=uint32_t(std::stoul(argv[6]));
        model.growth_enabled=std::stoi(argv[7])!=0;
        model.wiring_enabled=std::stoi(argv[8])!=0;
        model.detect=mode!="forced";
        const uint32_t repeats=std::stoul(argv[9]);
        std::ifstream in(argv[2],std::ios::binary);
        std::array<char,8> magic{};
        uint32_t count{};
        read(in,magic);
        read(in,count);
        if (std::string(magic.data(),magic.size())!="ASTREAM1" || count==0 || repeats==0 ||
            count>1000000 || uint64_t(count)*repeats>2000000)
            throw std::runtime_error("invalid stream header");
        std::vector<Sample> stream(count);
        for (auto& sample : stream) {
            read(in,sample.x); read(in,sample.target); read(in,sample.flags);
        }
        if (in.peek()!=EOF) throw std::runtime_error("unexpected stream data");
        if (timed) {
            // Warm a separate runner so the measured stream still includes startup and recruitment.
            Runtime warm=model;
            for (uint32_t i=0;i<std::min(count,1024u);++i) {
                if (online) warm.step_and_learn(stream[i].x,stream[i].target,stream[i].flags&1u);
                else warm.step(stream[i].x);
            }
        }
        std::ofstream out(argv[3],std::ios::binary);
        write(out,count*repeats);
        for (uint32_t n=0;n<repeats;++n) for (const auto& sample : stream) {
            if (mode=="forced" && (sample.flags & 2u) && model.growth_enabled) model.recruit();
            const auto begin=timed ? clock_ns() : 0;
            const auto result=online ? model.step_and_learn(sample.x,sample.target,sample.flags&1u)
                                     : model.step(sample.x);
            const auto elapsed=timed ? clock_ns()-begin : 0;
            write(out,result.output); write(out,result.active); write(out,elapsed);
        }
        write(out,model.online_weights());
        write(out,model.event_count);
        for (int i=0;i<model.event_count;++i) {
            const auto& event=model.events[i];
            write(out,event.tick); write(out,event.columns); write(out,event.parents);
            write(out,event.sources); write(out,event.weight); write(out,event.wiring_tick);
        }
    } catch(const std::exception& e) {
        std::cerr << e.what() << '\n';
        return EXIT_FAILURE;
    }
}

