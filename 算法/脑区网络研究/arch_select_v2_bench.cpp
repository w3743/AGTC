#include "arch_select_v2_online.hpp"
#include <bit>
#include <cstdlib>
#include <ctime>
#include <iostream>
#include <vector>

using namespace arch_select;

struct Sample {
    Vec<X> x{};
    Vec<Y> target{};
    uint32_t flags{};
};

uint64_t clock_ns() {
    timespec now{};
    if (clock_gettime(CLOCK_MONOTONIC_RAW,&now)!=0)
        throw std::runtime_error("monotonic clock unavailable");
    return uint64_t(now.tv_sec)*1000000000ull + uint64_t(now.tv_nsec);
}

void save_learner(std::ostream& out,const Learner& state) {
    write(out,state.weights); write(out,state.precision);
    write(out,state.binding); write(out,state.visits);
}

OnlineResult run(Online& model,const Sample& sample,bool allow_feedback) {
    return allow_feedback && (sample.flags & 2u) ? model.step_and_learn(sample.x,sample.target,sample.flags&1u)
                             : model.step(sample.x);
}

int main(int argc,char** argv) {
    try {
        static_assert(std::endian::native==std::endian::little);
        if (argc!=12) throw std::runtime_error(
            "usage: model input output mode calibration columns lesion interventions repeats threshold warmup:patience");
        std::string mode=argv[4];
        const bool timed=mode.starts_with("bench-");
        if (timed) mode.erase(0,6);
        const bool allow_feedback=mode!="step";
        OnlineOptions options;
        if (mode=="step") options.policy=Policy::forward;
        else if (mode=="fixed") options.policy=Policy::fixed;
        else if (mode=="protected") options.policy=Policy::protected_groups;
        else if (mode=="shared") options.policy=Policy::shared;
        else throw std::runtime_error("invalid mode");
        options.columns=std::stoi(argv[6]);
        options.lesion=uint32_t(std::stoul(argv[7]));
        options.interventions=uint32_t(std::stoul(argv[8]));
        const auto repeats=std::stoul(argv[9]);
        options.threshold=std::stof(argv[10]);
        const std::string schedule=argv[11];
        const auto separator=schedule.find(':');
        if (separator==std::string::npos) throw std::runtime_error("invalid detector schedule");
        options.warmup=std::stoi(schedule.substr(0,separator));
        options.patience=std::stoi(schedule.substr(separator+1));
        Online model(argv[1],argv[5],options);
        std::ifstream in(argv[2],std::ios::binary);
        std::array<char,8> magic{};
        uint32_t count{};
        read(in,magic); read(in,count);
        if (std::string(magic.data(),magic.size())!="ASTREAM2" || count==0 || repeats==0 ||
            count>1000000 || repeats>2000000u/count)
            throw std::runtime_error("invalid stream header");
        std::vector<Sample> stream(count);
        for (auto& sample : stream) {
            read(in,sample.x); read(in,sample.target); read(in,sample.flags);
        }
        if (in.peek()!=EOF) throw std::runtime_error("unexpected stream data");
        if (timed) {
            auto warm=model;
            for (uint32_t i=0;i<std::min(count,1024u);++i) run(warm,stream[i],allow_feedback);
        }
        std::ofstream out(argv[3],std::ios::binary);
        write(out,uint32_t(count*repeats));
        for (uint32_t n=0;n<repeats;++n) for (const auto& sample : stream) {
            const auto begin=timed ? clock_ns() : 0;
            const auto result=run(model,sample,allow_feedback);
            const auto elapsed=timed ? clock_ns()-begin : 0;
            write(out,result.result.output); write(out,result.result.active); write(out,elapsed);
            write(out,result.group); write(out,result.columns); write(out,result.updates);
            write(out,result.key); write(out,result.confidence); write(out,result.distance);
            write(out,result.base); write(out,result.feature);
        }
        write(out,model.group_count);
        for (const auto& state : model.learners) save_learner(out,state);
        for (const auto& state : model.frozen_learners) save_learner(out,state);
        write(out,model.prototypes);
        write(out,model.fast_weights());
        write(out,model.event_count);
        for (int i=0;i<model.event_count;++i) {
            const auto& event=model.events[i];
            write(out,event.tick); write(out,event.columns); write(out,event.group);
            write(out,event.distance); write(out,event.parents);
        }
    } catch(const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}



