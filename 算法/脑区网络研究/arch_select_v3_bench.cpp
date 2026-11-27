#include "arch_select_v3_runtime.hpp"
#include <cstdlib>
#include <ctime>
#include <iostream>
#include <memory>
#include <vector>

using arch_select::read;
using arch_select::write;
using arch_v3::Output;

struct Sample {
    arch_select::Vec<32> x{};
    arch_select::Vec<19> y{};
    uint32_t flags{};
};

uint64_t now_ns() {
    timespec now{};
    if (clock_gettime(CLOCK_MONOTONIC_RAW,&now)!=0) throw std::runtime_error("clock unavailable");
    return uint64_t(now.tv_sec)*1000000000ull+uint64_t(now.tv_nsec);
}

void write_group(std::ostream& out,const arch_v3::Consolidated& state) {
    write(out,state.feedback_memory.value); write(out,state.feedback_memory.quality);
    write(out,state.centers); write(out,state.visits); write(out,state.readout);
    write(out,state.precision); write(out,state.credits); write(out,state.seen_keys);
}

void write_output(std::ostream& out,const Output& result,uint64_t duration) {
    write(out,result.y); write(out,result.mask); write(out,duration);
    write(out,result.group); write(out,result.columns); write(out,result.updated);
    write(out,result.key); write(out,result.gate); write(out,result.distance);
    write(out,result.base); write(out,result.feature);
}

int main(int argc,char** argv) {
    try {
        static_assert(std::endian::native==std::endian::little);
        if (argc!=8) throw std::runtime_error("usage: model stream output mode columns lesion max_groups");
        const std::string path=argv[1], mode=argv[4];
        const bool measured=mode.starts_with("bench-");
        const bool live=mode=="live" || mode=="bench-learn";
        if (!live && mode!="step" && mode!="bench-step")
            throw std::runtime_error("invalid mode");
        const int columns=std::stoi(argv[5]), groups=std::stoi(argv[7]);
        const auto lesion=uint32_t(std::stoul(argv[6]));
        std::ifstream model_header(path,std::ios::binary);
        std::array<char,8> magic{};
        read(model_header,magic);
        const bool candidate=std::string(magic.data(),magic.size())=="ARCHSEL3";
        if (live && !candidate) throw std::runtime_error("live mode is implemented for PredDelta-v3");
        std::ifstream input(argv[2],std::ios::binary);
        uint32_t count{},ticks{};
        read(input,magic); read(input,count); read(input,ticks);
        if (std::string(magic.data(),magic.size())!="ASTREAM3" || count==0 || ticks==0 ||
            uint64_t(count)*ticks>2000000 || (live && count!=1))
            throw std::runtime_error("invalid stream size or header");
        std::vector<Sample> stream(uint64_t(count)*ticks);
        for (auto& s:stream) { read(input,s.x); read(input,s.y); read(input,s.flags); }
        if (input.peek()!=EOF) throw std::runtime_error("trailing stream data");
        std::ofstream out(argv[3],std::ios::binary);
        write(out,count); write(out,ticks);
        for (uint32_t sequence=0;sequence<count;++sequence) {
            arch_v3::Cleaner cleaner;
            std::unique_ptr<arch_v3::Runtime> next;
            std::unique_ptr<arch_select::Runtime> baseline;
            if (candidate) {
                next=std::make_unique<arch_v3::Runtime>(path,columns,live,groups);
                next->lesion=lesion;
            } else {
                baseline=std::make_unique<arch_select::Runtime>(path,columns);
                baseline->lesion=lesion;
            }
            auto predict=[&](const Sample& sample) {
                if (next) {
                    return live && (sample.flags&2u)
                        ? next->step_and_learn(sample.x,sample.y,sample.flags&1u) : next->step(sample.x);
                }
                const auto result=baseline->step(cleaner.step(sample.x).x);
                Output row;
                row.y=row.base=result.output;
                row.mask=result.active;
                row.columns=columns;
                row.feature=baseline->features();
                return row;
            };
            if (measured) {
                if (!next) throw std::runtime_error("timing is implemented for PredDelta-v3");
                auto warm=*next;
                for (uint32_t t=0;t<std::min(ticks,1024u);++t) {
                    const auto& sample=stream[t];
                    if (live && (sample.flags&2u)) warm.step_and_learn(sample.x,sample.y,sample.flags&1u);
                    else warm.step(sample.x);
                }
            }
            for (uint32_t t=0;t<ticks;++t) {
                const auto& sample=stream[uint64_t(sequence)*ticks+t];
                const uint64_t start=measured ? now_ns() : 0;
                const auto row=predict(sample);
                const uint64_t duration=measured ? now_ns()-start : 0;
                write_output(out,row,duration);
            }
            if (live) {
                write(out,next->allocated); write(out,next->freeze_ticks);
                for (const auto& group:next->groups) {
                    write_group(out,group.learned); write_group(out,group.snapshot);
                    write(out,group.prototype); write(out,group.frozen_prototype);
                    write(out,group.working.value); write(out,group.working.quality);
                }
                write(out,next->event_count);
                for (int i=0;i<next->event_count;++i) {
                    const auto& event=next->events[i];
                    write(out,event.tick); write(out,event.columns); write(out,event.group);
                    write(out,event.distance); write(out,event.parents);
                }
            }
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
