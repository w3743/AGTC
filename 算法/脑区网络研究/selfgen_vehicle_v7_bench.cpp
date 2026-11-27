#include "selfgen_vehicle_v7_runtime.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace v7;
using Clock=std::chrono::steady_clock;

struct Episode {
    bool safe,hit,ordered,charge_needed;
    int stop,target,decision,ticks,population,group,write_before,write_after;
    float clearance,rmse;
};

Episode drive(Policy& p,Scenario scenario,uint64_t seed,bool online,std::vector<float>* timings=nullptr) {
    World w(scenario,seed);
    Control servo;
    p.reset();
    int decision=0;
    Feedback feedback;
    const int before=p.live.groups[1].writes;
    while(!w.done()) {
        const Frame x=w.observe();
        const auto begin=timings?Clock::now():Clock::time_point{};
        const auto result=online?p.step_and_learn(x,feedback):p.step(x);
        if(timings) timings->push_back(std::chrono::duration<float,std::micro>(Clock::now()-begin).count());
        decision=decode(result.out);
        const float residual=.68f*std::tanh(result.out[3]);
        const int previous=servo.bay;
        const auto command=servo.tick(x,w.end,decision,residual,result.trim);
        feedback.dock_order=(previous<0&&servo.bay>=0)?w.order():-1;
        w.advance(command.tracks);
    }
    if(servo.bay>=0) decision=servo.bay;
    return {w.safe(),w.hit,decision==w.order(),w.charge_needed(),w.stopped,w.order(),decision,w.t,
        p.live.population,p.live.active,before,p.live.groups[1].writes,w.min_gap,std::sqrt(w.row_error2/std::max(w.row_ticks,1))};
}

void print(std::ostream& f,const Episode& e) {
    f<<"{\"safe\":"<<e.safe<<",\"hit\":"<<e.hit<<",\"correct\":"<<e.ordered<<",\"charge_needed\":"<<e.charge_needed
     <<",\"stop\":"<<e.stop<<",\"target\":"<<e.target<<",\"decision\":"<<e.decision<<",\"ticks\":"<<e.ticks
     <<",\"margin\":"<<e.clearance<<",\"row_rmse\":"<<e.rmse<<",\"population\":"<<e.population<<",\"group\":"<<e.group
     <<",\"write_before\":"<<e.write_before<<",\"write_after\":"<<e.write_after<<'}';
}

void phase1(Policy& p,const char* output,int n,int seed,bool smoke) {
    struct Cohort { const char* name; Scenario scenario; };
    const std::array<Cohort,9> cases={{{"nominal_unseen_256",{256}}, {"nominal_unseen_384",{384}},
        {"glare_nonvisual_384",{384,Fault::Glare,.18f}}, {"mud_nonvisual_384",{384,Fault::Mud,.18f}},
        {"frozen_nonvisual_384",{384,Fault::Freeze,.18f}}, {"severe_lidar_drop_34pct",{384,Fault::None,.34f}},
        {"swap_cue_a",{384,Fault::None,.12f,false,false,Edit::A}},
        {"swap_mid_nonvisual_cue",{384,Fault::None,.12f,false,false,Edit::Mid}},
        {"swap_decoy_charger",{384,Fault::None,.12f,false,false,Edit::Decoy}}}};
    std::ofstream f(output);
    f<<"{\"mac_bound\":"<<p.bound()<<",\"cases\":{";
    for(size_t j=0;j<(smoke?6:cases.size());++j) {
        if(j) f<<',';
        f<<'"'<<cases[j].name<<"\":[";
        for(int i=0;i<n;++i) {
            if(i) f<<',';
            print(f,drive(p,cases[j].scenario,59122323ULL+seed*14600031ULL+i*7333ULL,false));
        }
        f<<']';
    }
    f<<"},\"wakes\":[";
    for(int i=0;i<Base;++i) f<<(i?",":"")<<p.columns.wakes[i];
    f<<"]}\n";
}

void latency(std::ostream& f,std::vector<float>& data) {
    if(data.empty()) { f<<"null"; return; }
    std::sort(data.begin(),data.end());
    auto q=[&](float p){return data[size_t(p*(data.size()-1))];};
    f<<"{\"n\":"<<data.size()<<",\"p50\":"<<q(.50f)<<",\"p95\":"<<q(.95f)
     <<",\"p99\":"<<q(.99f)<<",\"max\":"<<data.back()<<'}';
}

uint64_t fingerprint(const Plastic& p) {
    uint64_t h=0xcbf29ce484222325ULL;
    auto add=[&](float v){h=(h^std::bit_cast<uint32_t>(v))*0x100000001b3ULL;};
    for(const auto& row:p.order) for(float value:row) add(value);
    for(float value:p.yaw) add(value);
    for(float v:p.prototype) add(v);
    return (h^uint64_t(p.writes))*0x100000001b3ULL;
}

void deploy(Policy& p,const char* output,int n,int seed,bool online,int timing_block=-1) {
    std::ofstream f(output);
    f<<"{\"online\":"<<online<<",\"mac_bound\":"<<p.bound()<<",\"blocks\":[";
    constexpr uint64_t start=863770713ULL, stride=13627ULL, shift=363718823ULL;
    const int tail=std::max(1,n/5);
    const uint64_t seed0=start+seed*15200031ULL;
    std::array<uint64_t,3> hashes_before{},hashes_after{};
    std::vector<float> durations;
    if(timing_block>=0) durations.reserve(size_t(n)*384);
    for(int block=0;block<6;++block) {
        if(block) f<<',';
        f<<'[';
        for(int i=0;i<n;++i) {
            if(i) f<<',';
            Scenario scenario;
            if(block==1) { scenario.camera=Fault(1+i%3); scenario.dropout=.34f; }
            if(block==2||block==5) scenario.flipped=true;
            if(block==3) scenario.drag=true;
            const int series=block==4?0:block==5?2:block;
            int si=i;
            if(block==5&&i<tail) si=n-tail+i;
            else if(block==5) si=i-tail;
            auto* timing=block==timing_block?&durations:nullptr;
            print(f,drive(p,scenario,seed0+series*shift+si*stride,online,timing));
        }
        f<<']';
        if(block==2) for(int j=0;j<3;++j) hashes_before[j]=fingerprint(p.live.groups[j]);
        if(block==3) for(int j=0;j<3;++j) hashes_after[j]=fingerprint(p.live.groups[j]);
    }
    if(online) {
        std::ofstream checkpoint(std::string(output)+".live",std::ios::binary);
        checkpoint.write("SGV7LIVE",8);
        checkpoint.write(reinterpret_cast<const char*>(&p.live),sizeof(p.live));
        if(!checkpoint) throw std::runtime_error("could not save learner state");
    }
    f<<"],\"posthoc\":[";
    for(int j=0;j<3;++j) {
        if(j) f<<',';
        f<<'[';
        const int series=j==0?0:j==1?2:3;
        Scenario scenario;
        scenario.flipped=j==1; scenario.drag=j==2;
        for(int i=0;i<tail;++i) {
            if(i) f<<',';
            const int si=j==0?i:n-tail+i;
            print(f,drive(p,scenario,seed0+series*shift+si*stride,false));
        }
        f<<']';
    }
    f<<"],\"freeze_across_drag\":["<<(hashes_before[0]==hashes_after[0])<<','<<(hashes_before[1]==hashes_after[1])
     <<"],\"recruit_rule_tick\":"<<p.live.rule_recruited_at<<",\"recruit_drag_tick\":"<<p.live.drag_recruited_at
     <<",\"latency\":";
    latency(f,durations); f<<"}\n";
}

void trace(Policy& p,const char* input,const char* output,bool learn) {
    std::ifstream in(input,std::ios::binary);
    std::ofstream out(output,std::ios::binary);
    Frame x;
    float feedback;
    int t=0;
    while(in.read(reinterpret_cast<char*>(&x),sizeof(x))&&in.read(reinterpret_cast<char*>(&feedback),4)) {
        if(t%384==0) p.reset();
        const auto value=learn?p.step_and_learn(x,{int(feedback)}):p.step(x);
        const std::array tail={value.trim,float(value.group),float(value.population)};
        out.write(reinterpret_cast<const char*>(&value.out),sizeof(value.out));
        out.write(reinterpret_cast<const char*>(&tail),sizeof(tail));
        for(const auto& g:p.live.groups) {
            out.write(reinterpret_cast<const char*>(&g.order),sizeof(g.order));
            out.write(reinterpret_cast<const char*>(&g.yaw),sizeof(g.yaw));
        }
        ++t;
    }
    if(!in.eof()||!out||t==0) throw std::runtime_error("invalid trace I/O");
}

void lesions(Policy& p,const char* output,int n,int seed) {
    std::array<int,Base> order;
    for(int i=0;i<Base;++i) order[i]=i;
    std::stable_sort(order.begin(),order.end(),[&](int a,int b){return p.columns.tau[a]<p.columns.tau[b];});
    std::ofstream f(output);
    f<<"{\"tau\":[";
    for(int i=0;i<Base;++i) f<<(i?",":"")<<p.columns.tau[i];
    f<<"],\"episodes\":[";
    for(int condition=0;condition<3;++condition) {
        if(condition) f<<',';
        f<<'[';
        p.columns.lesions={};
        if(condition) for(int i=0;i<4;++i) p.columns.lesions[order[(condition==1?0:12)+i]]=1;
        for(int i=0;i<n;++i) {
            if(i) f<<',';
            Scenario scene{384,Fault(1+i%3),.34f};
            print(f,drive(p,scene,666220315ULL+seed*12100331ULL+i*82331ULL,false));
        }
        f<<']';
    }
    f<<"]}\n";
}

int main(int argc,char** argv) {
    try {
        if(argc<5) throw std::runtime_error("usage: MODE FTBIN OUTPUT N SEED [FLAGS]; trace uses INPUT OUTPUT LEARN");
        const std::string mode=argv[1];
        Policy p(argv[2]);
        if(mode=="trace"&&argc==6) trace(p,argv[3],argv[4],std::stoi(argv[5]));
        else if(argc<6) throw std::runtime_error("missing N/SEED");
        else if(mode=="phase1"||mode=="smoke") phase1(p,argv[3],std::stoi(argv[4]),std::stoi(argv[5]),mode=="smoke");
        else if(mode=="deploy"&&argc>=7) deploy(p,argv[3],std::stoi(argv[4]),std::stoi(argv[5]),std::stoi(argv[6]),argc==8?std::stoi(argv[7]):-1);
        else if(mode=="lesions"&&p.index<2) lesions(p,argv[3],std::stoi(argv[4]),std::stoi(argv[5]));
        else throw std::runtime_error("invalid mode");
        return 0;
    } catch(const std::exception& error) {
        std::cerr<<error.what()<<'\n';
        return 1;
    }
}
