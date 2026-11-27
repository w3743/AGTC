#include "selfgen_vehicle_v7_world.hpp"

extern "C" void v7_corpus(int batch,uint64_t seed,int horizon,int fault,float dropout,int edit,
                         int policy,float* observations,float* targets,int* info,float* score) {
    using namespace v7;
    Rng stream{seed};
    for(int i=0;i<batch;++i) {
        const uint64_t scene=uint64_t(stream.next())<<32|stream.next();
        Rng variant{scene^0x193b12729d55ULL};
        const auto camera=Fault(fault<0?int(variant.next()%4):fault);
        const float drop=dropout<0?(-dropout)*variant.u():dropout;
        World w{Scenario{horizon,camera,drop,false,false,Edit(edit)},scene};
        Control control;
        int expert_bay=-1;
        for(int t=0;t<horizon;++t) {
            // Keep distinct sensor time after termination for memory/shortcut audits.
            const bool active=!w.done();
            if(!active) w.t=t;
            const Frame f=w.observe();
            const auto expert=teacher(w,expert_bay);
            const auto base=control.tick(f,w.end,policy==2||policy==4?w.order():0);
            const float correction=clip((expert[1]-expert[0])*.96f/Gauge-base.yaw_request,-.6f,.6f);
            if(active) {
                if(policy==0) {
                    auto u=expert;
                    const float n=.048f*variant.sym();
                    if(w.x>.5f&&w.x<w.end-.4f) { u[0]+=n; u[1]-=n; }
                    w.advance(u);
                } else if(policy==3) w.advance(expert);
                else w.advance(base.tracks);
            }
            std::copy(f.begin(),f.end(),observations);
            observations+=D;
            const std::array<float,10> label={float(w.a),float(w.b),float(w.d),float(t>=11),float(t>=w.mid+6),
                float(t>=w.early_end+5),correction,w.yaw-.96f*(w.vr-w.vl)/Gauge,
                w.speed-.48f*(w.vr+w.vl),float(active&&w.x>.8f&&w.x<w.end-.8f)};
            std::copy(label.begin(),label.end(),targets);
            targets+=label.size();
        }
        const std::array<int,12> metadata={w.a,w.b,w.d,w.mid,w.early_end,w.fault_start,w.fault_end,int(camera),
            w.order(),w.stopped,int(w.low),int(w.charged)};
        std::copy(metadata.begin(),metadata.end(),info); info+=metadata.size();
        const std::array<float,4> summary={float(w.safe()),float(w.hit),w.min_gap,std::sqrt(w.row_error2/std::max(w.row_ticks,1))};
        std::copy(summary.begin(),summary.end(),score); score+=summary.size();
    }
}
