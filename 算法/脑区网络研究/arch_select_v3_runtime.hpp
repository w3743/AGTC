#pragma once

#include "arch_select_v2_runtime.hpp"

namespace arch_v3 {

using namespace arch_select;
constexpr int Width=61, Slots=8, Classes=16, Groups=3;
constexpr std::array<int,16> payload_order{9,3,11,0,7,12,2,14,5,10,1,15,8,6,13,4};

struct Cleaned {
    Vec<X> x{};
    std::array<bool,X> keep{};
    int missing{};
};

struct Cleaner {
    Vec<X> previous{};
    bool initialized{};

    Cleaned step(const Vec<X>& x) {
        Cleaned out;
        for (int i=0;i<X;++i) {
            out.keep[i]=std::abs(x[i])<3.25f && (!initialized || x[i]!=previous[i]);
            out.x[i]=out.keep[i] ? x[i] : 0.f;
            out.missing+=!out.keep[i];
        }
        previous=x;
        initialized=true;
        return out;
    }
};

template<std::size_t N> void softmax(Vec<N>& values) {
    const float maximum=*std::max_element(values.begin(),values.end());
    float total=0.f;
    for (auto& value:values) { value=std::exp(value-maximum); total+=value; }
    for (auto& value:values) value/=total;
}

struct Sensors {
    Vec<X> effective{};
    Vec<4> tracking{};
    Vec<8> context{};
    float quality{}, risk{};
    int key{};
};

struct PredCode {
    float fault{};
    Vec<2> slow{}, fast{};

    Sensors step(const Cleaned& frame,const Mat<X,X>& axes,bool context) {
        Sensors out;
        auto& z=out.effective;
        for (int j=0;j<Slots;++j) z[j]=dot(axes[j],frame.x.data());
        out.key=int(std::max_element(z.begin(),z.begin()+Slots)-z.begin());
        Vec<X> direction=axes[out.key];
        for (int i=0;i<X;++i) if (!frame.keep[i]) direction[i]=0.f;
        const float amplitude=z[out.key]/std::max(.2f,dot(direction,direction.data()));
        Vec<X> residual{};
        for (int i=0;i<X;++i) residual[i]=frame.x[i]-amplitude*direction[i];
        for (int j=Slots;j<X;++j) z[j]=dot(axes[j],residual.data());
        const auto payload=z.begin()+Slots;
        const float peak=*std::max_element(payload,payload+Classes);
        Vec<Classes> ordered{};
        float energy=0.f;
        for (int i=0;i<Classes;++i) {
            energy+=payload[i]*payload[i];
            if (context && peak>=1.4f) {
                const float positive=std::max(0.f,payload[i]-.50f);
                ordered[payload_order[i]]=positive*positive;
            }
        }
        const float concentration=peak/std::sqrt(.25f+std::max(0.f,energy-peak*peak));
        out.quality=.35f*peak+.91f*concentration+.40f*z[out.key]-.10f*float(frame.missing);
        fault+=.08f*(float(frame.missing)-fault);
        out.risk=std::clamp((fault-.15f)/1.5f,0.f,1.f);
        for (int j=0;j<2;++j) {
            const float observation=z[24+j]/(.90f-.35f*out.risk);
            slow[j]+=.014f*std::clamp(observation-slow[j],-1.8f,1.8f);
            fast[j]+=.045f*std::clamp(observation-fast[j],-1.8f,1.8f);
            out.tracking[j]=slow[j];
            out.tracking[j+2]=fast[j];
        }
        if (context) {
            const float denominator=.05f+dot(ordered,ordered.data());
            for (int lag=1;lag<=8;++lag) {
                float cross=0.f;
                for (int i=0;i<Classes;++i) cross+=ordered[i]*ordered[(i+Classes-lag)%Classes];
                out.context[lag-1]=cross/denominator;
            }
        }
        return out;
    }
};

struct Delta {
    Mat<Slots,Classes> value{};
    Vec<Slots> quality{};
    Delta() { quality.fill(-100.f); }

    void update(int key,const Vec<Classes>& target,float amount) {
        if (amount==0.f) return;
        for (int i=0;i<Classes;++i) value[key][i]+=amount*(target[i]-value[key][i]);
    }
};

struct Consolidated {
    Delta feedback_memory{};
    Mat<Classes,Classes> centers{};
    std::array<uint32_t,Classes> visits{};
    Mat<2,6> readout{};
    Vec<6> precision{};
    uint32_t credits{}, seen_keys{};
    Consolidated() { precision.fill(.05f); }

    int coverage() const {
        return int(std::count_if(visits.begin(),visits.end(),[](uint32_t n) { return n>=2; }));
    }
};

struct Group {
    Delta working{};
    Consolidated learned{}, snapshot{};
    Vec<8> prototype{}, frozen_prototype{};
    bool frozen{};
};

struct GrowthEvent {
    int tick{}, columns{}, group{};
    float distance{};
    std::array<int,4> parents{};
};

struct Output {
    Vec<Y> y{}, base{};
    Vec<F> feature{};
    uint32_t mask{}, updated{};
    int group{}, columns{}, key{};
    float gate{}, distance{};
};

class Runtime {
public:
    Runtime(const std::string& path,int columns,bool live,int max_groups=Groups)
        : resident(columns), live(live), max_groups(max_groups) {
        std::ifstream file(path,std::ios::binary);
        std::array<char,8> magic{};
        uint32_t kind{};
        read(file,magic); read(file,kind);
        if (std::string(magic.data(),magic.size())!="ARCHSEL3" || kind!=3 ||
            (columns!=16 && columns!=20 && columns!=24) || max_groups<1 || max_groups>Groups)
            throw std::runtime_error("invalid PredDelta-v3 checkpoint or configuration");
        read(file,axes); read(file,router); read(file,drive); read(file,shift);
        read(file,memory_read); read(file,track_read); read(file,skip); read(file,head);
        read(file,bias); read(file,payload); read(file,gate); read(file,threshold); read(file,track);
        if (file.peek()!=EOF) throw std::runtime_error("unexpected PredDelta-v3 checkpoint data");
        threshold[0]=2.79f+.10f*std::tanh(threshold[0]);
    }

    int resident, active_group{}, allocated=1, tick{}, event_count{};
    uint32_t lesion{};
    std::array<Group,Groups> groups{};
    std::array<GrowthEvent,Groups-1> events{};
    std::array<int,Groups> freeze_ticks{-1,-1,-1};

    Output step(const Vec<X>& x) { return run(x,nullptr,false); }
    Output step_and_learn(const Vec<X>& x,const Vec<Y>& target,bool query) {
        return run(x,&target,query);
    }

private:
    bool live;
    int max_groups;
    Cleaner cleaner{};
    PredCode predcode{};
    Mat<X,X> axes{};
    Mat<M,X> router{};
    std::array<Mat<Width,X>,M> drive{};
    Mat<M,Width> shift{};
    std::array<Mat<Classes,Width>,Slots> memory_read{};
    std::array<Mat<6,Width>,M> track_read{};
    Mat<F,X> skip{};
    Mat<Y,F> head{};
    Vec<Y> bias{};
    Mat<Classes,Classes> payload{};
    Mat<1,X> gate{};
    Vec<1> threshold{};
    Mat<2,4> track{};
    Vec<M> usage{};
    Vec<8> estimate{};
    int novel{}, same_candidate{}, candidate=-1;

    static float distance(const Vec<8>& a,const Vec<8>& b) {
        float total=0.f;
        for (int i=0;i<8;++i) { const float d=a[i]-b[i]; total+=d*d; }
        return std::sqrt(total);
    }

    void freeze(int index) {
        auto& group=groups[index];
        if (group.frozen) return;
        group.snapshot=group.learned;
        group.frozen_prototype=group.prototype;
        group.frozen=true;
        freeze_ticks[index]=tick;
    }

    int compete(const Sensors& sensor,float& nearest_distance) {
        constexpr int warmup=384, patience=100;
        constexpr float new_threshold=.022f, margin=.006f;
        if (sensor.risk<.25f) {
            const float alpha=tick<warmup ? 1.f/float(tick+1) : .004f;
            for (int i=0;i<8;++i) estimate[i]+=alpha*(sensor.context[i]-estimate[i]);
        }
        if (tick<warmup) { groups[0].prototype=estimate; return -1; }
        int nearest=0;
        nearest_distance=distance(estimate,groups[0].prototype);
        for (int i=1;i<allocated;++i) {
            const float d=distance(estimate,groups[i].prototype);
            if (d<nearest_distance) { nearest=i; nearest_distance=d; }
        }
        if (sensor.risk>=.25f) { novel=0; same_candidate=0; return -1; }
        novel=nearest_distance>new_threshold ? novel+1 : 0;
        if (allocated<max_groups && groups[allocated-1].frozen && novel>=patience) return allocated;
        const float current=distance(estimate,groups[active_group].prototype);
        if (nearest!=active_group && nearest_distance<new_threshold && nearest_distance+margin<current) {
            if (candidate!=nearest) { candidate=nearest; same_candidate=0; }
            if (++same_candidate>=36) {
                active_group=nearest;
                same_candidate=0;
                candidate=-1;
            }
        } else {
            same_candidate=0;
            candidate=-1;
        }
        auto& group=groups[active_group];
        if (!group.frozen && nearest==active_group) {
            const float rate=nearest_distance<new_threshold ? .0025f : .001f;
            for (int j=0;j<8;++j) group.prototype[j]+=rate*(estimate[j]-group.prototype[j]);
        }
        return -1;
    }

    void recruit(int id,float separation) {
        const int previous=resident;
        resident=std::max(resident,16+4*id);
        uint32_t used=0;
        auto& event=events[event_count++];
        event={tick,resident,id,separation,{}};
        for (int i=0;i<4;++i) {
            int parent=-1;
            for (int column=0;column<previous;++column)
                if (!(used & (1u<<column)) && (parent<0 || usage[column]>usage[parent])) parent=column;
            event.parents[i]=parent;
            used|=1u<<parent;
        }
        groups[id].prototype=estimate;
        active_group=id;
        ++allocated;
        novel=0;
        same_candidate=0;
        candidate=-1;
    }

    Vec<Width> hidden(int column,const Vec<X>& z) const {
        Vec<Width> h{};
        for (int j=0;j<Width;++j) h[j]=std::tanh(dot(drive[column][j],z.data())+shift[column][j]);
        return h;
    }

    void project(Output& out,const Cleaned& frame,const Sensors& sensor,const Group& state) {
        const auto& z=sensor.effective;
        const int start=active_group ? 16+4*(active_group-1) : 0;
        const int memory_column=active_group ? start+(sensor.key%2) : sensor.key;
        const int first_track=active_group ? start+2 : Slots;
        const int stop_track=active_group ? start+4 : (live ? 16 : resident);
        std::array<int,2> ids{-1,-1};
        Vec<2> ranked{};
        ranked.fill(-std::numeric_limits<float>::infinity());
        for (int column=first_track;column<stop_track;++column) {
            const float value=dot(router[column],z.data());
            if (value>ranked[0]) { ranked[1]=ranked[0]; ids[1]=ids[0]; ranked[0]=value; ids[0]=column; }
            else if (value>ranked[1]) { ranked[1]=value; ids[1]=column; }
        }
        softmax<2>(ranked);
        out.mask=(1u<<memory_column)|(1u<<ids[0])|(1u<<ids[1]);
        const auto h=hidden(memory_column,z);
        const bool memory_visible=(lesion & (1u<<memory_column))==0;
        if (memory_visible) for (int i=0;i<Classes;++i)
            out.feature[i]=dot(memory_read[sensor.key][i],h.data());
        float track_visibility=0.f;
        for (int k=0;k<2;++k) {
            if (lesion & (1u<<ids[k])) continue;
            const auto state_h=hidden(ids[k],z);
            track_visibility+=ranked[k];
            for (int j=0;j<6;++j) out.feature[16+j]+=ranked[k]*dot(track_read[ids[k]][j],state_h.data());
        }
        for (int j=0;j<F;++j) out.feature[j]=.12f*std::tanh(out.feature[j]+dot(skip[j],frame.x.data()));
        if (memory_visible && !live) for (int i=0;i<Classes;++i)
            out.feature[i]+=state.working.value[sensor.key][i];
        for (int j=0;j<4;++j) out.feature[16+j]+=track_visibility*sensor.tracking[j];
        for (int i=0;i<Y;++i) out.y[i]=dot(head[i],out.feature.data())+bias[i];
        if (memory_visible && live) for (int i=0;i<Classes;++i)
            out.y[i]=8.f*state.working.value[sensor.key][i]+.05f*out.y[i];
        for (int i=0;i<2;++i) {
            float correction=0.f;
            for (int j=0;j<4;++j) correction+=track[i][j]*out.feature[16+j];
            out.y[16+i]+=correction;
        }
        if (live) for (const int column:{memory_column,ids[0],ids[1]}) usage[column]+=1.f;
    }

    static Vec<Classes> signature(const Sensors& sensor) {
        Vec<Classes> norm{};
        for (int i=0;i<Classes;++i) norm[i]=sensor.effective[Slots+i];
        const float scale=1.f/std::sqrt(.01f+dot(norm,norm.data()));
        for (float& value:norm) value*=scale;
        return norm;
    }

    Vec<Classes> decode(const Sensors& sensor,const Group& state,float& strength) const {
        Vec<Classes> value{};
        if (live && state.learned.coverage()>=8) {
            const auto unit=signature(sensor);
            float first=-1.f, second=-1.f;
            for (int i=0;i<Classes;++i) {
                const auto& center=state.learned.centers[i];
                const float similarity=state.learned.visits[i]
                    ? dot(center,unit.data())/std::sqrt(.01f+dot(center,center.data())) : -1.f;
                value[i]=12.f*similarity;
                if (similarity>first) { second=first; first=similarity; }
                else second=std::max(second,similarity);
            }
            strength=std::min(std::clamp((first-.65f)*8.f,0.f,1.f),
                              std::clamp((first-second-.08f)*8.f,0.f,1.f));
        } else {
            for (int i=0;i<Classes;++i)
                value[i]=dot(payload[i],sensor.effective.data()+Slots);
            if (live) {
                // Stage-0 stores anonymous latent coordinates. Live feedback
                // and centers store class probabilities in the group bank.
                softmax<Classes>(value);
                auto latent=value;
                for (int i=0;i<Classes;++i) value[i]=dot(latent,head[i].data())+bias[i];
            }
        }
        softmax<Classes>(value);
        return value;
    }

    void feedback(Output& out,Group& group,const Sensors& sensor,const Vec<Y>& target,bool query) {
        if (group.frozen || sensor.risk>.25f) return;
        auto& state=group.learned;
        const auto unit=signature(sensor);
        const int label=int(std::max_element(target.begin(),target.begin()+Classes)-target.begin());
        const float coherent=*std::max_element(unit.begin(),unit.end());
        if (!query && coherent>.66f && sensor.quality>2.15f) {
            const float gain=1.f/float(++state.visits[label]);
            for (int j=0;j<Classes;++j) state.centers[label][j]+=gain*(unit[j]-state.centers[label][j]);
        }
        Vec<Classes> observed{};
        observed[label]=1.f;
        state.feedback_memory.update(sensor.key,observed,1.f);
        state.seen_keys|=1u<<sensor.key;
        group.working.update(sensor.key,state.feedback_memory.value[sensor.key],1.f);
        Vec<6> gain{}, input{};
        for (int j=0;j<5;++j) input[j]=out.feature[16+j];
        input[5]=.10f;
        for (int j=0;j<6;++j) gain[j]=state.precision[j]*input[j];
        const float inverse=1.f/(1.f+dot(gain,input.data()));
        for (int j=0;j<6;++j) {
            gain[j]*=inverse;
            state.precision[j]=std::clamp((state.precision[j]-gain[j]*input[j]*state.precision[j])/.9999f,.002f,.08f);
        }
        for (int i=0;i<2;++i) {
            const float error=std::clamp(target[16+i]-out.y[16+i],-1.f,1.f);
            for (int j=0;j<6;++j)
                state.readout[i][j]=std::clamp(state.readout[i][j]+.40f*error*gain[j],-.15f,.15f);
        }
        out.updated=1;
        ++state.credits;
        if ((state.credits>=1200 && state.coverage()==Classes && state.seen_keys==255u) ||
            state.credits>=1800) freeze(active_group);
    }

    Output run(const Vec<X>& x,const Vec<Y>* target,bool query) {
        const auto frame=cleaner.step(x);
        const auto sensor=predcode.step(frame,axes,live);
        Output out;
        const int pending=live ? compete(sensor,out.distance) : -1;
        auto& state=groups[active_group];
        out.group=active_group;
        out.columns=resident;
        out.key=sensor.key;
        project(out,frame,sensor,state);
        out.base=out.y;
        if (live) {
            Vec<6> input{};
            for (int j=0;j<5;++j) input[j]=out.feature[16+j];
            input[5]=.10f;
            for (int i=0;i<2;++i) out.y[16+i]+=dot(state.learned.readout[i],input.data());
        }
        const float quality=sensor.quality+.10f*std::tanh(dot(gate[0],sensor.effective.data()));
        const float old=state.working.quality[sensor.key];
        const bool have_centers=state.learned.coverage()>=8 && live;
        const float boundary=have_centers ? 1.98f : threshold[0];
        const float cut=old<-10.f ? .85f : (1.f-sensor.risk)*boundary+sensor.risk*(old+.66f);
        out.gate=std::clamp((quality-cut)*4.f,0.f,1.f);
        state.working.quality[sensor.key]=std::max(old,quality);
        if (out.gate>0.f) {
            float strength=1.f;
            const auto value=decode(sensor,state,strength);
            out.gate*=strength;
            state.working.update(sensor.key,value,out.gate);
        }
        if (target && live) feedback(out,state,sensor,*target,query);
        if (pending>=0) recruit(pending,out.distance);
        ++tick;
        return out;
    }
};

} // namespace arch_v3
