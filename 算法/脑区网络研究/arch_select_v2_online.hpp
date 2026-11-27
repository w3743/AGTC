#pragma once
#include "arch_select_v2_runtime.hpp"

namespace arch_select {

constexpr int Groups=3, Keys=8, Label=16, Descriptor=Label/2;
enum class Policy { forward, fixed, protected_groups, shared };
constexpr uint32_t disable_binding=1u, disable_readout=2u, disable_growth=4u;
constexpr uint32_t shared_capacity=8u, one_way=16u, no_second_growth=32u;

struct OnlineOptions {
    Policy policy=Policy::protected_groups;
    int columns=16;
    uint32_t lesion{}, interventions{};
    float threshold=.038f;
    int warmup=1024, patience=320;
};

struct SensorMaps {
    Mat<Keys,X+1> key{};
    Mat<Label,X+1> payload{};

    explicit SensorMaps(const std::string& path) {
        std::ifstream file(path,std::ios::binary);
        std::array<char,8> magic{};
        read(file,magic);
        if (std::string(magic.data(),magic.size())!="ASENSR02")
            throw std::runtime_error("invalid sensor calibration");
        read(file,key);
        read(file,payload);
        if (file.peek()!=EOF) throw std::runtime_error("unexpected sensor calibration data");
    }

    Vec<Keys> decode_key(const Vec<X>& x) const {
        Vec<Keys> score{};
        for (int i=0;i<Keys;++i) score[i]=dot(x,key[i].data())+key[i][X];
        return score;
    }

    Vec<Descriptor> describe(const Vec<X>& x) const {
        Vec<Label> p{};
        for (int i=0;i<Label;++i) p[i]=dot(x,payload[i].data())+payload[i][X]-.0625f;
        const float inv=1.f/(.05f+dot(p,p.data()));
        Vec<Descriptor> cross{};
        // Pool every circular lag on the calibrated nominal label axes.
        for (int lag=1;lag<=Descriptor;++lag) {
            float value=0.f;
            for (int i=0;i<Label;++i) value+=p[i]*p[(i+Label-lag)%Label];
            cross[lag-1]=value*inv;
        }
        return cross;
    }
};

struct Learner {
    Mat<Y,F> weights{};
    Vec<F> precision{};
    Mat<Keys,Label> binding{};
    std::array<uint32_t,Keys> visits{};
    Learner() { precision.fill(1.f); }

    void predict(Vec<Y>& y, const Vec<F>& feature, int key, float confidence,
                 uint32_t options) const {
        if ((options & disable_readout)==0)
            for (int i=0;i<Y;++i) y[i]+=dot(weights[i],feature.data());
        if ((options & disable_binding)==0 && visits[key] && confidence>.13f)
            for (int i=0;i<Label;++i) y[i]+=4.f*binding[key][i];
    }

    void update(const Vec<Y>& y, const Vec<Y>& target, const Vec<F>& feature,
                int key, float confidence, bool score, uint32_t options) {
        if ((options & disable_readout)==0) {
            // Scalar innovation denominator with a diagonal covariance estimate.
            Vec<F> gain{};
            for (int j=0;j<F;++j) gain[j]=precision[j]*feature[j];
            const float scale=1.f/(.98f+dot(gain,feature.data()));
            for (int j=0;j<F;++j) {
                gain[j]*=scale;
                precision[j]=std::clamp(
                    (precision[j]-gain[j]*feature[j]*precision[j])/.998f, .002f, 2.f);
            }
            Vec<Y> error{};
            if (score) {
                const float maximum=*std::max_element(y.begin(),y.begin()+Label);
                float sum=0.f;
                for (int i=0;i<Label;++i) { error[i]=std::exp(y[i]-maximum); sum+=error[i]; }
                for (int i=0;i<Label;++i) error[i]=target[i]-error[i]/sum;
                error[18]=target[18]-sigmoid(y[18]);
            }
            for (int i=16;i<18;++i) error[i]=std::clamp(target[i]-y[i],-1.f,1.f);
            for (int i=0;i<Y;++i) {
                const float rate=i<Label ? .22f : (i<18 ? .92f : .18f);
                const float residual=rate*error[i];
                for (int j=0;j<F;++j) weights[i][j]+=residual*gain[j];
            }
        }
        // Commit the observed value after emitting the current prediction.
        if ((options & disable_binding)==0 && confidence>.13f) {
            for (int i=0;i<Label;++i) binding[key][i]=target[i];
            ++visits[key];
        }
    }
};

struct OnlineEvent {
    int tick{}, columns{}, group{};
    float distance{};
    std::array<int,4> parents{};
};

struct OnlineResult {
    Result result{};
    int group{}, columns{};
    uint32_t updates{};
    int key{};
    float confidence{}, distance{};
    Vec<Y> base{};
    Vec<F> feature{};
};

class Online {
public:
    Online(const std::string& path,const std::string& calibration,OnlineOptions config)
        : core(path,config.columns), maps(calibration), options(config) {
        if (protected_policy() && (core.kind>=4 || config.columns!=16))
            throw std::runtime_error("protected growth requires a 16-column candidate");
        if (!std::isfinite(options.threshold) || options.threshold<=0.f ||
            options.warmup<1 || options.patience<3)
            throw std::runtime_error("invalid detector settings");
    }

    std::array<Learner,Groups> learners{}, frozen_learners{};
    std::array<Vec<Descriptor>,Groups> prototypes{};
    std::array<OnlineEvent,Groups-1> events{};
    int event_count{}, tick{}, group{}, group_count=1;

    const auto& fast_weights() const { return core.fast_weights(); }

    OnlineResult step(const Vec<X>& x) {
        auto out=predict(x);
        commit_recruitment();
        return out;
    }

    OnlineResult step_and_learn(const Vec<X>& x,const Vec<Y>& target,bool score) {
        auto out=predict(x);
        feedback(out,target,score);
        commit_recruitment();
        return out;
    }

private:
    OnlineResult predict(const Vec<X>& x) {
        OnlineResult out;
        out.columns=core.columns;
        if (protected_policy()) route(x,out.distance);
        core.lesion=options.lesion;
        core.group=group;
        core.route_mask=~uint32_t(0);
        if (options.policy==Policy::protected_groups && !(options.interventions & shared_capacity))
            core.route_mask=group_mask();
        out.result=core.step(x);
        out.base=out.result.output;
        out.feature=core.features();
        out.group=group;
        if (options.policy!=Policy::forward) {
            auto decoded=maps.decode_key(x);
            out.key=int(std::max_element(decoded.begin(),decoded.end())-decoded.begin());
            const float maximum=decoded[out.key];
            decoded[out.key]=-std::numeric_limits<float>::infinity();
            out.confidence=maximum-*std::max_element(decoded.begin(),decoded.end());
            learners[learner_index()].predict(
                out.result.output,out.feature,out.key,out.confidence,options.interventions);
        }
        ++tick;
        return out;
    }

    void feedback(OnlineResult& out,const Vec<Y>& target,bool score) {
        if (options.policy==Policy::forward) return;
        const bool latest_group=group==group_count-1;
        if (options.policy==Policy::protected_groups && !latest_group) return;
        learners[learner_index()].update(out.result.output,target,out.feature,
            out.key,out.confidence,score,options.interventions);
        out.updates=1;
    }

    Runtime core;
    SensorMaps maps;
    OnlineOptions options;
    Vec<Descriptor> estimate{};
    int novelty{}, switch_count{}, switch_candidate=-1, quality_samples{};
    float quality=1.f;
    bool pending_recruitment{};

    void commit_recruitment() {
        if (!pending_recruitment) return;
        frozen_learners[group_count-1]=learners[group_count-1];
        group=group_count++;
        pending_recruitment=false;
    }

    bool protected_policy() const {
        return options.policy==Policy::protected_groups || options.policy==Policy::shared;
    }

    int learner_index() const { return options.policy==Policy::protected_groups ? group : 0; }

    uint32_t group_mask() const {
        constexpr std::array<uint32_t,Groups> keep{0xffffu,0xf0000u,0xf00000u};
        return keep[group];
    }

    static float distance(const Vec<Descriptor>& a,const Vec<Descriptor>& b) {
        float result=0.f;
        for (int i=0;i<Descriptor;++i) {
            const float delta=a[i]-b[i];
            result+=delta*delta;
        }
        return std::sqrt(result);
    }

    void route(const Vec<X>& x,float& best_distance) {
        const bool usable=dot(x,x.data())<30.f;
        quality+=.025f*(float(usable)-quality);
        if (tick>=options.warmup && quality<.82f) {
            estimate=prototypes[group];
            novelty=switch_count=0;
            switch_candidate=-1;
            return;
        }
        if (usable) {
            const auto descriptor=maps.describe(x);
            ++quality_samples;
            const float alpha=tick<options.warmup ? 1.f/float(quality_samples) : .0017f;
            for (int i=0;i<Descriptor;++i) estimate[i]+=alpha*(descriptor[i]-estimate[i]);
        }
        if (tick<options.warmup) {
            prototypes[0]=estimate;
            return;
        }
        int nearest=0;
        best_distance=distance(estimate,prototypes[0]);
        for (int candidate=1;candidate<group_count;++candidate) {
            const float d=distance(estimate,prototypes[candidate]);
            if (d<best_distance) { nearest=candidate; best_distance=d; }
        }
        if (best_distance>options.threshold) ++novelty;
        else novelty=0;
        if (!(options.interventions & disable_growth) &&
            (group_count==1 || !(options.interventions & no_second_growth)) &&
            group_count<Groups && novelty>=options.patience) {
            // The birth tick still uses exactly the previous group and visible modules.
            pending_recruitment=true;
            prototypes[group_count]=estimate;
            core.recruit();
            events[event_count++]={tick,core.columns,group_count,best_distance,
                                   core.events[core.event_count-1].parents};
            novelty=switch_count=0;
            switch_candidate=-1;
            return;
        }
        if (!(options.interventions & one_way) && nearest!=group &&
            best_distance<options.threshold &&
            best_distance+.012f<distance(estimate,prototypes[group])) {
            if (switch_candidate!=nearest) { switch_candidate=nearest; switch_count=0; }
            ++switch_count;
            if (switch_count>=options.patience/3) {
                group=nearest;
                switch_count=0;
            }
        } else {
            switch_count=0;
            switch_candidate=-1;
        }
        if (group==group_count-1 && nearest==group && best_distance<options.threshold) {
            for (int i=0;i<Descriptor;++i)
                prototypes[group][i]+=.0006f*(estimate[i]-prototypes[group][i]);
        }
    }
};

} // namespace arch_select







