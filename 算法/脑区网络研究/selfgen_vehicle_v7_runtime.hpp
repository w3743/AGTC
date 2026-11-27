#pragma once
#include "selfgen_vehicle_v7_world.hpp"
#include <bit>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace v7 {
constexpr int H=64, Base=16, Max=24, P=6, S=192, W=64, Heads=4, Window=384, F=8;
using Output=std::array<float,P>;
template<size_t R,size_t C> using Mat=std::array<std::array<float,C>,R>;

template<size_t N> float dot(const std::array<float,N>& a,const std::array<float,N>& b) {
    float sum=0;
    for(size_t i=0;i<N;++i) sum+=a[i]*b[i];
    return sum;
}
template<size_t R,size_t C> std::array<float,R> affine(const Mat<R,C>& a,const std::array<float,C>& b) {
    std::array<float,R> result;
    for(size_t i=0;i<R;++i) result[i]=dot(a[i],b);
    return result;
}
template<size_t N> void squash(std::array<float,N>& x) {
    for(float& v:x) v=std::tanh(v);
}
template<size_t N> float rms(const std::array<float,N>& x) {
    return 1.f/std::sqrt(dot(x,x)/float(N)+.001f);
}
inline float gate(float x) {
    const float p=1.f/(1.f+std::exp(-x)),p2=p*p,p4=p2*p2;
    return p4*p4;
}

struct Edge { uint8_t out,in; float weight; };
struct Sparse {
    Mat<H,D> input;
    Mat<Max,H> scale,bias;
    Mat<Max,D> route,write;
    std::array<float,Max> wb,tau;
    std::array<Mat<P,H>,Max> head;
    Mat<P,H> direct;
    Mat<Base,H> intra,inter;
    std::array<float,Base> ema;
    std::array<Mat<Base,H>,2> mask;
    std::array<std::array<Edge,2*H>,Max> edges{};
    std::array<int,Max> count{};
    Mat<Max,H> state{};
    Mat<Max,P> cached{};
    std::array<int,Base> wakes{};
    std::array<int,Base> lesions{};
    std::array<float,4> reserve{};

    void load(std::ifstream& f) {
        auto get=[&f](auto& x){ f.read(reinterpret_cast<char*>(&x),sizeof(x)); };
        get(input); get(scale); get(bias); get(route); get(write); get(wb); get(tau); get(head); get(direct);
        get(intra); get(inter); get(ema); get(mask);
        for(int m=0;m<Base;++m) for(int j=0;j<H;++j) {
            if(mask[0][m][j]) edges[m][count[m]++]={uint8_t(j),uint8_t((j*13+5)%H),intra[m][j]};
            // Fold the source's diagonal scale into the incoming edge weight at load time.
            const int source=(j*29+11)%H;
            if(mask[1][m][j]) edges[m][count[m]++]={uint8_t(j),uint8_t(source),inter[m][j]*scale[(m+Base-1)%Base][source]};
        }
        constexpr std::array<int,8> clones={1,5,9,13,3,7,11,15};
        for(int m=Base;m<Max;++m) {
            edges[m]=edges[clones[m-Base]];
            count[m]=count[clones[m-Base]];
        }
    }
    void reset() { state={}; cached={}; reserve={}; }
    Output step(const Frame& x,int group,int population) {
        auto drive=affine(input,x); squash(drive);
        std::array<float,3> scores{-1e30f,-1e30f,-1e30f};
        std::array<int,3> selected{};
        for(int i=0;i<Base;++i) {
            const float score=dot(route[i],x)-1.8f*(ema[i]-.1875f);
            for(int j=0;j<3;++j) if(score>scores[j]) {
                for(int z=2;z>j;--z) { scores[z]=scores[z-1]; selected[z]=selected[z-1]; }
                scores[j]=score; selected[j]=i; break;
            }
        }
        if(group>0&&population>=Base+4*group) {
            const int begin=Base+4*(group-1);
            float best=-1e30f;
            for(int i=begin;i<begin+4;++i) {
                const float s=dot(route[i],x);
                if(s>best) { best=s; selected[2]=i; }
            }
        }
        reserve={};
        for(const int m:selected) {
            if(m<Base&&lesions[m]) continue;
            if(m<Base) ++wakes[m];
            auto& z=state[m];
            std::array<float,H> candidate;
            for(int j=0;j<H;++j) candidate[j]=drive[j]*scale[m][j]+bias[m][j];
            for(int i=0;i<count[m];++i) {
                const auto e=edges[m][i];
                candidate[e.out]+=e.weight*drive[e.in];
            }
            const float w=(1.f-tau[m])*gate(dot(write[m],x)+wb[m]);
            squash(candidate);
            for(int j=0;j<H;++j) z[j]=(1.f-w)*z[j]+w*candidate[j];
            const float scale_norm=rms(z);
            if(m>=Base) {
                for(size_t j=0;j<reserve.size();++j) reserve[j]=clip(z[j]*scale_norm,-1.f,1.f);
            } else {
                for(int j=0;j<P;++j) cached[m][j]=dot(z,head[m][j])*scale_norm;
            }
        }
        Output out{};
        for(int j=3;j<P;++j) out[j]=dot(drive,direct[j]);
        for(int m=0;m<Base;++m) for(int j=0;j<P;++j) out[j]+=cached[m][j];
        return out;
    }
    int mac_bound() const {
        auto counts=count;
        std::sort(counts.begin(),counts.end(),std::greater<int>{});
        // Two context groups may inspect four routes. Only three columns update.
        return H*D+(Base+4+3)*D+3*H+counts[0]+counts[1]+counts[2]+3*3*H+3*P*H+3*H+3*H;
    }
};

struct Mamba {
    Mat<S,D> input,write;
    std::array<float,S> wb,tau,state{};
    Mat<S,S> mix;
    Mat<P,S> head,direct;
    void load(std::ifstream& f) {
        auto get=[&f](auto& x){ f.read(reinterpret_cast<char*>(&x),sizeof(x)); };
        get(input);get(write);get(wb);get(tau);get(mix);get(head);get(direct);
    }
    Output step(const Frame& x) {
        auto u=affine(input,x); squash(u);
        auto a=affine(write,x);
        for(int i=0;i<S;++i) {
            const float w=(1.f-tau[i])*gate(a[i]+wb[i]);
            state[i]=(1.f-w)*state[i]+w*u[i];
        }
        auto normalized=state;
        const float inverse=rms(state);
        for(float& p:normalized) p*=inverse;
        auto mixed=affine(mix,normalized);
        for(int i=0;i<S;++i) mixed[i]+=normalized[i];
        squash(mixed);
        auto out=affine(head,mixed);
        for(int i=3;i<P;++i) out[i]+=dot(u,direct[i]);
        return out;
    }
    static constexpr int mac_bound() { return 2*S*D+S*S+(P+3+3)*S; }
};

struct Transformer {
    Mat<W,D> input;
    Mat<W,W> q,k,v,o;
    Mat<2*W,W> ff1;
    Mat<W,2*W> ff2;
    Mat<P,W> head;
    Mat<Window,W> pos,keys{},values{};
    int tick=0;
    void load(std::ifstream& f) {
        auto get=[&f](auto& x){ f.read(reinterpret_cast<char*>(&x),sizeof(x)); };
        get(input);get(q);get(k);get(v);get(o);get(ff1);get(ff2);get(head);get(pos);
    }
    Output step(const Frame& x) {
        const int i=tick%Window,ticks=std::min(tick+1,Window);
        ++tick;
        auto u=affine(input,x);
        for(int j=0;j<W;++j) u[j]+=pos[i][j];
        squash(u);
        const auto query=affine(q,u);
        keys[i]=affine(k,u); values[i]=affine(v,u);
        std::array<float,W> weighted{};
        constexpr int Width=W/Heads;
        for(int h=0;h<Heads;++h) {
            std::array<float,Window> logits;
            float maxlog=-1e30f,sum=0;
            for(int t=0;t<ticks;++t) {
                float a=0;
                for(int j=h*Width;j<(h+1)*Width;++j) a+=query[j]*keys[t][j];
                logits[t]=a*.25f; maxlog=std::max(maxlog,logits[t]);
            }
            for(int t=0;t<ticks;++t) {
                logits[t]=std::exp(logits[t]-maxlog); sum+=logits[t];
                for(int j=h*Width;j<(h+1)*Width;++j) weighted[j]+=logits[t]*values[t][j];
            }
            for(int j=h*Width;j<(h+1)*Width;++j) weighted[j]/=sum;
        }
        auto hidden=affine(o,weighted);
        for(int j=0;j<W;++j) hidden[j]+=u[j];
        auto ff=affine(ff1,hidden); squash(ff);
        const auto resid=affine(ff2,ff);
        for(int j=0;j<W;++j) hidden[j]+=resid[j];
        return affine(head,hidden);
    }
    static constexpr int mac_bound() { return W*D+8*W*W+2*Window*W+P*W; }
};

using Feature=std::array<float,F>;
struct Plastic {
    std::array<Feature,3> order{};
    Feature yaw{};
    std::array<float,2> prototype{};
    int writes=0;
};
struct Feedback { int dock_order=-1; };
struct Result { Output out; float trim; int group,population; };
struct Learner {
    std::array<Plastic,3> groups{};
    Feature eligibility{};
    int population=Base,context=0,active=0;
    int count=0,fault_count=0, rule_recruited_at=-1, drag_recruited_at=-1;
    bool have_previous=false;
    float previous_prediction=0;
    Learner() { groups[0].prototype={.8f,-.71f}; }
    void reset_stream() { eligibility={}; context=0; active=0; have_previous=false; previous_prediction=0; }
    static void update(Feature& w,const Feature& phi,float error,float rate) {
        const float gain=rate*clip(error,-6,6)/(.13f+dot(phi,phi));
        for(int i=0;i<F;++i) w[i]=clip(w[i]+gain*phi[i],-12,12);
    }
    static Feature order_features(const Output& raw,const std::array<float,4>& reserve) {
        return {1.f,std::tanh(raw[0]*.5f),std::tanh(raw[1]*.5f),std::tanh(raw[2]*.5f),
                reserve[0]*.12f,reserve[1]*.12f,reserve[2]*.12f,reserve[3]*.12f};
    }
    static Feature dynamics_features(const Frame& x,const std::array<float,4>& reserve) {
        return {clip(x[42],-.5f,1.2f),clip(x[43]-x[42],-1,1)*.25f,x[45]*.16f,x[49]*.10f,
                reserve[0]*.045f,reserve[1]*.045f,reserve[2]*.045f,reserve[3]*.045f};
    }
    void sense(const Frame& x,bool allow,bool dynamic) {
        ++count;
        if(x[41]<-.19f&&std::abs(x[0]-x[1])>.31f) {
            const std::array<float,2> observation{x[2],x[41]};
            const auto distance=[&observation](const Plastic& g){
                return sq(observation[0]-g.prototype[0])+sq(observation[1]-g.prototype[1]);
            };
            if(allow&&rule_recruited_at<0&&distance(groups[0])>.17f) {
                groups[1].prototype=observation;
                rule_recruited_at=count;
                if(dynamic) population=std::max(population,20);
            }
            context=rule_recruited_at>=0&&distance(groups[1])<distance(groups[0])?1:0;
        }
        const float error=x[44]-.96f*(x[43]-x[42])/Gauge-clip(previous_prediction,-.11f,.11f);
        const bool surprise=have_previous&&std::abs(error)>.265f&&std::max(x[42],x[43])>.19f;
        if(surprise) ++fault_count;
        if(allow&&surprise&&drag_recruited_at<0) {
            groups[2].prototype={std::abs(error),x[42]};
            drag_recruited_at=count;
            if(dynamic) population=24;
        }
        if(drag_recruited_at>=0&&surprise) active=2;
        else if(active!=2) active=context;
        if(allow&&active==2&&have_previous&&std::abs(eligibility[0])>.09f)
            update(groups[2].yaw,eligibility,error-dot(groups[2].yaw,eligibility),.82f);
    }
    Result output(Output raw,const Frame& x,const std::array<float,4>& reserve,Feedback feedback,bool allow) {
        const auto phi=order_features(raw,reserve);
        for(int bit=0;bit<3;++bit) raw[bit]+=active==1?dot(groups[1].order[bit],phi):0.f;
        // The signed dispatcher reply is available only after the controller submits a bay request.
        if(allow&&active==1&&feedback.dock_order>=0) {
            for(int bit=0;bit<3;++bit) {
                const float target=(feedback.dock_order&(1<<(2-bit)))?5.f:-5.f;
                update(groups[1].order[bit],phi,target-raw[bit],.76f);
            }
            ++groups[1].writes;
        }
        eligibility=dynamics_features(x,reserve);
        previous_prediction=raw[4];
        have_previous=true;
        const float trim=active==2?clip(dot(groups[2].yaw,eligibility),-2.4f,2.4f):0.f;
        return {raw,trim,active,population};
    }
};

struct Policy {
    int index;
    Sparse columns;
    Mamba mamba;
    Transformer transformer;
    Learner live;
    explicit Policy(const char* path) {
        static_assert(std::endian::native==std::endian::little);
        std::ifstream f(path,std::ios::binary);
        char magic[8];
        f.read(magic,8); f.read(reinterpret_cast<char*>(&index),4);
        if(!f||std::memcmp(magic,"SGVEH7F\0",8)!=0||index<0||index>3) throw std::runtime_error("invalid FTBin header");
        if(index<2) columns.load(f);
        else if(index==2) mamba.load(f);
        else transformer.load(f);
        if(!f||f.peek()!=EOF) throw std::runtime_error("invalid FTBin length");
    }
    void reset() { columns.reset(); mamba.state={}; transformer.tick=0; live.reset_stream(); }
    int bound() const { return index<2?columns.mac_bound():index==2?Mamba::mac_bound():Transformer::mac_bound(); }
    Result tick(const Frame& x,Feedback feedback,bool allow) {
        live.sense(x,allow,index==0);
        Output raw;
        if(index<2) raw=columns.step(x,live.active,live.population);
        else if(index==2) raw=mamba.step(x);
        else raw=transformer.step(x);
        return live.output(raw,x,columns.reserve,feedback,allow);
    }
    Result step(const Frame& x) { return tick(x,{},false); }
    Result step_and_learn(const Frame& x,Feedback fb) { return tick(x,fb,true); }
};
inline int decode(const Output& out) { return 4*(out[0]>0)+2*(out[1]>0)+(out[2]>0); }
}
