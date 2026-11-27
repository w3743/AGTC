#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace arch_select {
constexpr int X=32, Y=19, F=22, M=24, D=50, PD=34, K=3, A=16;
constexpr int H=46, S=10, Q=28, W=32, WL=512, R=48, Heads=2;
template<int N> using Vec = std::array<float,N>;
template<int Rows,int Cols> using Mat = std::array<Vec<Cols>,Rows>;

template<class T> void read(std::istream& file,T& value) {
    if (!file.read(reinterpret_cast<char*>(&value),sizeof(value)))
        throw std::runtime_error("truncated input");
}
template<class T> void write(std::ostream& file,const T& value) {
    if (!file.write(reinterpret_cast<const char*>(&value),sizeof(value)))
        throw std::runtime_error("write failed");
}
inline float sigmoid(float x) { return 1.f/(1.f+std::exp(-x)); }
inline float softplus(float x) { return std::max(x,0.f)+std::log1p(std::exp(-std::abs(x))); }
inline float silu(float x) { return x*sigmoid(x); }

template<std::size_t N> float dot(const std::array<float,N>& a,const float* b,float value=0.f) {
    for (std::size_t i=0;i<N;++i) value+=a[i]*b[i];
    return value;
}
template<std::size_t N> void rms(std::array<float,N>& value) {
    const float inv=1.f/std::sqrt(dot(value,value.data())/float(N)+1.e-4f);
    for (auto& element:value) element*=inv;
}

struct Growth {
    int tick{}, columns{};
    std::array<int,4> parents{};
};
struct Result {
    Vec<Y> output{};
    uint32_t active{};
};

class Runtime {
public:
    explicit Runtime(const std::string& path,int initial_columns=16) : columns(initial_columns) {
        std::ifstream file(path,std::ios::binary);
        std::array<char,8> magic{};
        read(file,magic);
        if (std::string(magic.data(),magic.size())!="ARCHSEL2")
            throw std::runtime_error("invalid v2 checkpoint");
        read(file,kind);
        if ((kind!=0 && kind!=3 && kind!=4 && kind!=5 && kind!=6 && kind!=7) ||
            columns<16 || columns>M || (kind>=4 && columns!=16))
            throw std::runtime_error("invalid architecture or column count");
        read(file,skip); read(file,head); read(file,out_bias);
        if (kind<5) {
            read(file,router);
            if (kind==3) {
                read_columns(file,predictive_columns);
                read(file,reliability); read(file,pred_rate); read(file,innovation);
                read(file,decode); read(file,decode_bias);
                read(file,event); read(file,event_coef); read(file,event_threshold);
                read(file,plasticity); read(file,memory_diag);
                for (float& a:pred_rate) a=sigmoid(a);
                for (float& a:plasticity) a=std::clamp(a,0.f,1.f);
                for (auto& row:predictive_columns.leak)
                    for (auto& a:row) a=.05f+.90f*a;
            } else {
                read_columns(file,vector_columns);
            }
        } else if (kind==5) {
            read(file,select); read(file,select_bias); read(file,pole); read(file,conv);
            read(file,direct); read(file,ssm_mix); read(file,ssm_read);
            for (auto& row:pole) for (auto& a:row) a=0.035f+softplus(a);
        } else {
            read(file,embed); read(file,qkv);
            if (kind==7) read(file,relative_long);
            else read(file,relative_short);
            read(file,attention_out); read(file,ff_up); read(file,ff_down); read(file,tf_read);
        }
        if (file.peek()!=EOF) throw std::runtime_error("unexpected checkpoint data");
        birth.fill(-1);
    }

    uint32_t kind{};
    int columns{}, tick{}, group{};
    uint32_t lesion{}, route_mask=~uint32_t(0);
    std::array<Growth,2> events{};
    int event_count{};
    const Vec<F>& features() const { return feature; }
    const std::array<Mat<A,A>,M>& fast_weights() const { return assoc; }

    Result step(const Vec<X>& x) {
        Result result;
        Vec<X> effective=x;
        if (kind<5) {
            KeyValue binding{};
            Vec<X> routing_input=x;
            if (kind==3) binding=sensors(x,effective,routing_input);
            result.active=route(routing_input,binding.key);
            if (kind==3) update_columns(predictive_columns,effective,&binding);
            else update_columns(vector_columns,effective,nullptr);
        } else if (kind==5) {
            selective(x);
        } else if (kind==6) {
            attention(x,relative_short);
        } else {
            attention(x,relative_long);
        }
        for (int j=0;j<F;++j) feature[j]+=dot(skip[j],effective.data());
        for (int i=0;i<Y;++i) result.output[i]=dot(head[i],feature.data())+out_bias[i];
        ++tick;
        return result;
    }

    void recruit() {
        if (kind>=4 || columns>M-4 || event_count>=int(events.size())) return;
        Growth& event=events[event_count++];
        event.tick=tick;
        event.columns=columns+4;
        uint32_t chosen=0;
        for (int slot=0;slot<4;++slot) {
            int parent=-1;
            for (int m=0;m<columns;++m)
                if (!(chosen & (1u<<m)) && (parent<0 || salience[m]>salience[parent]))
                    parent=m;
            chosen|=1u<<parent;
            event.parents[slot]=parent;
            birth[columns+slot]=event.tick;
        }
        columns+=4;
    }

private:
    template<int Width> struct Columns {
        std::array<Mat<Width,X>,M> drive{};
        Mat<M,Width> shift{}, leak{}, hidden{};
        std::array<Mat<F,Width>,M> readout{};
    };
    template<int Width> static void read_columns(std::istream& file,Columns<Width>& p) {
        read(file,p.drive); read(file,p.shift); read(file,p.leak); read(file,p.readout);
        for (auto& row:p.leak) for (float& a:row) a=sigmoid(a);
    }
    struct KeyValue { int key{}; Vec<A> value{}; float gate{}; };
    Mat<F,X> skip{};
    Mat<Y,F> head{};
    Vec<Y> out_bias{};
    Vec<F> feature{};
    Mat<M,X> router{};
    Columns<D> vector_columns{};
    Columns<PD> predictive_columns{};
    Vec<M> plasticity{};
    Mat<M,A> memory_diag{};
    std::array<Mat<A,A>,M> assoc{};
    Vec<X> reliability{}, pred_rate{}, innovation{}, event{};
    Mat<3,X> forecasts{};
    Mat<24,X> decode{};
    Vec<24> decode_bias{};
    Vec<4> event_coef{};
    Vec<1> event_threshold{};
    Mat<3,M> previous{}, load{};
    Vec<M> salience{};
    std::array<int,M> birth{};
    std::array<int,K> winners{};
    Vec<K> mixture{};
    Mat<3*H+2*S,X> select{};
    Vec<3*H+2*S> select_bias{};
    Mat<H,S> pole{}, ssm{};
    Mat<H,3> conv{};
    Vec<H> old1{},old2{},direct{};
    Mat<H,H> ssm_mix{};
    Mat<F,H> ssm_read{};
    Mat<Q,X> embed{};
    Mat<3*Q,Q> qkv{};
    Mat<Heads,W> relative_short{};
    Mat<Heads,WL> relative_long{};
    Mat<WL,Q> keys{}, values{};
    Mat<Q,Q> attention_out{};
    Mat<R,Q> ff_up{};
    Mat<Q,R> ff_down{};
    Mat<F,Q> tf_read{};
    int cache_position{};

    KeyValue sensors(const Vec<X>& x,Vec<X>& effective,Vec<X>& routing_input) {
        Vec<X> raw{};
        auto& forecast=forecasts[group];
        for (int i=0;i<X;++i) {
            const float difference=x[i]-forecast[i];
            const float surprise=std::tanh(difference/1.25f);
            const float confidence=sigmoid(reliability[i]-2.8f*std::abs(surprise));
            effective[i]=forecast[i]+confidence*difference;
            forecast[i]+=pred_rate[i]*(confidence*surprise);
            routing_input[i]=effective[i]+0.20f*surprise;
            raw[i]=x[i]+innovation[i]*surprise;
        }
        KeyValue binding;
        float best_key=-std::numeric_limits<float>::infinity();
        for (int j=0;j<8;++j) {
            const float score=dot(decode[j],raw.data())+decode_bias[j];
            if (score>best_key) { best_key=score; binding.key=j; }
        }
        float first=-std::numeric_limits<float>::infinity(), second=first;
        float energy=0.f;
        for (int i=0;i<A;++i) {
            const float value=dot(decode[i+8],raw.data())+decode_bias[i+8];
            binding.value[i]=value;
            energy+=value*value;
            if (value>first) { second=first; first=value; }
            else second=std::max(second,value);
        }
        float logit=dot(event,raw.data())+event_coef[0];
        logit+=event_coef[1]*first;
        logit+=event_coef[2]*(first-second);
        logit+=event_coef[3]*energy;
        binding.gate=std::clamp(0.50f*(logit-event_threshold[0]),0.f,1.f);
        float total=0.f;
        for (float& value:binding.value) { value=std::exp(value-first); total+=value; }
        for (float& value:binding.value) value/=total;
        return binding;
    }

    uint32_t route(const Vec<X>& x,int key) {
        int visible=0;
        for (int m=0;m<columns;++m)
            if (((route_mask>>m)&1u) && birth[m]!=tick) ++visible;
        if (visible<K) throw std::runtime_error("route mask selects fewer than three columns");
        const int slot=kind==3 ? (group==0 ? key : 16+(group-1)*4+key%4) : -1;
        Vec<K> ranked{};
        ranked.fill(-std::numeric_limits<float>::infinity());
        winners.fill(-1);
        for (int m=0;m<columns;++m) {
            if (!((route_mask>>m)&1u) || birth[m]==tick) continue;
            float score=dot(router[m],x.data());
            if (kind!=4) {
                auto& inertia=previous[group][m];
                inertia+=0.55f*(score-inertia);
                score=inertia-1.2f*(load[group][m]-float(K)/float(visible));
            }
            const int age=tick-birth[m];
            if (birth[m]>=0 && age<192) score+=std::log(float(age)/192.f);
            const float rank=m==slot ? std::numeric_limits<float>::infinity() : score;
            for (int k=0;k<K;++k) if (rank>ranked[k]) {
                for (int j=K-1;j>k;--j) {
                    ranked[j]=ranked[j-1]; winners[j]=winners[j-1]; mixture[j]=mixture[j-1];
                }
                ranked[k]=rank; winners[k]=m; mixture[k]=score;
                break;
            }
        }
        uint32_t active=0;
        const float maximum=*std::max_element(mixture.begin(),mixture.end());
        float total=0.f;
        for (int k=0;k<K;++k) {
            active|=1u<<winners[k];
            mixture[k]=std::exp(mixture[k]-maximum);
            total+=mixture[k];
        }
        for (float& alpha:mixture) alpha/=total;
        if (kind!=4) for (int m=0;m<columns;++m) {
            if (!((route_mask>>m)&1u) || birth[m]==tick) continue;
            const float won=float((active>>m)&1u);
            load[group][m]+=0.025f*(won-load[group][m]);
            salience[m]+=0.001f*(won-salience[m]);
        }
        return active;
    }

    template<int Width> void update_columns(Columns<Width>& pool,const Vec<X>& x,const KeyValue* binding) {
        feature.fill(0.f);
        Vec<A> recalled{};
        Vec<A> key{};
        if (binding) for (int i=0;i<A;++i)
            key[i]=(std::popcount(unsigned(binding->key & i))%2==0) ? .25f : -.25f;
        for (int k=0;k<K;++k) {
            const int m=winners[k];
            auto& hidden=pool.hidden[m];
            for (int d=0;d<Width;++d) {
                const float drive=std::tanh(dot(pool.drive[m][d],x.data())+pool.shift[m][d]);
                hidden[d]+=(1.f-pool.leak[m][d])*(drive-hidden[d]);
            }
            auto normalized=hidden;
            rms(normalized);
            const bool visible=(lesion & (1u<<m))==0;
            if (visible) for (int j=0;j<F;++j)
                feature[j]+=mixture[k]*dot(pool.readout[m][j],normalized.data());
            if (binding) {
                constexpr Vec<K> association_mixture{.80f,.10f,.10f};
                const float strength=binding->gate*plasticity[m];
                for (int i=0;i<A;++i) {
                    auto& row=assoc[m][i];
                    const float value=dot(row,key.data());
                    if (visible) recalled[i]+=value*memory_diag[m][i]*association_mixture[k];
                    const float error=strength*(binding->value[i]-value);
                    for (int j=0;j<A;++j) row[j]+=error*key[j];
                }
            }
        }
        if (binding) for (int i=0;i<A;++i) feature[i]+=recalled[i];
    }

    void selective(const Vec<X>& x) {
        Vec<3*H+2*S> z{};
        for (int i=0;i<int(z.size());++i) z[i]=dot(select[i],x.data())+select_bias[i];
        Vec<H> filtered{};
        for (int i=0;i<H;++i) {
            const Vec<3> history={z[i],old1[i],old2[i]};
            const float u=silu(dot(conv[i],history.data()));
            old2[i]=old1[i]; old1[i]=z[i];
            const float dt=softplus(z[2*H+i]);
            float value=0.f;
            for (int j=0;j<S;++j) {
                const float delta=std::expm1(-dt*pole[i][j]);
                const float zoh=-delta/pole[i][j];
                ssm[i][j]=(1.f+delta)*ssm[i][j]+zoh*u*z[3*H+j];
                value+=ssm[i][j]*z[3*H+S+j];
            }
            filtered[i]=(value+direct[i]*u)*silu(z[H+i]);
        }
        Vec<H> mixed{};
        for (int i=0;i<H;++i) mixed[i]=std::tanh(dot(ssm_mix[i],filtered.data()));
        for (int i=0;i<F;++i) feature[i]=dot(ssm_read[i],mixed.data());
    }

    template<std::size_t Window> void attention(const Vec<X>& x,const std::array<std::array<float,Window>,Heads>& relative) {
        Vec<Q> residual{};
        for (int i=0;i<Q;++i) residual[i]=dot(embed[i],x.data());
        auto normalized=residual;
        rms(normalized);
        Vec<Q> query{};
        cache_position=(cache_position+Window-1)%Window;
        for (int i=0;i<Q;++i) {
            query[i]=dot(qkv[i],normalized.data());
            keys[cache_position][i]=dot(qkv[Q+i],normalized.data());
            values[cache_position][i]=dot(qkv[2*Q+i],normalized.data());
        }
        Vec<Q> attended{};
        constexpr int Depth=Q/Heads;
        for (int head_id=0;head_id<Heads;++head_id) {
            const int start=head_id*Depth;
            std::array<float,Window> scores{};
            float maximum=-std::numeric_limits<float>::infinity();
            for (std::size_t t=0;t<Window;++t) {
                const auto& key=keys[(cache_position+t)%Window];
                float qk=0.f;
                for (int i=start;i<start+Depth;++i) qk+=query[i]*key[i];
                scores[t]=qk/std::sqrt(float(Depth))+relative[head_id][t];
                maximum=std::max(maximum,scores[t]);
            }
            float norm=0.f;
            for (auto& value:scores) { value=std::exp(value-maximum); norm+=value; }
            for (std::size_t t=0;t<Window;++t) {
                const auto& value=values[(cache_position+t)%Window];
                const float alpha=scores[t]/norm;
                for (int i=start;i<start+Depth;++i) attended[i]+=alpha*value[i];
            }
        }
        for (int i=0;i<Q;++i) residual[i]+=dot(attention_out[i],attended.data());
        normalized=residual;
        rms(normalized);
        Vec<R> intermediate{};
        for (int i=0;i<R;++i) intermediate[i]=silu(dot(ff_up[i],normalized.data()));
        for (int i=0;i<Q;++i) residual[i]+=dot(ff_down[i],intermediate.data());
        rms(residual);
        for (int i=0;i<F;++i) feature[i]=dot(tf_read[i],residual.data());
    }
};
} // namespace arch_select
