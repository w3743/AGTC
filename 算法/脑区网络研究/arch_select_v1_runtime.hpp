#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace arch_select {
constexpr int X=32, Y=19, F=22, M=24, D=48, K=3, A=16;
constexpr int H=44, S=10, Q=28, W=32, R=44, Heads=2;
template<int N> using Vec = std::array<float, N>;
template<int Rows, int Cols> using Mat = std::array<Vec<Cols>, Rows>;

template<class T> void read(std::istream& file, T& value) {
    if (!file.read(reinterpret_cast<char*>(&value), sizeof(value)))
        throw std::runtime_error("truncated input");
}
template<class T> void write(std::ostream& file, const T& value) {
    if (!file.write(reinterpret_cast<const char*>(&value), sizeof(value)))
        throw std::runtime_error("write failed");
}
inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
inline float softplus(float x) { return std::max(x, 0.f) + std::log1p(std::exp(-std::abs(x))); }
inline float silu(float x) { return x * sigmoid(x); }

template<std::size_t N> float dot(const std::array<float, N>& a, const float* b, float value=0.f) {
    for (std::size_t i=0; i<N; ++i) value += a[i]*b[i];
    return value;
}
template<std::size_t N> void rms(std::array<float, N>& value) {
    const float inv = 1.f/std::sqrt(dot(value,value.data())/float(N)+1.e-4f);
    for (auto& element : value) element *= inv;
}

struct Moments {
    uint32_t n{};
    double x{}, y{}, xx{}, yy{}, xy{};
    void observe(float pre, float post) {
        ++n;
        x+=pre; y+=post;
        xx+=pre*pre; yy+=post*post; xy+=pre*post;
    }
    float correlation() const {
        if (n<5) return 0.f;
        const auto norm=(xx-x*x/n)*(yy-y*y/n);
        return norm>1.e-18 ? float((xy-x*y/n)/std::sqrt(norm)) : 0.f;
    }
};
struct Growth {
    int tick{}, columns{};
    std::array<int,4> parents{};
    std::array<std::array<int,2>,4> sources{};
    std::array<Vec<2>,4> weight{};
    std::array<int,4> wiring_tick{};
};
struct Result {
    Vec<Y> output{};
    uint32_t active{};
};

class Runtime {
public:
    explicit Runtime(const std::string& path, int initial_columns=16) : columns(initial_columns) {
        std::ifstream file(path,std::ios::binary);
        std::array<char,8> magic{};
        read(file,magic);
        if (std::string(magic.data(),magic.size())!="ARCHSEL1") throw std::runtime_error("invalid checkpoint");
        read(file,kind);
        if (kind>6 || columns<16 || columns>M || (kind>=4 && columns!=16))
            throw std::runtime_error("invalid architecture or column count");
        read(file,skip); read(file,head); read(file,out_bias);
        effective_head=head;
        if (kind<5) {
            read(file,router); read(file,drive); read(file,shift); read(file,leak);
            if (delta()) read(file,read_delta);
            else read(file,read_vector);
            if (delta()) {
                read(file,retention); read(file,plasticity);
                for (auto& a : retention) a=sigmoid(a);
            }
            if (predictive()) {
                read(file,reliability); read(file,pred_rate);
                for (auto& a : pred_rate) a=sigmoid(a);
            }
            for (auto& row : leak) for (auto& a : row) a=sigmoid(a);
        } else if (kind==5) {
            read(file,select); read(file,select_bias); read(file,pole); read(file,conv);
            read(file,direct); read(file,ssm_mix); read(file,ssm_read);
            for (auto& row : pole) for (auto& a : row) a=0.035f+softplus(a);
        } else {
            read(file,embed); read(file,qkv); read(file,relative); read(file,attention_out);
            read(file,ff_up); read(file,ff_down); read(file,tf_read);
        }
        if (file.peek()!=EOF) throw std::runtime_error("unexpected checkpoint data");
        birth.fill(-1);
    }

    uint32_t kind{};
    int columns{}, tick{};
    uint32_t lesion{};
    bool growth_enabled=true, wiring_enabled=true, detect=true;
    std::array<Growth,2> events{};
    int event_count{};
    const Mat<Y,F>& online_weights() const { return online; }

    Result step(const Vec<X>& x) { return run(x,nullptr,false); }
    Result step_and_learn(const Vec<X>& x, const Vec<Y>& target, bool score) {
        return run(x,&target,score);
    }

    void recruit() {
        if (kind>=4 || columns>M-4 || event_count>=int(events.size())) return;
        Growth& event=events[event_count++];
        event.tick=tick;
        event.columns=columns+4;
        event.wiring_tick.fill(-1);
        uint32_t selected=0;
        for (int slot=0;slot<4;++slot) {
            int parent=-1;
            for (int m=0;m<columns;++m) {
                if ((selected & (1u<<m))==0 && (parent<0 || salience[m]>salience[parent])) parent=m;
            }
            selected |= 1u<<parent;
            event.parents[slot]=parent;
            const int destination=columns+slot;
            birth[destination]=tick;
            event.sources[slot].fill(-1);
            edge_source[destination].fill(-1);
        }
        columns+=4;
        last_growth=tick;
        sustained=0;
    }

private:
    Mat<F,X> skip{};
    Mat<Y,F> head{}, online{}, effective_head{};
    Vec<Y> out_bias{};
    Vec<F> eligibility{}, feature{};
    Mat<M,X> router{};
    std::array<Mat<D,X>,M> drive{};
    Mat<M,D> shift{}, leak{}, hidden{};
    std::array<Mat<F,D>,M> read_vector{};
    std::array<Mat<F,24>,M> read_delta{};
    Vec<M> retention{}, plasticity{};
    std::array<Mat<A,A>,M> assoc{};
    Vec<X> reliability{}, pred_rate{}, forecast{};
    Vec<M> previous{}, load{}, salience{};
    std::array<int,M> birth{};
    std::array<std::array<int,2>,M> edge_source{};
    Mat<M,2> edge_weight{};
    std::array<std::array<Moments,M>,M> correlations{};
    std::array<int,M> post_observations{};
    std::array<int,K> winners{};
    int last_growth=-2048, sustained{};
    float slow_error{}, fast_error{};
    Mat<3*H+2*S,X> select{};
    Vec<3*H+2*S> select_bias{};
    Mat<H,S> pole{}, ssm{};
    Mat<H,3> conv{};
    Vec<H> old1{},old2{},direct{};
    Mat<H,H> ssm_mix{};
    Mat<F,H> ssm_read{};
    Mat<Q,X> embed{};
    Mat<3*Q,Q> qkv{};
    Mat<Heads,W> relative{};
    Mat<W,Q> keys{}, values{};
    Mat<Q,Q> attention_out{};
    Mat<R,Q> ff_up{};
    Mat<Q,R> ff_down{};
    Mat<F,Q> tf_read{};
    int cache_position{};

    bool delta() const { return kind==2 || kind==3; }
    bool predictive() const { return kind==1 || kind==3; }

    uint32_t sparse(const Vec<X>& x, Vec<X>& effective) {
        effective=x;
        Vec<X> routing_input=x;
        if (predictive()) {
            for (int i=0;i<X;++i) {
                const float difference=x[i]-forecast[i];
                const float surprise=std::tanh(difference/1.25f);
                const float confidence=sigmoid(reliability[i]-2.8f*std::abs(surprise));
                effective[i]=forecast[i]+confidence*difference;
                forecast[i]+=pred_rate[i]*(confidence*surprise);
                routing_input[i]=effective[i]+0.20f*surprise;
            }
        }

        // Exclude age-zero columns from both routing and its load target.
        int visible=columns;
        while (visible>16 && birth[visible-1]==tick) --visible;
        std::array<float,K> best;
        best.fill(-std::numeric_limits<float>::infinity());
        winners.fill(-1);
        for (int m=0;m<visible;++m) {
            float score=dot(router[m],routing_input.data());
            if (predictive()) {
                score=previous[m]+0.55f*(score-previous[m]);
                previous[m]=score;
            }
            if (kind!=4) score-=1.2f*(load[m]-float(K)/float(visible));
            const int age=tick-birth[m];
            if (birth[m]>=0 && age<192) score+=std::log(float(age)/192.f);
            for(int k=0;k<K;++k) if (score>best[k]) {
                for(int j=K-1;j>k;--j) { best[j]=best[j-1]; winners[j]=winners[j-1]; }
                best[k]=score;
                winners[k]=m;
                break;
            }
        }
        uint32_t active=0;
        Vec<K> alpha{};
        float total=0.f;
        for (int k=0;k<K;++k) {
            active|=1u<<winners[k];
            alpha[k]=std::exp(best[k]-best[0]);
            total+=alpha[k];
        }
        if (kind!=4) for(int m=0;m<visible;++m)
            load[m]+=0.025f*(float((active>>m)&1u)-load[m]);

        Vec<K> coupling{};
        if (kind==3 && wiring_enabled) for (int k=0;k<K;++k) {
            const int m=winners[k];
            if (birth[m]<0) continue;
            for (int edge=0;edge<2;++edge) {
                const int source=edge_source[m][edge];
                if (source>=0) coupling[k]+=edge_weight[m][edge]*hidden[source][0];
            }
        }
        feature.fill(0.f);
        for (int k=0;k<K;++k) {
            const int m=winners[k];
            Vec<D> activation{};
            for (int d=0;d<D;++d) {
                activation[d]=std::tanh(dot(drive[m][d],effective.data())+shift[m][d]+
                                        (d<8 ? coupling[k] : 0.f));
                hidden[m][d]+=(1.f-leak[m][d])*(activation[d]-hidden[m][d]);
            }
            Vec<D> norm=hidden[m];
            rms(norm);
            Vec<F> projected{};
            if (delta()) {
                Vec<A> key{};
                std::copy_n(activation.begin(),A,key.begin());
                const float key_gain=0.82f/std::sqrt(dot(key,key.data())+0.05f);
                for (float& a : key) a*=key_gain;
                const float beta=sigmoid(plasticity[m]+3.0f*activation[A]);
                Vec<24> recall{};
                std::copy_n(norm.begin(),8,recall.begin());
                for (int i=0;i<A;++i) {
                    auto& row=assoc[m][i];
                    recall[i+8]=dot(row,key.data());
                    const float error=beta*(activation[D-A+i]-recall[i+8]);
                    for (int j=0;j<A;++j) row[j]=retention[m]*row[j]+error*key[j];
                }
                for (int j=0;j<F;++j) projected[j]=dot(read_delta[m][j],recall.data());
            } else {
                for (int j=0;j<F;++j) projected[j]=dot(read_vector[m][j],norm.data());
            }
            if ((lesion & (1u<<m))==0) {
                const float gate=alpha[k]/total;
                for (int j=0;j<F;++j) feature[j]+=gate*projected[j];
            }
        }
        return active;
    }

    void selective(const Vec<X>& x) {
        Vec<3*H+2*S> z{};
        for (int i=0;i<int(z.size());++i) z[i]=dot(select[i],x.data())+select_bias[i];
        Vec<H> filtered{};
        for (int i=0;i<H;++i) {
            const Vec<3> history={z[i],old1[i],old2[i]};
            const float u=silu(dot(conv[i],history.data()));
            old2[i]=old1[i];
            old1[i]=z[i];
            const float dt=softplus(z[2*H+i]);
            float value=0.f;
            for (int j=0;j<S;++j) {
                const float arg=-dt*pole[i][j];
                const float delta=std::expm1(arg);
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

    void attention(const Vec<X>& x) {
        Vec<Q> residual{};
        for (int i=0;i<Q;++i) residual[i]=dot(embed[i],x.data());
        auto normalized=residual;
        rms(normalized);
        Vec<Q> query{};
        cache_position=(cache_position+W-1)%W;
        for (int i=0;i<Q;++i) {
            query[i]=dot(qkv[i],normalized.data());
            keys[cache_position][i]=dot(qkv[Q+i],normalized.data());
            values[cache_position][i]=dot(qkv[2*Q+i],normalized.data());
        }
        Vec<Q> attended{};
        constexpr int Depth=Q/Heads;
        for (int head_id=0;head_id<Heads;++head_id) {
            const int start=head_id*Depth;
            Vec<W> scores{};
            float max_score=-std::numeric_limits<float>::infinity();
            for (int t=0;t<W;++t) {
                const auto& key=keys[(cache_position+t)%W];
                float qk=0.f;
                for (int i=start;i<start+Depth;++i) qk+=query[i]*key[i];
                scores[t]=qk/std::sqrt(float(Depth))+relative[head_id][t];
                max_score=std::max(max_score,scores[t]);
            }
            float norm=0.f;
            for (auto& value:scores) { value=std::exp(value-max_score); norm+=value; }
            for (int t=0;t<W;++t) {
                const auto& value=values[(cache_position+t)%W];
                const float alpha=scores[t]/norm;
                for(int i=start;i<start+Depth;++i) attended[i]+=alpha*value[i];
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

    void observe_wiring() {
        for (int destination:winners) {
            if (birth[destination]<0) continue;
            const int group=(destination-16)/4;
            const int slot=(destination-16)%4;
            Growth& event=events[group];
            if (event.wiring_tick[slot]>=0) continue;
            const int prior=16+4*group;
            ++post_observations[destination];
            for (int source:winners) if (source<prior)
                correlations[source][destination].observe(hidden[source][0],hidden[destination][0]);
            if (post_observations[destination]<20) continue;

            auto& source=event.sources[slot];
            auto& weight=event.weight[slot];
            for (int j=0;j<2;++j) {
                int best_source=-1;
                float best=0.f;
                for (int m=0;m<prior;++m) if (j==0 || m!=source[0]) {
                    const float corr=correlations[m][destination].correlation();
                    if (std::abs(corr)>std::abs(best)) {
                        best_source=m;
                        best=corr;
                    }
                }
                if (best_source<0) break;
                source[j]=best_source;
                weight[j]=0.24f*best;
            }
            if (source[0]<0 || source[1]<0) {
                source.fill(-1);
                weight.fill(0.f);
                continue;
            }
            event.wiring_tick[slot]=tick+1;
            edge_source[destination]=source;
            edge_weight[destination]=weight;
        }
    }
    void learn(const Result& result, const Vec<Y>& target, bool score) {
        Vec<Y> error{};
        if (score) {
            const float maximum=*std::max_element(result.output.begin(),result.output.begin()+16);
            float total=0.f;
            for (int i=0;i<16;++i) { error[i]=std::exp(result.output[i]-maximum); total+=error[i]; }
            for (int i=0;i<16;++i) error[i]=target[i]-error[i]/total;
        }
        for (int i=16;i<18;++i) error[i]=std::clamp(target[i]-result.output[i],-1.f,1.f);
        if (score) error[18]=target[18]-sigmoid(result.output[18]);
        for (int j=0;j<F;++j) eligibility[j]+=0.80f*(feature[j]-eligibility[j]);
        const float inv=1.f/(0.8f+dot(eligibility,eligibility.data()));
        for (int i=0;i<Y;++i) {
            const float rate=i<16 ? 0.075f : (i<18 ? 0.14f : 0.045f);
            const float update=rate*error[i]*inv;
            for (int j=0;j<F;++j) {
                online[i][j]=0.9999f*online[i][j]+update*eligibility[j];
                effective_head[i][j]=head[i][j]+online[i][j];
            }
        }
        if (kind==3 && wiring_enabled && event_count>0) observe_wiring();
        if (kind>=4 || !growth_enabled || columns>=M) return;
        const float magnitude=0.5f*(std::abs(error[16])+std::abs(error[17]));
        for (const int m : winners) salience[m]+=0.04f*(magnitude-salience[m]);
        if (tick==0) slow_error=fast_error=magnitude;
        else {
            fast_error+=0.015f*(magnitude-fast_error);
            slow_error+=0.0006f*(magnitude-slow_error);
        }
        if (!detect || tick<1100 || tick-last_growth<2304) return;
        if (fast_error>1.28f*slow_error+0.012f) ++sustained;
        else sustained=0;
        if (sustained>=96) {
            // The current prediction and learner update already happened.
            ++tick;
            recruit();
            --tick;
        }
    }

    Result run(const Vec<X>& x, const Vec<Y>* target, bool score) {
        Result result;
        Vec<X> effective=x;
        if (kind<5) result.active=sparse(x,effective);
        else if (kind==5) selective(x);
        else attention(x);
        for (int j=0;j<F;++j) feature[j]+=dot(skip[j],effective.data());
        for (int i=0;i<Y;++i) {
            result.output[i]=dot(effective_head[i],feature.data())+out_bias[i];
        }
        if (target) learn(result,*target,score);
        ++tick;
        return result;
    }
};
} // namespace arch_select

