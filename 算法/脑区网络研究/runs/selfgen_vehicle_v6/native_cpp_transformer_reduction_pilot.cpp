// Offline ARM64 FP32 model-step benchmark. Shared servo and simulator are external.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type"
#define main selfgen_vehicle_shared_benchmark_entry
#include "selfgen_vehicle_bench.cpp"
#undef main
#pragma GCC diagnostic pop

namespace {
// Match the bias-first FP32 FMA order of the Torch batch-one readout.
// Store weights by input feature so independent output lanes can run in parallel.
struct OrderedHead {
    std::size_t rows;
    std::array<float,8> bias{};
    Floats weights;

    OrderedHead(const ModelFile& model,const std::string& key)
        : rows(model.at(key+".bias").values.size()) {
        if (rows==0 || rows>bias.size()) throw std::invalid_argument("invalid readout size");
        const auto& b=model.at(key+".bias").values;
        const auto& w=model.at(key+".weight").values;
        std::copy(b.begin(),b.end(),bias.begin());
        const auto cols=w.size()/rows;
        weights.resize(cols*8);
        for (std::size_t i=0;i<cols;++i)
            for (std::size_t j=0;j<rows;++j)
                weights[i*8+j]=w[j*cols+i];
    }

    void operator()(View x,Mut output) const {
        std::array<float,8> sums=bias;
#ifdef __aarch64__
        auto low=vld1q_f32(bias.data());
        if (rows>4) {
            auto high=vld1q_f32(bias.data()+4);
            for (std::size_t i=0;i<x.size();++i) {
                low=vfmaq_n_f32(low,vld1q_f32(weights.data()+8*i),x[i]);
                high=vfmaq_n_f32(high,vld1q_f32(weights.data()+8*i+4),x[i]);
            }
            vst1q_f32(sums.data()+4,high);
        } else {
            for (std::size_t i=0;i<x.size();++i)
                low=vfmaq_n_f32(low,vld1q_f32(weights.data()+8*i),x[i]);
        }
        vst1q_f32(sums.data(),low);
#else
        for (std::size_t i=0;i<x.size();++i)
            for (std::size_t j=0;j<rows;++j)
                sums[j]=std::fma(weights[i*8+j],x[i],sums[j]);
#endif
        std::copy_n(sums.begin(),rows,output.begin());
    }
};

struct ReflexStep {
    static constexpr int M = 16, H = 80, K = 3, S = 12, D = 50, F = 32, P = 8;
    Linear content, novelty_layer, visual_gate;
    OrderedHead goal, aux;
    Linear motor, predict;
    Linear fast_input, fast_rec, fast_motor, kin_in, kin_out, adapter;
    OrderedHead order_goal, order_aux;
    View inputs, bias, ema, old_proto, new_proto, reserve_mask;
    float kin_mean, kin_std, kin_floor, kin_ready, proto_ready;
    std::array<float, M*3> context_projection{};
    std::array<std::vector<std::pair<int, float>>, M * H> local_edges;
    std::array<std::vector<std::pair<int, float>>, M> long_edges;
    std::array<float, M * H> h{}, normalized{};
    std::array<float, D> prediction{};
    std::array<float, M> route{};
    std::array<float, F> fast{};
    std::array<float, 3> kin{};
    Floats goal_out, aux_out;
    std::array<float, 2> residual{};
    float context = 0.f, gate = 0.f;
    int tick = 0;
    bool readout_ready = false;

    explicit ReflexStep(const ModelFile& m)
        : content(m,"content"), novelty_layer(m,"novelty"), visual_gate(m,"visual_gate"),
          goal(m,"goal"), aux(m,"aux"), motor(m,"motor"), predict(m,"predict"),
          fast_input(m,"fast_input"), fast_rec(m,"fast_rec"), fast_motor(m,"fast_motor"),
          kin_in(m,"kin_in"), kin_out(m,"kin_out"), adapter(m,"adapter"),
          order_goal(m,"order_goal"), order_aux(m,"order_aux"),
          inputs(m.at("inputs").values), bias(m.at("bias").values), ema(m.at("ema").values),
          old_proto(m.at("old_proto").values), new_proto(m.at("new_proto").values),
          reserve_mask(m.at("reserve_mask").values),
          kin_mean(m.at("kin_mean").values[0]), kin_std(m.at("kin_std").values[0]),
          kin_floor(m.at("kin_floor").values[0]), kin_ready(m.at("kin_ready").values[0]),
          proto_ready(m.at("proto_ready").values[0]),
          goal_out(goal.rows), aux_out(aux.rows) {
        for (int col=0;col<M;++col)
            for (int i=0;i<3;++i) {
                float value=0.f;
                for (int sector=0;sector<6;++sector) value+=content.w[col*D+sector*4+i];
                context_projection[col*3+i]=value*std::sqrt(6.f)/6.f;
            }
        const auto pack = [&](const std::string& key, auto& target, int stride) {
            const auto& w = m.at(key).values;
            const auto& mask = m.at(key+"_mask").values;
            for (std::size_t row=0;row<target.size();++row)
                for (int col=0;col<stride;++col)
                    if (mask[row*stride+col] != 0.f)
                        target[row].emplace_back(col,w[row*stride+col]);
        };
        pack("local",local_edges,H);
        pack("long",long_edges,M);
    }

    void reset() {
        h.fill(0); normalized.fill(0); prediction.fill(0); fast.fill(0); kin.fill(0);
        tick=0; context=0; gate=0; readout_ready=false;
    }

    [[gnu::optimize("fp-contract=off")]] void step(View frame) {
        const auto x = frame.first(D);
        const float available = std::min(1.f,dot(x.data(),x.data(),24));
        if (proto_ready != 0.f && context == 0.f && available > .2f && tick < 22) {
            for (int sector=0;sector<6 && context==0.f;++sector) {
                if (x[sector*4+3]<=0.f) continue;
                std::array<float,M> embed{};
                for (int m=0;m<M;++m)
                    embed[m]=dot(x.data()+sector*4,context_projection.data()+m*3,3);
                const auto nearest = [&](View bank) {
                    float result = std::numeric_limits<float>::infinity();
                    for (int p=0;p<P;++p) {
                        float error=0.f;
                        for (int m=0;m<M;++m) {
                            const float d=embed[m]-bank[p*M+m];
                            error+=d*d;
                        }
                        result=std::min(result,error/M);
                    }
                    return result;
                };
                if (1.35f*nearest(new_proto)+.000015f < nearest(old_proto)) context=1.f;
            }
        }
        std::array<float,D> err{};
        std::array<float,M> scores{}, surprise{}, visual{};
        std::array<int,M> ids{};
        std::array<bool,M> have_norm{};
        for (int i=0;i<D;++i) err[i]=std::abs(x[i]-prediction[i]);
        content(x,scores);
        novelty_layer(err,surprise);
        if (available>0) visual_gate(x.first(24),visual);
        for (int m=0;m<M;++m) {
            scores[m]+=.30f*surprise[m]-1.3f*(ema[m]-float(K)/M);
            ids[m]=m;
        }
        std::partial_sort(ids.begin(),ids.begin()+K,ids.end(),[&](int l,int r) {
            return scores[l]>scores[r] || (scores[l]==scores[r] && l<r);
        });
        if (context>0.f && available>.2f) {
            int winner=-1;
            for (int m=0;m<M;++m)
                if (reserve_mask[m]>0.f && m!=ids[0] && m!=ids[1] &&
                    (winner<0 || scores[m]>scores[winner])) winner=m;
            ids[K-1]=winner;
        }
        // PyTorch pools in module order.
        std::sort(ids.begin(),ids.begin()+K);
        const auto normalized_module = [&](int m) {
            if (!have_norm[m]) {
                rms(View(h).subspan(m*H,H),Mut(normalized).subspan(m*H,H),.12f);
                have_norm[m]=true;
            }
        };
        for (int i=0;i<K;++i) {
            normalized_module(ids[i]);
            for (const auto& [source,w]:long_edges[ids[i]]) normalized_module(source);
        }
        std::array<float,H> pool{};
        route.fill(0.f);
        for (int i=0;i<K;++i) {
            const int m=ids[i], start=m*H;
            route[m]=1.f;
            const float write=available>0 ? available*sigmoid(visual[m]) : 0.f;
            std::array<float,H> message{};
            for (const auto& [source,w]:long_edges[m])
                for (int j=0;j<H;++j) message[j]+=w*normalized[source*H+j];
            for (int j=0;j<H;++j) {
                if (j>=S || write>0) {
                    float recurrent=0.f;
                    for (const auto& [source,w]:local_edges[start+j])
                        recurrent+=w*normalized[start+source];
                    const float sensory=dot(x.data(),inputs.data()+(start+j)*D,D);
                    const float proposal=std::tanh(sensory+recurrent+message[j]+bias[start+j]);
                    h[start+j]+=j<S ? write*proposal : .36f*(proposal-h[start+j]);
                }
                pool[j]+=h[start+j];
            }
        }
        for (auto& v:pool) v/=K;
        // Slow memory can change only on a visual frame. Reuse its exact readout during blackout.
        if (!readout_ready || available>0.f) {
            readout_ready=true;
            std::array<float,M*S> memory{};
            for (int m=0;m<M;++m) std::copy_n(h.begin()+m*H,S,memory.begin()+m*S);
            goal(memory,goal_out);
            aux(memory,aux_out);
            if (context>0.f) {
                std::array<float,8> novelty_goal{};
                std::array<float,3> novelty_aux{};
                order_goal(memory,Mut(novelty_goal).first(goal_out.size()));
                order_aux(memory,Mut(novelty_aux).first(aux_out.size()));
                for (std::size_t j=0;j<goal_out.size();++j) goal_out[j]=(1.f-.90f*context)*goal_out[j]+novelty_goal[j];
                for (std::size_t j=0;j<aux_out.size();++j) aux_out[j]=(1.f-.90f*context)*aux_out[j]+novelty_aux[j];
            }
        }
        const auto proprio=x.subspan(24,26);
        std::array<float,3*F> drive{},rec{};
        fast_input(proprio,drive);
        fast_rec(fast,rec);
        for (int j=0;j<F;++j) {
            const float reset=sigmoid(drive[j]+rec[j]);
            const float update=sigmoid(drive[F+j]+rec[F+j]);
            const float candidate=std::tanh(drive[2*F+j]+reset*rec[2*F+j]);
            const float delta=fast[j]-candidate;
            fast[j]=update<.5f ? std::fma(update,delta,candidate)
                                : std::fma(update-1.f,delta,fast[j]);
        }
        std::array<float,2> fast_action{};
        motor(pool,residual);
        fast_motor(fast,fast_action);
        for (int j=0;j<2;++j) residual[j]=std::tanh(residual[j]+fast_action[j]);
        gate=0.f;
        if (tick>0 && kin_ready>0.f) {
            const float e0=x[40]-kin[0], e1=x[41]-kin[1], e2=x[43]-kin[2];
            const float error=std::sqrt(e0*e0+e1*e1+e2*e2+1e-12f);
            const float z=(error-kin_mean)/std::max(kin_std,1e-5f);
            gate=std::clamp((z-kin_floor)/3.f,0.f,1.f);
            gate*=gate;
            if (gate>0.f) {
                std::array<float,26+F> features{};
                std::array<float,2> correction{};
                std::copy(proprio.begin(),proprio.end(),features.begin());
                std::copy(fast.begin(),fast.end(),features.begin()+26);
                adapter(features,correction);
                for (int j=0;j<2;++j) residual[j]+=7.5f*gate*std::tanh(correction[j]);
            }
        }
        predict(pool,prediction);
        std::array<float,12> kin_input{};
        std::copy_n(x.begin()+40,10,kin_input.begin());
        kin_input[10]=frame[50]; kin_input[11]=frame[51];
        std::array<float,F> middle{};
        kin_in(kin_input,middle);
        for (auto& q:middle) q=std::tanh(q);
        kin_out(middle,kin);
        ++tick;
    }

    void dump(std::ostream& out) const {
        write(out,goal_out); write(out,residual); write(out,aux_out); write(out,prediction);
        write(out,route); write(out,h); write(out,fast); write(out,kin);
        const std::array<float,2> gates{gate,context};
        write(out,gates);
    }
};


struct MambaStep {
    static constexpr int width = 128, inner = 192, dims = 50, states = 8, rank = 12;
    Linear input, delta_visual, drive_visual;
    OrderedHead goal;
    Linear motor;
    OrderedHead aux;
    Linear predict;
    MambaBlock block;
    Floats h, normalized, dt_slow, drive_slow, slow, prediction, goal_out, motor_out, aux_out;

    explicit MambaStep(const ModelFile& model)
        : input(model, "input"), delta_visual(model, "delta_visual"),
          drive_visual(model, "drive_visual"), goal(model, "goal"),
          motor(model, "motor"), aux(model, "aux"), predict(model, "predict"),
          block(model, "block.", width), h(width), normalized(width), dt_slow(inner), drive_slow(inner * 2),
          slow(inner * 2), prediction(dims), goal_out(goal.rows), motor_out(2), aux_out(aux.rows) {}

    void reset() { block.reset(); }

    [[gnu::optimize("fp-contract=off")]] void step(View x) {
        input(x, h);
        rms(h, normalized);
        auto& b = block;
        b.in_proj(normalized, b.projected);
        std::copy_n(b.projected.begin(), inner, b.conv.begin() + b.pos * inner);
        b.pos = (b.pos + 1) % b.kernel;
        for (int i = 0; i < inner; ++i) {
            float mixed = b.conv_bias[i];
            for (int j = 0; j < b.kernel; ++j) {
                mixed += b.conv_weight[i * b.kernel + j] * b.conv[((b.pos + j) % b.kernel) * inner + i];
            }
            b.mixed[i] = silu(mixed);
        }
        b.x_proj(b.mixed, b.select);
        b.dt_proj(View(b.select).first(rank), b.dt);
        const float visual = std::min(1.f, dot(x.data(), x.data(), 24));
        if (visual > 0.f) {
            // Both visual affines feed the persistent slow SSM bank.
            for (std::size_t j=0;j<dt_slow.size();++j) {
                float acc=delta_visual.b[j];
                for (std::size_t k=0;k<24;++k)
                    acc=std::fma(delta_visual.w[j*24+k],x[k],acc);
                dt_slow[j]=acc;
            }
            drive_visual(x.first(24),drive_slow);
        }
        for (int i = 0; i < inner; ++i) {
            const float dt = std::clamp(std::log1p(std::exp(std::min(b.dt[i], 20.f))), 1e-4f, 1.f);
            const float dt_memory = visual > 0.f ? .000012f + .14f * visual * sigmoid(dt_slow[i]) : .000012f;
            float scan = 0.f;
            for (int j = 0; j < states; ++j) {
                const int k = i * states + j;
                const float log_decay = (j < 2 ? dt_memory : dt) * b.rates[k];
                const float integral = std::expm1(log_decay);
                const float decay = std::exp(log_decay);
                const float drive = b.select[rank + j] * b.mixed[i]
                    + (visual > 0.f && j < 2 ? drive_slow[2 * i + j] : 0.f);
                // PyTorch updates the carried state with separate FP32 multiply/add kernels.
                const float carry = decay * b.ssm[k];
                b.ssm[k] = carry + (integral / b.rates[k]) * drive;
                scan += b.ssm[k] * b.select[rank + states + j];
            }
            b.y[i] = (scan + b.skip[i] * b.mixed[i]) * silu(b.projected[inner + i]);
            slow[2 * i] = b.ssm[i * states];
            slow[2 * i + 1] = b.ssm[i * states + 1];
        }
        b.out_proj(b.y, b.delta);
        for (int i = 0; i < width; ++i) {
            h[i] += b.delta[i];
        }
        rms(h, normalized);
        goal(slow,goal_out);
        aux(slow,aux_out);
        motor(normalized, motor_out);
        for (auto& item : motor_out) {
            item = std::tanh(item);
        }
        predict(normalized, prediction);
    }

    void dump(std::ostream& out) const {
        for (const auto* item : {&goal_out, &motor_out, &aux_out, &prediction, &block.ssm}) {
            write(out, *item);
        }
        block.dump_conv(out);
    }
};

struct TransformerStep : Transformer {
    OrderedHead goal,aux;
    TransformerStep(const ModelFile& model,int dims)
        : Transformer(model,dims),goal(model,"embedding"),aux(model,"risk") {}

    static void step_block(TransformerBlock& b,Mut x,int position) {
        rms(x,b.norm);
        b.qkv(b.norm,b.projection);
        const int slot=position%b.context;
        const int length=std::min(position+1,b.context);
        const float scale=1.f/std::sqrt(float(b.size));
        for (int head=0;head<b.heads;++head) {
            const int offset=head*b.context*b.size;
            auto* keys=b.keys.data()+offset;
            auto* values=b.values.data()+offset;
            const float* query=b.projection.data()+head*b.size;
            std::copy_n(query+b.width,b.size,keys+slot*b.size);
            std::copy_n(query+2*b.width,b.size,values+slot*b.size);
            for (int t=0;t<length;++t) b.scores[t]=dot(query,keys+t*b.size,b.size)*scale;
            const float maximum=*std::max_element(b.scores.begin(),b.scores.begin()+length);
            std::array<float,4> totals{};
            for (int t=0;t<length;++t) {
                const float value=std::exp(b.scores[t]-maximum);
                b.scores[t]=value;
                totals[t%4]+=value;
            }
            const float inverse=1.f/((totals[0]+totals[1])+(totals[2]+totals[3]));
            std::array<float,4*24> sums{};
            for (int t=0;t<length;++t) {
                float* sum=sums.data()+(t%4)*b.size;
                const auto* v=values+t*b.size;
                const auto probability=b.scores[t]*inverse;
                for (int i=0;i<b.size;++i) sum[i]+=probability*v[i];
            }
            for (int i=0;i<b.size;++i)
                b.result[head*b.size+i]=(sums[i]+sums[b.size+i])+
                                         (sums[2*b.size+i]+sums[3*b.size+i]);
        }
        b.proj(b.result,b.delta);
        for (int i=0;i<b.width;++i) x[i]+=b.delta[i];
        rms(x,b.norm);
        b.ff_in(b.norm,b.ff);
        for (float& value:b.ff)
            value*=.5f*(1.f+std::erf(value*0.7071067811865475f));
        b.ff_out(b.ff,b.delta);
        for (int i=0;i<b.width;++i) x[i]+=b.delta[i];
    }

    void step(View obs) {
        input(obs,h);
        for (std::size_t i=0;i<freq.size();++i) {
            const float angle=position*freq[i];
            h[i]+=std::sin(angle);
            h[i+freq.size()]+=std::cos(angle);
        }
        for (auto& block:blocks) step_block(block,h,position);
        ++position;
        rms(h,norm);
        goal(norm,heads.embedding);
        aux(norm,heads.risk);
        heads.action_linear(norm,heads.action);
        for (auto& action:heads.action) action=std::tanh(action);
        heads.predict_linear(norm,heads.pred);
    }
};
} // namespace

int main(int argc, char** argv) {
    if (argc != 8) {
        std::cerr << "Usage: MODEL WEIGHTS STEPS WARMUPS REPEATS PARITY TRACE\n";
        return EXIT_FAILURE;
    }
    try {
        const std::string kind = argv[1];
        const ModelFile weights(argv[2]), trace(argv[7]);
        const auto& obs = trace.at("observations");
        const auto bench = [&](auto model) {
            run(model, obs, std::stoi(argv[3]), std::stoi(argv[4]), std::stoi(argv[5]), argv[6]);
        };
        if (kind == "reflex" && obs.shape.at(1)==52) bench(ReflexStep(weights));
        else if (kind == "mamba" && obs.shape.at(1)==50) bench(MambaStep(weights));
        else if (kind == "transformer" && obs.shape.at(1)==50) bench(TransformerStep(weights,50));
        else throw std::invalid_argument("invalid model kind or observation dimensions");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return EXIT_FAILURE;
    }
}
