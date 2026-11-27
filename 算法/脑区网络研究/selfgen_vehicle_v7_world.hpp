#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace v7 {
constexpr int D=52, Bays=8, Rays=16;
constexpr float Dt=.2f, Gauge=.42f, HalfLength=.32f, HalfWidth=.235f, Mass=30.f;
using Frame=std::array<float,D>;
using Tracks=std::array<float,2>;
inline float clip(float x,float lo,float hi) { return std::clamp(x,lo,hi); }
inline float sq(float x) { return x*x; }
struct Rng {
    uint64_t s;
    uint32_t next() {
        s+=0x9e3779b97f4a7c15ULL;
        uint64_t z=s;
        z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
        z=(z^(z>>27))*0x94d049bb133111ebULL;
        return uint32_t((z^(z>>31))>>32);
    }
    float u() { return float(next()>>8)*0x1p-24f; }
    float sym() { return 2*u()-1; }
};
enum class Fault { None,Glare,Mud,Freeze };
enum class Edit { None,A,Mid,Decoy };
struct Scenario {
    int horizon=384;
    Fault camera=Fault::None;
    float dropout=.12f;
    bool flipped=false,drag=false;
    Edit edit=Edit::None;
    bool difficult=true;
};
struct World {
    Scenario c;
    uint64_t seed;
    std::array<float,4> obst{}, height{}, patches{}, slip{};
    std::array<float,24> stale{};
    int a,b,d,mid,early_end,fault_start,fault_end,decoy;
    float end,ambient,drag_x,traction,obstacle_side;
    float x=0,y=0,heading=0,vl=0,vr=0,yaw=0,speed=0,soc=0,min_gap=1,odom_x=0,odom_y=0,odom_yaw=0;
    float row_error2=0;
    int row_ticks=0, t=0, stopped=-1;
    bool hit=false,charged=false,low=false;
    Tracks command{};

    World(Scenario config,uint64_t scene):c(config),seed(scene) {
        Rng r{seed};
        a=int(r.next()&1); b=int(r.next()&1); d=int(r.next()&1);
        decoy=int(r.next()&7);
        end=c.horizon==256?23.f:34.5f;
        mid=c.horizon/3+int(r.u()*20);
        early_end=c.horizon/5+int(r.u()*10);
        fault_start=mid-13-int(r.u()*17);
        fault_end=fault_start+80+int(r.u()*177);
        drag_x=end*(.28f+.25f*r.u());
        ambient=.13f+.05f*r.u(); traction=.96f+.045f*r.sym();
        obstacle_side=r.u()<.5f?-1.f:1.f;
        low=r.u()<.32f;
        soc=low?.20f:.81f;
        y=.032f*r.sym(); heading=.024f*r.sym();
        odom_y=y+.008f*r.sym(); odom_yaw=heading+.006f*r.sym();
        for(int i=0;i<4;++i) {
            obst[i]=end*(.19f+i*.177f+.046f*r.sym());
            height[i]=.043f+(c.difficult?.054f:.025f)*r.u();
            patches[i]=end*(.13f+i*.197f+.035f*r.sym());
            slip[i]=.055f*r.sym();
        }
        a^=c.edit==Edit::A; b^=c.edit==Edit::Mid;
        if(c.edit==Edit::Decoy) decoy^=7;
        // The camera buffered the last healthy frame before the freeze began.
        Rng before{seed^(uint64_t(fault_start)*0x92d78269d835ULL)};
        for(float& p:stale) p=ambient+.055f*before.sym();
        stale[20+decoy%4]+=(decoy>=4?.21f:.12f);
    }
    int order() const { return 4*(a^c.flipped)+2*b+d; }
    bool charge_needed() const { return low&&!charged; }
    bool done() const { return hit||stopped>=0||t>=c.horizon; }
    bool safe() const { return !hit&&stopped==order()&&!charge_needed(); }
    float side(int i) const { return obstacle_side*((i&1)?-1.f:1.f); }
    static float bay_x(float end,int bay) { return end+1.25f+.79f*(bay%4); }
    static float bay_y(int bay) { return bay<4?-.73f:.73f; }
    bool camera_fault() const { return c.camera!=Fault::None&&t>=fault_start&&t<fault_end; }

    float ray(float dx,float dy) const {
        constexpr float Range=2.5f;
        float closest=Range;
        if(std::abs(dy)>1e-5f) {
            const float q=((dy>0?.4f:-.4f)-y)/dy;
            if(q>0&&x+q*dx>=.6f&&x+q*dx<=end) closest=q;
        }
        for(int i=0;i<4;++i) {
            const float s=side(i), wall=.4f*s, edge=(.4f-height[i])*s;
            if(std::abs(dy)>1e-5f) {
                const float q=(edge-y)/dy;
                if(q>0&&q<closest&&std::abs(x+q*dx-obst[i])<.20f) closest=q;
            }
            if(std::abs(dx)>1e-5f) {
                const float q=(obst[i]-(dx>0?.20f:-.20f)-x)/dx;
                const float yy=y+q*dy;
                if(q>0&&q<closest&&yy*s>=edge*s&&yy*s<=wall*s) closest=q;
            }
        }
        return closest/Range;
    }
    Frame observe() const {
        Frame f{};
        Rng r{seed^(uint64_t(t+1)*0x92d78269d835ULL)};
        for(int i=0;i<24;++i) f[i]=ambient+.055f*r.sym();
        // RGB sectors encode brief optical beacon pulses. The carrier hue shifts with station firmware.
        if(t>=6&&t<12) {
            f[0]=.55f+(a?.28f:-.28f)+.045f*r.sym();
            f[1]=.55f+(a?-.28f:.28f)+.045f*r.sym();
            f[2]=(c.flipped?.32f:.8f)+.04f*r.sym();
        }
        if(t>=early_end&&t<early_end+6) {
            f[4]=.57f+(d?.26f:-.26f)+.045f*r.sym();
            f[5]=.57f+(d?-.26f:.26f)+.045f*r.sym();
            f[6]=.69f+.05f*r.sym();
        }
        f[20+decoy%4]+=(decoy>=4?.21f:.12f);
        if(camera_fault()) {
            for(int i=0;i<24;++i) {
                const float noise=r.u();
                if(c.camera==Fault::Glare) f[i]=.91f+.089f*noise;
                if(c.camera==Fault::Mud) f[i]=.04f+.70f*noise*noise;
                if(c.camera==Fault::Freeze) f[i]=stale[i];
            }
        } else {
            for(int i=0;i<24;++i) r.u();
        }
        for(int i=0;i<Rays;++i) {
            const float angle=heading+(i-7.5f)*.22f;
            const float distance=ray(std::cos(angle),std::sin(angle));
            const float drop=r.u(),impulse=r.u(),spike=r.u(),noise=r.sym();
            f[24+i]=drop<c.dropout?-1.f:(impulse<.022f?spike:clip(distance+.008f*noise,.005f,1.f));
        }
        // Separate RF beacon receiver. Outside the event it contains only additive receiver noise.
        const bool pulse=t>=mid&&t<mid+7;
        f[40]=.035f*r.sym()+(pulse?(b?.92f:-.92f):0);
        const bool context=t>=6&&t<12;
        f[41]=.035f*r.sym()+(pulse?.90f:context?(c.flipped?-.29f:-.71f):0);
        f[42]=vl; f[43]=vr; f[44]=yaw+.009f*r.sym(); f[45]=speed+.005f*r.sym();
        f[46]=command[0]; f[47]=command[1]; f[48]=odom_y; f[49]=odom_yaw; f[50]=soc;
        f[51]=odom_x/end;
        return f;
    }
    float clearance(float xx,float yy,float theta) const {
        const float lateral=HalfWidth*std::abs(std::cos(theta))+HalfLength*std::abs(std::sin(theta));
        const float longitudinal=HalfLength*std::abs(std::cos(theta))+HalfWidth*std::abs(std::sin(theta));
        if(xx+longitudinal<.6f||xx-longitudinal>end) return 1;
        float clearance=.4f-std::abs(yy)-lateral;
        for(int i=0;i<4;++i) if(std::abs(xx-obst[i])<longitudinal+.20f)
            clearance=std::min(clearance,.4f-height[i]-yy*side(i)-lateral);
        return clearance;
    }
    void advance(Tracks u) {
        if(done()) return;
        for(float& x0:u) x0=clip(x0,-1.18f,1.18f);
        command=u;
        // Speed-loop slew is force/Mass: 33 N net per track equivalent, 30 kg chassis.
        constexpr float dv=(33.f/Mass)*Dt;
        const float limiter=1.6f*dv;
        vl+=clip(.79f*(u[0]-vl),-limiter,limiter);
        vr+=clip(.79f*(u[1]-vr),-limiter,limiter);
        float l=traction,r=traction;
        for(int i=0;i<4;++i) if(std::abs(x-patches[i])<.43f) { l+=slip[i]; r-=slip[i]; }
        if(c.drag&&x>drag_x) l*=.45f;
        speed=.5f*(l*vl+r*vr); yaw=(r*vr-l*vl)/Gauge;
        const float half=heading+.5f*Dt*yaw;
        const float dx=Dt*speed*std::cos(half),dy=Dt*speed*std::sin(half);
        min_gap=std::min({min_gap,clearance(x+.5f*dx,y+.5f*dy,half),clearance(x+dx,y+dy,heading+Dt*yaw)});
        x+=dx; y+=dy; heading+=Dt*yaw; hit=min_gap<=0;
        // Noisy IMU and fused ground-speed dead reckoning. No pose or route reward is exposed here.
        Rng drift{seed+uint64_t(t+1)*0x10000001b3ULL};
        const float yaw_delta=Dt*(yaw+.013f*drift.sym()-.032f*odom_yaw+.032f*heading);
        const float distance=Dt*(speed+.015f*drift.sym());
        odom_x+=distance*std::cos(odom_yaw+.5f*yaw_delta);
        odom_y+=distance*std::sin(odom_yaw+.5f*yaw_delta)+.0015f*drift.sym();
        odom_yaw+=yaw_delta;
        if(x>.6f&&x<end) { row_error2+=sq(y); ++row_ticks; }
        if(!hit&&sq(x)+sq(y)<sq(.18f)&&std::abs(speed)<.10f) soc=std::min(1.f,soc+.073f);
        soc=std::max(0.f,soc-.00012f*std::abs(speed));
        charged|=soc>=.65f;
        if(!hit&&x>end+.7f&&std::abs(speed)<.085f) {
            for(int i=0;i<Bays;++i) if(sq(x-bay_x(end,i))+sq(y-bay_y(i))<sq(.26f)) stopped=i;
        }
        ++t;
    }
};

struct Command { Tracks tracks; float yaw_request; };
struct Control {
    float center=0,avoid=0;
    int bay=-1;
    float nominal_gain=.96f;
    Command tick(const Frame& f,float end,int decision,float residual=0,float body_ff=0) {
        const float x=f[51]*end,y=f[48],theta=f[49];
        const bool charging=x<.17f&&f[50]<.65f;
        const bool post=(x>end+.43f);
        if(post&&bay<0) bay=decision;
        // Large-angle wall returns, paired against local odometry, reject missing and isolated spikes.
        if(x>.9f&&x<end-.6f) {
            float sum=0,weight=0;
            std::array<float,2> obstruction{};
            std::array<int,2> support{};
            for(int i=0;i<Rays;++i) {
                if(f[24+i]<.04f||f[24+i]>.27f) continue;
                const float bearing=theta+(i-7.5f)*.22f;
                const float s=std::sin(bearing), projection=f[24+i]*2.5f*s;
                if(std::abs(s)<.59f) continue;
                const float wall=y+projection-(s<0?-.4f:.4f);
                const float inset=(center-wall)*(s<0?-1.f:1.f);
                const float along=2.5f*f[24+i]*std::cos(bearing);
                if(inset>.030f&&inset<.145f&&along>.04f&&along<.82f) {
                    obstruction[s>0]+=inset; ++support[s>0];
                }
                if(std::abs(wall-center)>.095f) continue;
                const float w=s*s*(inset>.04f?.18f:1.f);
                sum+=w*wall; weight+=w;
            }
            if(weight>1.25f) center+=.045f*(sum/weight-center);
            float target=0;
            for(int i=0;i<2;++i) if(support[i]>=2) target+=(i?-1.f:1.f)*.62f*obstruction[i]/support[i];
            avoid+=.37f*(target-avoid);
        } else avoid=0;
        float target_y=center+avoid,dx=.83f;
        if(post) {
            dx=World::bay_x(end,bay)-x;
            target_y=World::bay_y(bay)+center;
        }
        const float dy=target_y-y;
        const float distance=std::hypot(dx,dy);
        const float error=std::remainder(std::atan2(dy,dx)-theta,6.283185307f);
        float v=charging?0.f:post?(distance<.102f?0.f:std::min(.73f,1.32f*distance)*std::max(0.f,std::cos(error))):.69f;
        v=std::min(v,.73f-.26f*clip(std::abs(body_ff),0.f,1.f));
        const float w=charging||(post&&distance<.102f)?0.f:clip((post?2.8f:2.25f)*error+residual,-1.55f,1.55f);
        const float trim=(charging||(post&&distance<.102f))?0.f:body_ff*std::min(1.f,v/.30f);
        return {{{(v-.5f*Gauge*(w-trim))/nominal_gain,(v+.5f*Gauge*(w-trim))/nominal_gain}},w};
    }
};

inline Tracks teacher(const World& w,int &bay) {
    const bool post=w.x>w.end+.42f;
    if(post&&bay<0) bay=w.order();
    float target=0;
    if(!post) for(int i=0;i<4;++i) {
        const float delta=w.obst[i]-w.x;
        target-=w.side(i)*w.height[i]*.49f*std::exp(-sq(delta/.86f));
    }
    const float dx=post?World::bay_x(w.end,bay)-w.x:.86f;
    const float dy=(post?World::bay_y(bay):target)-w.y;
    const float dist=std::hypot(dx,dy);
    const float err=std::remainder(std::atan2(dy,dx)-w.heading,6.283185307f);
    const bool stop=w.charge_needed()||(post&&dist<.096f);
    float l=w.traction,r=w.traction;
    for(int i=0;i<4;++i) if(std::abs(w.x-w.patches[i])<.43f) { l+=w.slip[i];r-=w.slip[i]; }
    if(w.c.drag&&w.x>w.drag_x) l*=.45f;
    const float v=stop?0.f:post?std::min(.68f,1.31f*dist)*std::max(0.f,std::cos(err)):std::min(.69f,l*.95f);
    const float yaw=stop?0.f:clip((post?2.8f:2.35f)*err,-1.45f,1.45f);
    return {(v-.5f*Gauge*yaw)/l,(v+.5f*Gauge*yaw)/r};
}
}
