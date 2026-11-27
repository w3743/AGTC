"""Independent NumPy FP32 tick and forward-only plasticity fixtures."""
import numpy as np

from selfgen_vehicle_v7_model import D, H, HEADS, M, P, RESERVE, STATE, TW, WINDOW

F = np.float32


def rm(x):
    return F(1) / np.sqrt(np.mean(x*x, axis=-1,dtype=F)+F(.001))


def gate(x):
    s = F(1)/(F(1)+np.exp(-x))
    q=s*s
    q=q*q
    return q*q


class Reference:
    def __init__(self, path, kind):
        self.kind = kind
        buf = np.frombuffer(path.read_bytes()[12:],dtype="<f4")
        pos = 0

        def get(*shape):
            nonlocal pos
            size = int(np.prod(shape))
            arr = buf[pos:pos+size].reshape(shape)
            pos += size
            return arr

        if kind < 2:
            self.inp=get(H,D); self.scale=get(RESERVE,H); self.bias=get(RESERVE,H)
            self.router=get(RESERVE,D); self.write=get(RESERVE,D); self.wb=get(RESERVE); self.tau=get(RESERVE)
            self.head=get(RESERVE,P,H); self.direct=get(P,H); self.intra=get(M,H); self.inter=get(M,H)
            self.ema=get(M); self.mask=get(2,M,H)
            self.src0=(np.arange(H)*13+5)%H; self.src1=(np.arange(H)*29+11)%H
            self.clones=np.array([*range(M),1,5,9,13,3,7,11,15])
        elif kind == 2:
            self.inp=get(STATE,D); self.write=get(STATE,D); self.wb=get(STATE); self.tau=get(STATE)
            self.mix=get(STATE,STATE); self.head=get(P,STATE); self.direct=get(P,STATE)
        else:
            self.inp=get(TW,D); self.q=get(TW,TW); self.k=get(TW,TW); self.v=get(TW,TW); self.o=get(TW,TW)
            self.ff1=get(2*TW,TW); self.ff2=get(TW,2*TW); self.head=get(P,TW); self.pos=get(WINDOW,TW)
        assert pos == buf.size
        self.weights=np.zeros((3,4,8),dtype=F)
        self.prototype=np.array([[.8,-.71],[0,0],[0,0]],dtype=F)
        self.population=16
        self.rule=False
        self.drag=False
        self.reset()

    def reset(self):
        self.context=0
        self.active=0
        self.tick=0
        self.predict=F(0)
        self.phi=np.zeros(8,dtype=F)
        self.sparse=np.zeros((RESERVE,H),dtype=F)
        self.dense=np.zeros(STATE,dtype=F)
        self.cache=np.zeros((M,P),dtype=F)
        self.keys=np.empty((WINDOW,HEADS,TW//HEADS),dtype=F)
        self.values=np.empty_like(self.keys)

    def core(self,x):
        reserve=np.zeros(4,dtype=F)
        if self.kind<2:
            drive=np.tanh(self.inp@x)
            ranking=self.router[:M]@x-F(1.8)*(self.ema-F(.1875))
            selected=list(np.argsort(-ranking,kind="stable")[:3])
            if self.active and self.population >= 16 + 4*self.active:
                j=16+4*(self.active-1)
                selected[2]=j+np.argmax(self.router[j:j+4]@x)
            for m in selected:
                j=self.clones[m]
                candidate=drive*self.scale[m]+self.bias[m]
                candidate+=self.intra[j]*drive[self.src0]
                candidate+=(self.inter[j]*self.scale[(j-1)%M,self.src1])*drive[self.src1]
                w=(F(1)-self.tau[m])*gate(self.write[m]@x+self.wb[m])
                self.sparse[m]=(F(1)-w)*self.sparse[m]+w*np.tanh(candidate)
                if m>=M:
                    reserve=np.clip(self.sparse[m,:4]*rm(self.sparse[m]),-1,1)
                else:
                    self.cache[m]=(self.head[m]@self.sparse[m])*rm(self.sparse[m])
            raw=self.direct@drive
            raw[:3]=0
            for row in self.cache:
                raw+=row
        elif self.kind==2:
            u=np.tanh(self.inp@x)
            w=(F(1)-self.tau)*gate(self.write@x+self.wb)
            self.dense=(F(1)-w)*self.dense+w*u
            z=self.dense*rm(self.dense)
            raw=self.head@np.tanh(self.mix@z+z)
            raw[3:]+=(self.direct@u)[3:]
        else:
            idx=self.tick%WINDOW
            u=np.tanh(self.inp@x+self.pos[idx])
            self.keys[idx]=(self.k@u).reshape(HEADS,-1)
            self.values[idx]=(self.v@u).reshape(HEADS,-1)
            q=(self.q@u).reshape(HEADS,-1)
            n=min(self.tick+1,WINDOW)
            logits=np.einsum("hi,thi->th",q,self.keys[:n])*F(.25)
            weights=np.exp(logits-logits.max(0))
            weighted=np.einsum("th,thi->hi",weights,self.values[:n])/weights.sum(0)[:,None]
            r=u+self.o@weighted.ravel()
            raw=self.head@(r+self.ff2@np.tanh(self.ff1@r))
        return raw,reserve

    @staticmethod
    def update(w,feature,error,rate):
        gain=F(rate)*np.clip(error,F(-6),F(6))/(F(.13)+feature@feature)
        w[:]=np.clip(w+gain*feature,-12,12)

    def step(self,x,feedback,allow):
        if x[41]<F(-.19) and abs(x[0]-x[1])>F(.31):
            ctx=x[[2,41]]
            distances=np.sum((self.prototype[:2]-ctx)**2,axis=1)
            if allow and not self.rule and distances[0]>F(.17):
                self.rule=True
                self.prototype[1]=ctx
                distances[1]=0
                if self.kind==0:
                    self.population=max(20,self.population)
            self.context=int(self.rule and distances[1]<distances[0])
        error=x[44]-F(.96)*(x[43]-x[42])/F(.42)-np.clip(self.predict,F(-.11),F(.11))
        surprise=self.tick>0 and abs(error)>F(.265) and max(x[42],x[43])>F(.19)
        if allow and surprise and not self.drag:
            self.drag=True
            self.prototype[2]=[abs(error),x[42]]
            if self.kind==0:
                self.population=24
        if self.drag and surprise:
            self.active=2
        elif self.active!=2:
            self.active=self.context
        if allow and self.active==2 and self.tick>0 and abs(self.phi[0])>F(.09):
            w=self.weights[2,3]
            self.update(w,self.phi,error-w@self.phi,.82)
        raw,reserve=self.core(x)
        phi=np.concatenate((np.array([1,*np.tanh(raw[:3]*F(.5))],dtype=F),reserve*F(.12)))
        if self.active==1:
            raw[:3]+=self.weights[1,:3]@phi
            if allow and feedback>=0:
                for bit in range(3):
                    label=5 if feedback&(1<<(2-bit)) else -5
                    self.update(self.weights[1,bit],phi,F(label)-raw[bit],.76)
        self.phi=np.concatenate((np.array([np.clip(x[42],F(-.5),F(1.2)),
            np.clip(x[43]-x[42],F(-1),F(1))*F(.25),x[45]*F(.16),x[49]*F(.10)],dtype=F),reserve*F(.045)))
        self.predict=raw[4]
        trim=np.clip(self.weights[2,3]@self.phi,-2.4,2.4) if self.active==2 else 0
        self.tick+=1
        return np.concatenate((raw,np.array([trim,self.active,self.population],dtype=F),self.weights.ravel()))
