import sys, numpy as np, glob
sys.path.insert(0,'/home/zws/program/ai infra/.toolchain/llama.cpp/gguf-py')
from gguf import GGUFReader
import gguf.quants as gq
base='/media/zws/339A47C7422DA726/model/deepseek v4.1 flash 1017'
T={}
for p in glob.glob(base+'/*.gguf'):
    if 'Engram' in p: continue
    r=GGUFReader(p)
    for t in r.tensors: T[t.name]=(r,t)
def W(name):
    r,t=T[name]; return np.asarray(gq.dequantize(t.data,t.tensor_type),dtype=np.float32)
def WE(name,e):
    r,t=T[name]; return np.asarray(gq.dequantize(t.data[e],t.tensor_type),dtype=np.float32)
def rms(x,w,eps=1e-6):
    return x/np.sqrt(np.mean(x*x)+eps)*w
def hc_mix(streams,layer,kind):
    hc=4; flat=np.concatenate(streams)
    flat=flat/np.sqrt(np.mean(flat*flat)+1e-6)
    p=f'blk.{layer}.'
    mixes=W(p+kind+'_fn.weight')@flat
    base=W(p+kind+'_base.weight'); scale=W(p+kind+'_scale.weight')
    pre=1/(1+np.exp(-(mixes[:hc]*scale[0]+base[:hc])))+1e-6
    post=2/(1+np.exp(-(mixes[hc:2*hc]*scale[1]+base[hc:2*hc])))
    comb=np.empty((hc,hc),dtype=np.float32)
    for dst in range(hc):
        for src in range(hc):
            comb[dst,src]=mixes[2*hc+dst+src*hc]*scale[2]+base[2*hc+dst+src*hc]
    for src in range(hc):
        v=comb[:,src]; v=np.exp(v-v.max()); comb[:,src]=v/v.sum()+1e-6
    eps=1e-6
    comb=comb/(comb.sum(axis=0,keepdims=True)+eps)
    for _ in range(1,20):
        comb=comb/(comb.sum(axis=1,keepdims=True)+eps)
        comb=comb/(comb.sum(axis=0,keepdims=True)+eps)
    return pre,post,comb
def hc_pre(streams,pre):
    return sum(pre[s]*streams[s] for s in range(4))
def hc_post(x,residual,post,comb):
    out=[]
    for dst in range(4):
        v=post[dst]*x
        for src in range(4): v=v+comb[dst,src]*residual[src]
        out.append(v)
    return out
def rope_neox(x,offset,dim,pos,base=10000.0):
    for i in range(dim//2):
        theta=pos/(base**(2.0*i/dim))
        c=np.cos(theta); s=np.sin(theta)
        a=x[offset+i].copy(); b=x[offset+i+dim//2].copy()
        x[offset+i]=a*c-b*s
        x[offset+i+dim//2]=a*s+b*c
def rope_back(x,offset,dim,pos,base=10000.0):
    for i in range(dim//2):
        theta=pos/(base**(2.0*i/dim))
        c=np.cos(theta); s=np.sin(theta)
        a=x[offset+i].copy(); b=x[offset+i+dim//2].copy()
        x[offset+i]=a*c+b*s
        x[offset+i+dim//2]=-a*s+b*c
def attn0(x,pos,state):
    p='blk.0.'
    qa=rms(W(p+'attn_q_a.weight')@x,W(p+'attn_q_a_norm.weight'))
    q=(W(p+'attn_q_b.weight')@qa).reshape(64,512)
    kv=rms(W(p+'attn_kv.weight')@x,W(p+'attn_kv_a_norm.weight'))
    for h in range(64): rope_neox(q[h],448,64,pos)
    rope_neox(kv,448,64,pos)
    state['keys'].append(kv.copy())
    sinks=W(p+'attn_sinks.weight')
    attn=np.zeros((64,512),dtype=np.float32)
    scale=1/np.sqrt(512.0)
    for h in range(64):
        scores=np.array([np.dot(q[h],k)*scale for k in state['keys']],dtype=np.float64)
        mx=max(float(sinks[h]),float(scores.max()))
        den=np.exp(float(sinks[h])-mx)+np.exp(scores-mx).sum()
        acc=np.zeros(512,dtype=np.float64)
        for j,k in enumerate(state['keys']):
            acc+=np.exp(scores[j]-mx)*k
        attn[h]=(acc/den).astype(np.float32)
        rope_back(attn[h],448,64,pos)
    wa=W(p+'attn_output_a.weight'); wb=W(p+'attn_output_b.weight')
    oa=np.concatenate([wa[g]@attn.reshape(-1)[g*4096:(g+1)*4096] for g in range(8)])
    return wb@oa
def moe0(x):
    p='blk.0.'
    logits=W(p+'ffn_gate_inp.weight')@x
    bias=W(p+'exp_probs_b.bias')
    probs=np.sqrt(np.log1p(np.exp(np.minimum(logits,20)))+np.maximum(logits-20,0))
    sel=np.argsort(-(probs+bias))[:6]
    wsum=probs[sel].sum()+1e-20
    acc=np.zeros(5120,dtype=np.float32)
    for e in sel:
        g=WE(p+'ffn_gate_exps.weight',e)@x
        u=WE(p+'ffn_up_exps.weight',e)@x
        h=g/(1+np.exp(-g))*u
        d=WE(p+'ffn_down_exps.weight',e)@h
        acc+=probs[e]/wsum*1.5*d
    g=W(p+'ffn_gate_shexp.weight')@x
    u=W(p+'ffn_up_shexp.weight')@x
    h=g/(1+np.exp(-g))*u
    acc+=W(p+'ffn_down_shexp.weight')@h
    return acc
emb=W('token_embd.weight')
state={'keys':[]}
for pos,tok in enumerate([13,438]):
    streams=[emb[tok].copy() for _ in range(4)]
    pre,post,comb=hc_mix(streams,0,'hc_attn')
    cur=streams[0].copy()
    cur=rms(cur,W('blk.0.attn_norm.weight'))
    a=attn0(cur,pos,state)
    streams=hc_post(a,streams,post,comb)
    fpre,fpost,fcomb=hc_mix(streams,0,'hc_ffn')
    ff=hc_pre(streams,fpre)
    ff=rms(ff,W('blk.0.ffn_norm.weight'))
    m=moe0(ff)
    streams=hc_post(m,streams,fpost,fcomb)
    for i,s in enumerate(streams):
        print(f'pos={pos} stream{i} norm={np.linalg.norm(s):.9f} first={s[0]:.9f}')
