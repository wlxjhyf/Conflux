from pathlib import Path

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def conflux_attn_tile(Q, K, V, Mask, State, heads, g0, sq, sh, sk, sm, start, stop,
                      M: tl.constexpr, N: tl.constexpr):
    row = tl.program_id(0)*M + tl.arange(0, M)
    group = g0 + tl.program_id(1)
    iq = row // 8
    h = group*8 + row % 8
    d = tl.arange(0, 128)
    query = tl.load(Q + iq[:, None]*sq + h[:, None]*sh + d[None, :])
    qh = query.to(tl.float16)
    ql = (query-qh.to(tl.float32)).to(tl.float16)
    acc = tl.full((M, 128), 0, tl.float32)
    mx = tl.full((M,), -float('inf'), tl.float32)
    total = tl.full((M,), 0, tl.float32)
    for i in range(start, stop, N):
        t = i + tl.arange(0, N)
        key = tl.load(K + t[:,None]*sk + group*128 + d[None,:])
        scores = tl.dot(qh, tl.trans(key)) + tl.dot(ql, tl.trans(key))
        mask = tl.load(Mask + iq[:,None]*sm + t[None,:]).to(tl.float32)
        scores = scores * 0.08838834764831845 + mask
        new = tl.maximum(mx, tl.max(scores, 1))
        base = tl.where(new == -float('inf'), 0.0, new)
        weights = tl.exp2((scores-base[:, None])*1.4426950408889634)
        alpha = tl.exp2((mx-base)*1.4426950408889634)
        total = total*alpha + tl.sum(weights, 1)
        ph = weights.to(tl.float16)
        pl = (weights-ph.to(tl.float32)).to(tl.float16)
        value = tl.load(V + t[:,None]*sk + group*128 + d[None,:])
        acc = acc*alpha[:, None] + (tl.dot(ph,value) + tl.dot(pl,value))
        mx = new
    state = State + (iq*heads+h)*130
    prev = tl.load(state+128)
    old_sum = tl.load(state+129)
    new = tl.maximum(tl.where(old_sum>0,prev,-float('inf')), mx)
    base = tl.where(new == -float('inf'), 0.0, new)
    a = tl.where(old_sum>0,tl.exp2((prev-base)*1.4426950408889634),0.0)
    b = tl.where(total>0,tl.exp2((mx-base)*1.4426950408889634),0.0)
    old = tl.load(state[:,None]+d[None,:])
    tl.store(state[:,None]+d[None,:],old*a[:,None]+acc*b[:,None])
    tl.store(state+128,new)
    tl.store(state+129,old_sum*a+total*b)


def compile_tile(output, rows, positions, warps):
    output = Path(output)
    types=["*fp32","*fp16","*fp16","*fp16","*fp32"]+["i32"]*8
    signature=dict(zip(conflux_attn_tile.arg_names,types+["constexpr","constexpr"]))
    attrs={(i,):[["tt.divisibility",16]] for i in (0,1,2,3,4,7,8,9,10,11,12)}
    src=ASTSource(conflux_attn_tile,signature=signature,attrs=attrs,constexprs={"M":rows,"N":positions})
    obj=triton.compile(src,target=GPUTarget("cuda",89,32),options={"num_warps":warps,"num_stages":2})
    if obj.metadata.global_scratch_size: raise ValueError("workspace required")
    output.write_bytes(obj.asm["cubin"])
    Path(str(output)+".cfg").write_text(f"{obj.metadata.name} {warps*32} {obj.metadata.shared} {rows} {positions}\n")
