"""Decode P=16 transformer memories into the mathematical model's matrices."""
from memory import read, matrix

def load(mem, vocab):
    q={}
    q['token_embed']=read(mem/'token_embed.mem',16).reshape(vocab,64).tolist()
    q['pos_embed']=read(mem/'pos_embed.mem',16).reshape(32,64).tolist()
    q['embed_ln_gamma']=read(mem/'top_embed_ln_gamma.mem').tolist()
    q['embed_ln_beta']=read(mem/'top_embed_ln_beta.mem',bits=32).tolist()
    for key in ('q','k','v'):
        q['W'+key]=matrix(mem/f'top_w{key}.mem',64,16,16,8).reshape(2,4,64,16).tolist()
    for key,k,n in [('o',64,64),('1',64,256),('2',256,64)]:
        q['W'+key]=matrix(mem/f'top_w{key}.mem',k,n,16,2).tolist()
    for key,n in [('1',256),('2',64)]:
        q['b'+key]=read(mem/f'top_b{key}.mem',16,32).reshape(2,n).tolist()
        for kind,bits in [('gamma',8),('beta',32)]:
            q['ln'+key+'_'+kind]=read(mem/f'top_ln{key}_{kind}.mem',bits=bits).reshape(2,64).tolist()
    return q

def embed(tokens,q,model):
    return [model.layernorm_row([model.clamp8(q['token_embed'][tid][c]+q['pos_embed'][i][c]) for c in range(64)],q['embed_ln_gamma'],q['embed_ln_beta']) for i,tid in enumerate(tokens)]

def layers(x,q,model,bert=False):
    fn=model.compute_encoder_golden if bert else model.compute_decoder_layer_golden
    settings=dict(proj_mult=35,proj_shift=14,scale_shift=7,wo_mult=35,wo_shift=14,fc1_mult=39,fc1_shift=14,fc2_mult=35,fc2_shift=14) if bert else dict(proj_shift=5,scale_shift=7,wo_shift=5,fc1_shift=5,fc2_shift=5)
    for i in range(2):
        x=fn(x,q['Wq'][i],q['Wk'][i],q['Wv'][i],q['Wo'][i],q['ln1_gamma'][i],q['ln1_beta'][i],q['W1'][i],q['b1'][i],q['W2'][i],q['b2'][i],q['ln2_gamma'][i],q['ln2_beta'][i],**settings)
    return x
