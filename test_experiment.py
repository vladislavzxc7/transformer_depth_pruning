"""Unit and integration tests for the pruning rule and streamed causal forward pass."""
import torch
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM
from experiment import DEV, DT, MODULES, masked_weight, apply_mask, positions, advance

@torch.inference_mode()
def checks():
    w=torch.tensor([2,-1,1,0,1,8],dtype=torch.bfloat16)
    out,k,z=masked_weight(w,.5)
    assert (k,z)==(3,1) and out.tolist()==[2,0,0,0,1,8]
    assert w.tolist()==[2,-1,1,0,1,8]
    # A small instance of the identical architecture allows a full reference forward in RAM.
    torch.manual_seed(7)
    cfg=Qwen2Config(vocab_size=96,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                    num_attention_heads=4,num_key_value_heads=2,use_sliding_window=False)
    cfg._attn_implementation="eager"
    model=Qwen2ForCausalLM(cfg).to(DEV,DT).eval()
    ids=torch.tensor([[3,9,12,7,2,8],[1,4,6,11,13,2]],device=DEV)
    for i in [None,0,1]:
        if i is not None:
            layer=model.model.layers[i]
            originals={k:v.cpu().to(torch.bfloat16).clone() for k,v in layer.state_dict().items()}
            untouched={k:v.clone() for k,v in layer.named_parameters() if k not in
                       {n+".weight" for n in MODULES}}
            log=apply_mask(layer,originals,.5)
            assert sum(k for _,k,_ in log)==sum(originals[n+".weight"].numel()//2 for n in MODULES)
            assert all(torch.equal(layer.get_parameter(k),v) for k,v in untouched.items())
        reference=model(ids,use_cache=False,labels=ids)
        x=model.model.embed_tokens(ids)
        mask,pos,rot=positions(cfg,x)
        for layer in model.model.layers:
            x=advance(layer,x,mask,pos,rot)
        logits=model.lm_head(model.model.norm(x)).float()
        torch.testing.assert_close(logits,reference.logits.float(),atol=.003,rtol=.02)
        loss=F.cross_entropy(logits[:,:-1].reshape(-1,96),ids[:,1:].reshape(-1))
        torch.testing.assert_close(loss,reference.loss,atol=.001,rtol=.001)
    altered=ids.clone()
    altered[:,-1]=77
    a=model(altered,use_cache=False).logits[:,:-1]
    torch.testing.assert_close(a,reference.logits[:,:-1],atol=0,rtol=0)
    print("Пройдены проверки маски, исходных весов, смещений, причинности, logits и loss.")

if __name__=="__main__":
    checks()
