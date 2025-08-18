import torch
import torch.nn as nn
from gelu import GELU

class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg['emb_dim'], 4*cfg['emb_dim']), 
            GELU(), 
            nn.Linear(4*cfg['emb_dim'], cfg['emb_dim'])
        )
    
    def forward(self, x):
        return self.layers(x)
    

if __name__ == '__main__':
    GPT_CONFIG_124M = {
        "vocab_size": 50257, # Vocabulary Size - used by BPE tokenizer
        "context_length": 1024, # Context length - max no of ip tokens the model can handle via pos embeddings
        "emb_dim": 768, # Embedding dimension
        "n_heads": 12, 
        "n_layers": 12, 
        "drop_rate": 0.1, 
        "qkv_bias": False
    }
    ffn = FeedForward(GPT_CONFIG_124M)
    x = torch.rand(2, 3, 768)
    out = ffn(x)
    print(out.shape)