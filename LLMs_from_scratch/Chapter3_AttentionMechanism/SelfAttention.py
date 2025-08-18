import torch
import torch.nn as nn
import tiktoken

class SelfAttention_v1(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.W_query = nn.Parameter(torch.rand(d_in, d_out), requires_grad=True)
        self.W_key = nn.Parameter(torch.rand(d_in, d_out), requires_grad=True)
        self.W_value = nn.Parameter(torch.rand(d_in, d_out), requires_grad=True)
        
    def forward(self, x):
        keys = x @ self.W_key
        queries = x @ self.W_query
        values = x @ self.W_value
        
        attn_scores = queries @ keys.T
        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        context_vecs = attn_weights @ values
        return context_vecs
    


torch.manual_seed(123)

tokenizer = tiktoken.get_encoding('gpt2')
text = "Your journey starts with one step"
tokens = tokenizer.encode(text)

vocab_size = 50257
output_dim = 4
token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)
inputs = token_embedding_layer(torch.tensor(tokens))
d_in = inputs.shape[1]
d_out = 2


sa_v1 = SelfAttention_v1(d_in=4, d_out=2)
print(sa_v1(inputs))


class SelfAttention_v2(nn.Module):
    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
    
    def forward(self, x):
        keys = self.W_key(x)
        values = self.W_value(x)
        queries = self.W_query(x)
        
        attn_scores = queries @ keys.T
        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        context_vecs = attn_weights @ values
        return context_vecs


torch.manual_seed(789)
sa_v2 = SelfAttention_v2(d_in=4, d_out=2)
print(sa_v2(inputs))