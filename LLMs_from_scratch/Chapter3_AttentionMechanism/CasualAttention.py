import torch
import torch.nn as nn
import tiktoken

class CasualAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, qkv_bias=False):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            'mask', 
            torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )
        
    def forward(self, x):
        b, num_tokens, d_in = x.shape
        
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)
        
        attn_scores = queries @ keys.transpose(1, 2)
        attn_scores.masked_fill_(
            self.mask.bool()[:num_tokens, :num_tokens], 
            -torch.inf
        )
        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1]**0.5 , dim=-1
        )
        attn_weights = self.dropout(attn_weights)
        
        context_vec = attn_weights @ values
        return context_vec

if __name__ == '__main__':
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

    batch = torch.stack((inputs, inputs), dim=0)

    context_length = batch.shape[1]
    ca = CasualAttention(d_in, d_out, context_length, 0.0)
    context_vecs = ca(batch)
    print(f"{context_vecs.shape = }")