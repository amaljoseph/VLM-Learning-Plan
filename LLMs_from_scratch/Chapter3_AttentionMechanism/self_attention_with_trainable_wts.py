# 3.4 Self Attention with trainable weights
# scaled dot-product attention
import torch
import tiktoken

torch.manual_seed(123)
tokenizer = tiktoken.get_encoding('gpt2')
text = "Your journey starts with one step"
tokens = tokenizer.encode(text)

vocab_size = 50257
output_dim = 4
token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)
inputs = token_embedding_layer(torch.tensor(tokens))


x_2 = inputs[1]
d_in = inputs.shape[1]
d_out = 2


W_query = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=True)
W_key = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=True)
W_value = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=True)


query_2 = x_2 @ W_query
key_2 = x_2 @ W_key
valye_2 = x_2 @ W_value
print(query_2)


keys = inputs @ W_key
values = inputs @ W_value
print(f"{keys.shape=}, {values.shape=}")

# compute attention scores
keys_2 = keys[1]
attn_scores_22 = query_2.dot(keys_2)
print(attn_scores_22)

attn_scores_2 = query_2 @ keys.T
print(attn_scores_2)

# attn scores to attn wts
d_k = keys.shape[-1]
attn_weights_2 = torch.softmax(attn_scores_2 / d_k**0.5, dim=-1)
print(attn_weights_2)


# compute context vectors
# context vectors are weighted (attn wts) sum over value vectors
context_vec_2 = attn_weights_2 @ values
print(context_vec_2)