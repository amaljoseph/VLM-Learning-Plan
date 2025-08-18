import torch
import torch.nn as nn
from SelfAttention import SelfAttention_v2
import tiktoken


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

sa_v2 = SelfAttention_v2(d_in=4, d_out=2)
queries = sa_v2.W_query(inputs)
keys = sa_v2.W_key(inputs)

attn_scores = queries @ keys.T
attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
print(attn_weights)

# create mask with values above diagonal as zero
context_length = attn_scores.shape[0]
mask_simple = torch.tril(torch.ones(context_length, context_length), diagonal=0)
print(mask_simple)

masked_simple = attn_weights * mask_simple
print(masked_simple)


# efficent implementation
mask = torch.triu(torch.ones(context_length, context_length), diagonal=1)
masked = attn_scores.masked_fill(mask.bool(), -torch.inf)
print(masked)

attn_weights = torch.softmax(masked / keys.shape[-1]**0.5, dim=1)
print(attn_weights)


# dropout
dropout = nn.Dropout(0.5)
example = torch.ones(6, 6)
print(dropout(example))
"""
When applying dropout to an attention weight matrix with a rate of 50%, half of the elements in the matrix are randomly set to zero. 
To compensate for the reduction in active elements, the values of the remaining elements in the matrix are scaled up by a factor of 1/0.5 = 2. 
This scaling is crucial to maintain the overall balance of the attention weights, ensuring that the average influence of the attention mechanism remains consistent during both the training and inference phases.
"""

print(dropout(attn_weights))


# handling batches
batch = torch.stack((inputs, inputs), dim=0)
print(batch.shape)