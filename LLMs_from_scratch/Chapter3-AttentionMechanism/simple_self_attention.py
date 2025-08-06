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
print(inputs)


query = inputs[1]
attn_scores_2 = torch.empty(inputs.shape[0])
print(attn_scores_2)
for i, x_i in enumerate(inputs):
    attn_scores_2[i] = torch.dot(x_i, query)

print(attn_scores_2)

att_weights_2_tmp = attn_scores_2 / attn_scores_2.sum()
print("Attention Wts: ", att_weights_2_tmp)
print("Sum: ", att_weights_2_tmp.sum())


def softmax_naive(x):
    return torch.exp(x) / torch.exp(x).sum(dim=0)

attn_weights_2_naive = softmax_naive(attn_scores_2)
print("Attention weights: ", attn_weights_2_naive)
print("Sum: ", attn_weights_2_naive.sum())

attn_weights_2 = torch.softmax(attn_scores_2, dim=0)
print("Attention weights: ", attn_weights_2)
print("Sum: ", attn_weights_2.sum())

query = inputs[1]
context_vec_2 = torch.zeros(query.shape)
for i, x_i in enumerate(inputs):
    context_vec_2 += attn_weights_2[i] * x_i
print(context_vec_2)

attn_scores = torch.empty(6, 6)
print('-'*20)
print(inputs)
for i, x_i in enumerate(inputs):
    for j, x_j in enumerate(inputs):
        attn_scores[i, j] = torch.dot(x_i, x_j)
        print("\n")
        print(x_i, x_j)
        print(attn_scores[i, j])
        # break
    # break
print(attn_scores)

# matmul - faster
attn_scores = inputs @ inputs.T
print(attn_scores)

#normalize
attn_weights = torch.softmax(attn_scores, dim=-1)
print(attn_weights)

all_context_vecs = attn_weights @ inputs
print(all_context_vecs.shape, attn_weights.shape, inputs.shape)
print(all_context_vecs)