import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data


# Skip gram models target-context pairs
# Negative sampling eliminates the need to calculate the sigmoid of all negative context pairs
# P(context | target, Theta) = sigmoid( v_c x v_t ) x sigmoid(v_n x v_t)
# P(negative | target, Theta) = 1 - sigmoid(v_n x v_t) = sigmoid(-v_n x v_t)
# -> log(sigmoid(v_c x v_t)) + log(sigmoid(-v_n x v_t))
# random sampling
# Recall that the skip-gram model learns two separate embeddings for each word i:
# the target embedding wi and the context embedding ci, stored in two matrices, thetarget
# embedding context embedding target matrix W and the context matrix C. It’s common to just 
# add them together, representing word i with the vector wi + ci. Alternatively we 
# can throw away the C matrix and just represent each word i by the vector wi.
# [@Book{jm3,
#   author =       "Daniel Jurafsky and James H. Martin",
#   title =        "Speech and Language Processing: An Introduction to
#                  Natural Language Processing, Computational Linguistics,
#                  and Speech Recognition with Language Models",
#   year =         "2025",
#   url = {https://web.stanford.edu/~jurafsky/slp3/},
#   note = "Online manuscript released January 12, 2025",
#   edition =         "3rd",
#   }]
class SkipGramNegativeSubsampling(nn.Module):
    """ Implements negative subsampling """
    def __init__(self, num_embeddings, embedding_dim=128, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.E_u = nn.Embedding(num_embeddings=num_embeddings, embedding_dim=embedding_dim)
        self.E_v = nn.Embedding(num_embeddings=num_embeddings, embedding_dim=embedding_dim)
        torch.nn.init.xavier_uniform_(self.E_u.weight)  # Xavier uniform tends to lead to convergence
        torch.nn.init.xavier_uniform_(self.E_v.weight)  # better than normal initialization

    def forward(self, u_pos, v_pos, v_neg) -> torch.Tensor:
        # u_pos: (bs, 1)
        # v_pos: (bs, 1)
        # v_neg: (bs, k)
        embed_u = self.E_u(u_pos)       # (bs, 1, emb_size)
        embed_v = self.E_v(v_pos)       # (bs, 1, emb_size)
        embed_n = self.E_v(v_neg)   # (bs, k, emb_size)

        log_pos = F.logsigmoid(torch.bmm(embed_v, embed_u.transpose(2,1)).squeeze(2)) # (bs, 1) - otherwise (bs, 1, 1) without squeeze
        log_neg = F.logsigmoid(-1.0 * torch.bmm(embed_n, embed_u.transpose(2,1)).squeeze(2)) # (bs, k) - otherwise (bs, k, 1) without squeeze
        log_neg = torch.sum(log_neg, dim=1).reshape(-1,1) # (bs, 1)

        log_loss = log_pos + log_neg
        return -1.0 * (log_loss).sum() # (bs, 1)


    def generate_embedding(self, target:torch.Tensor) -> torch.Tensor:
        return self.E_u(target)


# Generate negative sampmles
# The probability of draws could be changed to more frequencly sample infrequent objects
# This could perhapse be vectorized
def negative_samples(vocab, target, k=20):
    batch_size = target.shape[0]
    target_dtype = target.dtype
    neg = torch.empty(size=(batch_size,k), dtype=target_dtype)
    for i, t in enumerate(target):
        target_in_random = True 
        j = 0
        while( target_in_random ):
            r = torch.randint(low=1, high=len(vocab), size=(1, k))
            target_in_random = torch.isin(t, r).item()
            j += 1
            if j > 20:
                break

        neg[i] = r   

    return neg
        