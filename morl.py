# morl_user_system.py
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import math
import random
from typing import List

# ---------- Hyperparams ----------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_USERS = 5
PREF_DIM = 16         # dimensionality of preference vectors
HIDDEN = 64
LR_MORL = 1e-3
LR_USER = 5e-4
EPISODES = 2000
SATISFACTION_THRESHOLD = 0.42  # cosine similarity threshold for 'satisfied'
GAMMA = 0.99  # for reward discounting (we'll just use immediate rewards here)
SEED = 42
torch.manual_seed(SEED)
random.seed(SEED)


# ---------- Utility functions ----------
def cosine_similarity_batch(a: torch.Tensor, b: torch.Tensor, eps=1e-8):
    # a, b: (batch, dim)
    an = a / (a.norm(dim=-1, keepdim=True) + eps)
    bn = b / (b.norm(dim=-1, keepdim=True) + eps)
    return (an * bn).sum(dim=-1)  # (batch,)


# ---------- User model (toy MLP) ----------
class UserModel(nn.Module):
    def __init__(self, input_dim=8, out_dim=PREF_DIM, hidden=HIDDEN):
        super().__init__()
        # the real system would replace this with a real CNN/ANN that transforms user inputs to a preference vector
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)  # raw vector, no activation


# ---------- MORL policy ----------
class MORLPolicy(nn.Module):
    def __init__(self, n_users=N_USERS, pref_dim=PREF_DIM, hidden=HIDDEN):
        super().__init__()
        # input = concatenated user vectors (n_users * pref_dim)  (could be huge; alternatives: pooled summary)
        in_dim = n_users * pref_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_users)  # outputs logits for selecting/weighting users
        )

    def forward(self, concat_vectors):
        logits = self.net(concat_vectors)  # (batch=1, n_users)
        probs = F.softmax(logits, dim=-1)
        return probs  # distribution over users (weights)


# ---------- Setup N user models and optimizers ----------
# For simplicity we give each user an "input feature" vector that the user's model consumes to predict its preference.
# In practice, the input could be images, past behaviors, metadata, etc.
user_input_dim = 8
users = [UserModel(input_dim=user_input_dim).to(device) for _ in range(N_USERS)]
user_opts = [optim.Adam(u.parameters(), lr=LR_USER) for u in users]

morl = MORLPolicy(n_users=N_USERS, pref_dim=PREF_DIM).to(device)
morl_opt = optim.Adam(morl.parameters(), lr=LR_MORL)

# ---------- Simulated ground truth targets for each user ----------
# In practice each user has a "true preference" distribution that their personal model tries to estimate.
# We'll simulate fixed per-user true vectors (you could also make these evolve).
true_user_targets = [F.normalize(torch.randn(PREF_DIM, device=device), dim=0) for _ in range(N_USERS)]

# ---------- Training loop ----------
print("Starting training loop (prototype)...")
for ep in range(1, EPISODES + 1):
    # --- 1) Each user's model produces a preference vector for this episode ---
    # We'll feed each user model a random "context" vector (e.g., their sensors/input). In prod, this would be real data.
    user_inputs = [torch.randn(1, user_input_dim, device=device) for _ in range(N_USERS)]
    user_vectors = [users[i](user_inputs[i]).squeeze(0) for i in range(N_USERS)]  # shape (PREF_DIM,)

    # normalize or not — up to design. We'll let MORL handle raw vectors, but normalize when computing similarity.
    concat = torch.cat([v for v in user_vectors], dim=0).unsqueeze(0)  # (1, N_USERS * PREF_DIM)

    # --- 2) MORL policy outputs weights (a distribution over users) ---
    with torch.no_grad():
        for i, u in enumerate(users):
            u.net[-1].bias.copy_(true_user_targets[i])
        
        weights = morl(concat).squeeze(0)  # (n_users,) probabilities
        weights = F.softmax(morl(concat).squeeze(0), dim=-1).clamp(min=1e-5)
        weights = weights / weights.sum()

        dist = torch.distributions.Categorical(probs=weights)
        chosen_idx = dist.sample().item()

        # Create combined vector as weighted average
        combined_vector = sum(weights[i] * user_vectors[i] for i in range(N_USERS))

    # For exploration (policy gradient needs sampling) — sample an index from the distribution:
    dist = torch.distributions.Categorical(probs=weights)
    chosen_idx = dist.sample().item()

    # We can also let the policy create a weighted average of vectors (soft-selection).
    # Here I'll create the combined vector as a weighted sum (soft approach)
    combined_vector = sum(weights[i] * user_vectors[i] for i in range(N_USERS))

    # --- 3) Compute reward / satisfaction ---
    # We'll compute per-user cos similarity between combined_vector and true targets, and aggregate.
    combined_vec_norm = combined_vector.unsqueeze(0)  # (1, dim)
    true_targets_tensor = torch.stack(true_user_targets)  # (n_users, dim)
    # compute cosine similarity: for each user compare combined vector to that user's ground truth
    sim_scores = cosine_similarity_batch(combined_vec_norm.repeat(N_USERS, 1), true_targets_tensor)  # (n_users,)
    avg_similarity = sim_scores.mean().item()  # scalar reward proxy in [-1,1]
    reward = (avg_similarity + 1) / 2 # treat as reward

    # Satisfaction: if avg_similarity above threshold, consider satisfied (binary)
    satisfied = avg_similarity >= SATISFACTION_THRESHOLD

    # --- 4) Update MORL policy using REINFORCE (policy gradient) ---
    # We must compute logprob of the sampled action under current policy (recompute forward)
    morl_opt.zero_grad()
    probs_for_update = morl(concat).squeeze(0)  # recompute to track grads
    dist_for_update = torch.distributions.Categorical(probs=probs_for_update)
    logp = dist_for_update.log_prob(torch.tensor(chosen_idx, device=device))
    # simple baseline: use moving average or zero baseline — here zero baseline for simplicity
    baseline = 0.0
    baseline = 0.9 * baseline + 0.1 * reward
    loss_morl = -(reward - baseline) * logp  # maximize expected reward
    loss_morl.backward()
    morl_opt.step()

    # --- 5) If dissatisfied, send the highest-contribution user's model for retraining ---
    # determine contributions: use the weights (soft), find argmax
    if not satisfied:
        # identify the most contributing user index
        top_contrib_idx = int(weights.argmax().item())

        # Train that user's model with supervised signal: make its output closer to its true target
        # (This models sending the vector back to that user's CNN for retraining)
        users[top_contrib_idx].train()
        user_opts[top_contrib_idx].zero_grad()
        # forward again for that user
        out_vec = users[top_contrib_idx](user_inputs[top_contrib_idx]).squeeze(0)
        # supervised loss: MSE to its ground-truth target (you might prefer cosine or other)
        target = true_user_targets[top_contrib_idx]
        
        if avg_similarity < SATISFACTION_THRESHOLD:
            penalty = 1 - avg_similarity
            loss_user = penalty * F.mse_loss(out_vec, target)

        loss_user.backward()
        user_opts[top_contrib_idx].step()
    else:
        # optionally give MORL a positive reinforcement signal beyond REINFORCE,
        # or fine-tune user models with positive feedback (not necessary here)
        pass

    # --- 6) Logging ---
    if ep % 100 == 0 or ep <= 10:
        print(f"Ep {ep:4d} | reward(avg sim)={avg_similarity:.4f} | satisfied={satisfied} | chosen={chosen_idx} | top_contrib={int(weights.argmax().item())}")

print("Training finished.")
