"""SAC (Soft Actor-Critic, PyTorch) untuk aksi kontinu: kecepatan roda (kiri, kanan).

Disamakan dengan DQN (dqn_agent.py) sejauh mungkin supaya perbandingan apple to apple:
  - target n-langkah (N_STEP = 20, gamma 0,995): seluruh episode diubah menjadi transisi n-langkah di akhir
    episode (end_episode), pembaruan memakai gamma**n; episode berakhir = tanpa bootstrap
  - buffer utama + buffer SUKSES (25% batch) dengan ukuran yang sama
  - skala imbalan x0,05 dan target dipotong ke [Y_MIN, Y_MAX] yang sama
  - soft update target tau = 0,005, learning rate 3e-4, gradient clipping, satu pembaruan per keputusan

Bagian khas SAC:
  - aktor Gaussian dengan tanh: keluaran a dalam [-1, 1]^2, dipetakan ke kecepatan roda oleh pemanggil
  - dua kritik Q1(s, a), Q2(s, a) + dua target; target memakai min(Q1, Q2) dikurangi alpha * log pi
  - suhu alpha dipelajari otomatis (target entropi = -2 = -dim aksi); eksplorasi datang dari entropi,
    tidak ada epsilon
  - evaluasi greedy = aksi rata-rata aktor (tanpa sampling)
"""
import numpy as np
import torch
import torch.nn as nn

Y_MIN, Y_MAX = -15.0, 8.0           # sama dengan DQN
LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0
ACT_DIM = 2


def mlp(n_in, n_out, hidden):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, n_out))


class Actor(nn.Module):
    def __init__(self, n_in, hidden):
        super().__init__()
        self.net = mlp(n_in, 2 * ACT_DIM, hidden)

    def forward(self, s, deterministic=False):
        mu, log_std = self.net(s).chunk(2, dim=-1)
        if deterministic:
            return torch.tanh(mu), None
        log_std = log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)
        std = log_std.exp()
        u = mu + std * torch.randn_like(mu)
        a = torch.tanh(u)
        logp = (-0.5 * ((u - mu) / std) ** 2 - log_std - 0.5 * np.log(2 * np.pi)).sum(-1)
        logp = logp - (2 * (np.log(2.0) - u - nn.functional.softplus(-2 * u))).sum(-1)     # koreksi tanh
        return a, logp


class Critic(nn.Module):
    def __init__(self, n_in, hidden):
        super().__init__()
        self.q1 = mlp(n_in + ACT_DIM, 1, hidden)
        self.q2 = mlp(n_in + ACT_DIM, 1, hidden)

    def forward(self, s, a):
        x = torch.cat([s, a], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


class ReplayBuffer:
    """Buffer melingkar: transisi terlama ditimpa saat penuh."""

    def __init__(self, cap, n_in):
        self.cap, self.size, self.pos = cap, 0, 0
        self.s = np.zeros((cap, n_in), dtype=np.float32)
        self.a = np.zeros((cap, ACT_DIM), dtype=np.float32)
        self.r = np.zeros(cap, dtype=np.float32)
        self.s2 = np.zeros((cap, n_in), dtype=np.float32)
        self.d = np.zeros(cap, dtype=np.float32)

    def add(self, s, a, r, s2, d):
        i = self.pos
        self.s[i], self.a[i], self.r[i], self.s2[i], self.d[i] = s, a, r, s2, d
        self.pos = (self.pos + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, k, rng):
        idx = np.fromiter((rng.randrange(self.size) for _ in range(k)), dtype=np.int64)
        return self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.d[idx]


class SACAgent:
    def __init__(self, n_in, rng, lr=3e-4, gamma=0.995, buffer_size=100_000, success_size=20_000,
                 success_frac=0.25, batch=64, tau=0.005, warmup=1000, reward_scale=0.05, n_step=20,
                 hidden=256, init_alpha=0.2):
        torch.set_num_threads(2)
        self.rng = rng
        self.gamma, self.batch, self.tau, self.n_step = gamma, batch, tau, n_step
        self.warmup, self.reward_scale, self.success_frac = warmup, reward_scale, success_frac
        self.actor = Actor(n_in, hidden)
        self.critic = Critic(n_in + 0, hidden)
        self.target = Critic(n_in + 0, hidden)
        self.target.load_state_dict(self.critic.state_dict())
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.log_alpha = torch.tensor(float(np.log(init_alpha)), requires_grad=True)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=lr)
        self.target_entropy = -float(ACT_DIM)
        self.main = ReplayBuffer(buffer_size, n_in)
        self.succ = ReplayBuffer(success_size, n_in)
        self._episode = []
        self.total_steps = 0            # jumlah keputusan latihan (untuk fase acak awal)
        self.updates = 0
        self.last_loss = 0.0
        self.last_q = 0.0
        self.last_entropy = 0.0

    @property
    def size(self):
        return self.main.size

    @property
    def alpha(self):
        return float(self.log_alpha.exp())

    def act(self, feat, deterministic=False):
        """Aksi dalam [-1, 1]^2. Selama `warmup` keputusan pertama: acak seragam (setara epsilon = 1 di DQN)."""
        if not deterministic and self.total_steps < self.warmup:
            return np.array([self.rng.uniform(-1.0, 1.0) for _ in range(ACT_DIM)], dtype=np.float32)
        with torch.no_grad():
            a, _ = self.actor(torch.from_numpy(feat).unsqueeze(0), deterministic)
        return a[0].numpy()

    def remember(self, s, a, r, s2, done):
        self._episode.append((s, a, r * self.reward_scale, s2, float(done)))
        self.total_steps += 1

    def end_episode(self, success):
        """Ubah episode menjadi transisi n-langkah (sama dengan DQNAgent.end_episode)."""
        ep = self._episode
        L, n = len(ep), self.n_step
        for i in range(L):
            m = min(n, L - i)
            g = 0.0
            for k in range(m):
                g += (self.gamma ** k) * ep[i + k][2]
            last = ep[min(i + n, L) - 1]
            t = (ep[i][0], ep[i][1], g, last[3], 1.0 if i + n >= L else 0.0)
            self.main.add(*t)
            if success:
                self.succ.add(*t)
        self._episode = []

    def learn(self):
        if self.total_steps < self.warmup or self.main.size < max(self.warmup, self.batch):
            return
        n_succ = int(self.batch * self.success_frac)
        if self.succ.size < max(n_succ, self.batch):
            n_succ = 0
        parts = [self.main.sample(self.batch - n_succ, self.rng)]
        if n_succ:
            parts.append(self.succ.sample(n_succ, self.rng))
        s, a, r, s2, d = (torch.from_numpy(np.concatenate(x)) for x in zip(*parts))
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            a2, logp2 = self.actor(s2)
            q1t, q2t = self.target(s2, a2)
            v_next = torch.min(q1t, q2t) - alpha * logp2
            y = r + (self.gamma ** self.n_step) * (1.0 - d) * v_next
            y = y.clamp(Y_MIN, Y_MAX)
        q1, q2 = self.critic(s, a)
        loss_c = nn.functional.smooth_l1_loss(q1, y) + nn.functional.smooth_l1_loss(q2, y)
        self.opt_critic.zero_grad()
        loss_c.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
        self.opt_critic.step()

        a_pi, logp = self.actor(s)
        q1p, q2p = self.critic(s, a_pi)
        loss_a = (alpha * logp - torch.min(q1p, q2p)).mean()
        self.opt_actor.zero_grad()
        loss_a.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.opt_actor.step()

        loss_alpha = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.opt_alpha.zero_grad()
        loss_alpha.backward()
        self.opt_alpha.step()

        self.last_loss = float(loss_c.item())
        self.last_q = float(q1.detach().mean())
        self.last_entropy = float(-logp.detach().mean())
        self.updates += 1
        with torch.no_grad():
            for pt, p in zip(self.target.parameters(), self.critic.parameters()):
                pt.mul_(1.0 - self.tau).add_(p, alpha=self.tau)

    def state_dict(self):
        return {k: v.clone() for k, v in self.actor.state_dict().items()}

    def load_state_dict(self, sd):
        self.actor.load_state_dict(sd)
