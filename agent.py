"""DQN / Double DQN (optionally dueling) with a thread-safe replay buffer and a CPU 'actor' copy for the workers.

algo="dqn"  : target = r + gamma * max_a' Q_target(s', a')
algo="ddqn" : target = r + gamma * Q_target(s', argmax_a' Q_online(s', a'))   (Double DQN)
Both use the same network, so the ONLY difference between them is the target."""
import threading
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class QNet(nn.Module):
    def __init__(self, d, n, h=256, dueling=False):
        super().__init__()
        self.dueling = dueling
        self.trunk = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        if dueling:
            self.v = nn.Sequential(nn.Linear(h, h // 2), nn.ReLU(), nn.Linear(h // 2, 1))
            self.a = nn.Sequential(nn.Linear(h, h // 2), nn.ReLU(), nn.Linear(h // 2, n))
        else:
            self.out = nn.Linear(h, n)

    def forward(self, x):
        z = self.trunk(x)
        if self.dueling:
            a = self.a(z)
            return self.v(z) + a - a.mean(1, keepdim=True)
        return self.out(z)


class Replay:
    def __init__(self, cap, d):
        self.s = np.zeros((cap, d), np.float32)
        self.s2 = np.zeros((cap, d), np.float32)
        self.a = np.zeros(cap, np.int64)
        self.r = np.zeros(cap, np.float32)
        self.cap, self.n, self.i = cap, 0, 0
        self.lock = threading.Lock()

    def push(self, s, a, r, s2):
        with self.lock:
            self.s[self.i], self.a[self.i], self.r[self.i], self.s2[self.i] = s, a, r, s2
            self.i = (self.i + 1) % self.cap
            self.n = min(self.n + 1, self.cap)

    def sample(self, b, rng):
        with self.lock:
            idx = rng.integers(0, self.n, b)
            return self.s[idx], self.a[idx], self.r[idx], self.s2[idx]


class DQNAgent:
    """Time-limit truncation is not terminal, so we always bootstrap (no 'done' flag)."""

    def __init__(self, state_dim, n_actions, gamma=0.95, lr=5e-4, batch=128, tau=0.005,
                 buf=100_000, min_buf=1000, seed=0, algo="ddqn", dueling=False):
        assert algo in ("dqn", "ddqn")
        self.algo, self.dueling = algo, dueling
        torch.set_num_threads(2)            # keep cores free for the ns-3 workers
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(seed)
        self.q = QNet(state_dim, n_actions, dueling=dueling).to(self.dev)
        self.tq = QNet(state_dim, n_actions, dueling=dueling).to(self.dev)
        self.tq.load_state_dict(self.q.state_dict())
        self.actor = QNet(state_dim, n_actions, dueling=dueling)                 # CPU copy used by workers
        self.actor.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.buf = Replay(buf, state_dim)
        self.gamma, self.batch, self.tau, self.min_buf = gamma, batch, tau, min_buf
        self.rng = np.random.default_rng(seed)
        self.actor_lock = threading.Lock()

    def ready(self):
        return self.buf.n >= self.min_buf

    def push(self, s, a, r, s2):
        self.buf.push(s, a, r, s2)

    def act_greedy(self, state):
        with self.actor_lock, torch.no_grad():
            return int(self.actor(torch.from_numpy(state)[None]).argmax())

    def sync_actor(self):
        with self.actor_lock:
            self.actor.load_state_dict({k: v.detach().cpu() for k, v in self.q.state_dict().items()})

    def update(self):
        s, a, r, s2 = (torch.from_numpy(x).to(self.dev) for x in self.buf.sample(self.batch, self.rng))
        with torch.no_grad():
            if self.algo == "ddqn":                                       # Double DQN
                a2 = self.q(s2).argmax(1, keepdim=True)
                y = r + self.gamma * self.tq(s2).gather(1, a2).squeeze(1)
            else:                                                         # vanilla DQN
                y = r + self.gamma * self.tq(s2).max(1)[0]
        qsa = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        loss = F.smooth_l1_loss(qsa, y)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()
        with torch.no_grad():
            for p, tp in zip(self.q.parameters(), self.tq.parameters()):
                tp.mul_(1 - self.tau).add_(self.tau * p)
        return float(loss.detach())

    def save(self, path):
        torch.save({"arch": {"dueling": self.dueling, "algo": self.algo, "meta": getattr(self, "meta", {})},
                    "state_dict": {k: v.detach().cpu() for k, v in self.q.state_dict().items()}}, path)