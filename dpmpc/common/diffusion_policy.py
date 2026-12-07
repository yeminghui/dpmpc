"""
Diffusion policy prior for DPMPC, conditioned on the world model's latent state.
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict


def init_weights(m):
    """Initialize weights for linear layers with truncated normal."""
    def truncated_normal_init(t, mean=0.0, std=0.01):
        torch.nn.init.normal_(t, mean=mean, std=std)
        while True:
            cond = torch.logical_or(t < mean - 2 * std, t > mean + 2 * std)
            if not torch.sum(cond):
                break
            t = torch.where(
                cond,
                torch.nn.init.normal_(torch.ones(t.shape, device=t.device), mean=mean, std=std),
                t
            )
        return t

    if type(m) == nn.Linear:
        input_dim = m.in_features
        truncated_normal_init(m.weight, std=1 / (2 * np.sqrt(input_dim)))
        m.bias.data.fill_(0.0)


class SinusoidalPosEmb(nn.Module):
    """Sinusoidal positional embeddings for timestep encoding."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class DiffusionModel(nn.Module):
    """
    Denoising network for diffusion policy.
    Predicts noise given noisy action, timestep, and latent state.
    """
    def __init__(self, latent_dim, action_dim, hidden_size=256, time_dim=32):
        super(DiffusionModel, self).__init__()

        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, hidden_size),
            nn.Mish(),
            nn.Linear(hidden_size, time_dim),
        )

        input_dim = latent_dim + action_dim + time_dim
        self.layer = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.Mish(),
            nn.Linear(hidden_size, hidden_size),
            nn.Mish(),
            nn.Linear(hidden_size, hidden_size),
            nn.Mish(),
            nn.Linear(hidden_size, action_dim)
        )
        self.apply(init_weights)

    def forward(self, x, time, state):
        """
        Args:
            x: noisy action [batch_size, action_dim]
            time: timestep [batch_size]
            state: latent state [batch_size, latent_dim]
        Returns:
            predicted noise [batch_size, action_dim]
        """
        t = self.time_mlp(time)
        out = torch.cat([x, t, state], dim=-1)
        out = self.layer(out)
        return out


# -----------------------------------------------------------------------------
# Beta schedules for diffusion process
# -----------------------------------------------------------------------------

def cosine_beta_schedule(timesteps, s=0.008, dtype=torch.float32):
    """Cosine schedule as proposed in https://openreview.net/forum?id=-NEXDKk8gZ"""
    steps = timesteps + 1
    x = np.linspace(0, steps, steps)
    alphas_cumprod = np.cos(((x / steps) + s) / (1 + s) * np.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    betas_clipped = np.clip(betas, a_min=0, a_max=0.999)
    return torch.tensor(betas_clipped, dtype=dtype)


def linear_beta_schedule(timesteps, beta_start=1e-4, beta_end=2e-2, dtype=torch.float32):
    """Linear beta schedule."""
    betas = np.linspace(beta_start, beta_end, timesteps)
    return torch.tensor(betas, dtype=dtype)


def vp_beta_schedule(timesteps, dtype=torch.float32):
    """Variance preserving beta schedule."""
    t = np.arange(1, timesteps + 1)
    T = timesteps
    b_max = 10.
    b_min = 0.1
    alpha = np.exp(-b_min / T - 0.5 * (b_max - b_min) * (2 * t - 1) / T ** 2)
    betas = 1 - alpha
    return torch.tensor(betas, dtype=dtype)


# -----------------------------------------------------------------------------
# Loss functions
# -----------------------------------------------------------------------------

class WeightedLoss(nn.Module):
    """Base class for weighted loss functions."""
    def __init__(self):
        super().__init__()

    def forward(self, pred, targ, weights=1.0):
        """
        Args:
            pred: predictions [batch_size, action_dim]
            targ: targets [batch_size, action_dim]
            weights: sample weights [batch_size, 1] or scalar
        """
        loss = self._loss(pred, targ)
        weighted_loss = (loss * weights).mean()
        return weighted_loss


class WeightedL2(WeightedLoss):
    """Weighted L2 loss."""
    def _loss(self, pred, targ):
        return F.mse_loss(pred, targ, reduction='none')


def extract(a, t, x_shape):
    """Extract coefficients at specified timesteps and reshape for broadcasting."""
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))


# -----------------------------------------------------------------------------
# Main Diffusion Policy
# -----------------------------------------------------------------------------

class DiffusionPolicy(nn.Module):
    """
    DDPM policy over actions in [-1, 1], conditioned on latent states.
    """
    def __init__(
        self,
        latent_dim,
        action_dim,
        hidden_size=256,
        time_dim=32,
        beta_schedule='vp',
        n_timesteps=10,
        noise_ratio=1.0,
        loss_type='l2',
        clip_denoised=True,
        predict_epsilon=True,
        num_samples=16,
    ):
        super(DiffusionPolicy, self).__init__()

        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.model = DiffusionModel(latent_dim, action_dim, hidden_size, time_dim)

        # Diffusion hyperparameters
        self.noise_ratio = noise_ratio
        self.num_samples = num_samples
        self.n_timesteps = int(n_timesteps)
        self.clip_denoised = clip_denoised
        self.predict_epsilon = predict_epsilon

        # Beta schedule
        if beta_schedule == 'linear':
            betas = linear_beta_schedule(n_timesteps)
        elif beta_schedule == 'cosine':
            betas = cosine_beta_schedule(n_timesteps)
        elif beta_schedule == 'vp':
            betas = vp_beta_schedule(n_timesteps)
        else:
            raise ValueError(f"Unknown beta schedule: {beta_schedule}")

        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, axis=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]])

        # Register buffers for diffusion process
        self.register_buffer('betas', betas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)

        # Pre-computed values for diffusion q(x_t | x_{t-1})
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))
        self.register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1. / alphas_cumprod))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1. / alphas_cumprod - 1))

        # Pre-computed values for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        self.register_buffer('posterior_variance', posterior_variance)
        self.register_buffer(
            'posterior_log_variance_clipped',
            torch.log(torch.clamp(posterior_variance, min=1e-20))
        )
        self.register_buffer(
            'posterior_mean_coef1',
            betas * torch.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod)
        )
        self.register_buffer(
            'posterior_mean_coef2',
            (1. - alphas_cumprod_prev) * torch.sqrt(alphas) / (1. - alphas_cumprod)
        )

        # Loss function
        if loss_type == 'l2':
            self.loss_fn = WeightedL2()
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")

    def predict_start_from_noise(self, x_t, t, noise):
        """
        Predict x_0 from x_t and predicted noise.
        If predict_epsilon=True, model output is noise; otherwise it's x_0.
        """
        if self.predict_epsilon:
            return (
                extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t -
                extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
            )
        else:
            return noise

    def q_posterior(self, x_start, x_t, t):
        """Compute posterior q(x_{t-1} | x_t, x_0)."""
        posterior_mean = (
            extract(self.posterior_mean_coef1, t, x_t.shape) * x_start +
            extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = extract(
            self.posterior_log_variance_clipped, t, x_t.shape
        )
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def p_mean_variance(self, x, t, z):
        """
        Predict mean and variance for p(x_{t-1} | x_t).

        Args:
            x: noisy action at timestep t
            t: timestep
            z: latent state
        """
        noise_pred = self.model(x, t, z)
        x_recon = self.predict_start_from_noise(x, t=t, noise=noise_pred)

        if self.clip_denoised:
            x_recon.clamp_(-1., 1.)

        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(
            x_start=x_recon, x_t=x, t=t
        )
        return model_mean, posterior_variance, posterior_log_variance

    @torch.no_grad()
    def p_sample(self, x, t, z):
        """
        Sample x_{t-1} from p(x_{t-1} | x_t).

        Args:
            x: noisy action at timestep t [batch_size, action_dim]
            t: timestep [batch_size]
            z: latent state [batch_size, latent_dim]
        """
        b = x.shape[0]
        model_mean, _, model_log_variance = self.p_mean_variance(x=x, t=t, z=z)

        noise = torch.randn_like(x)
        # No noise when t == 0
        nonzero_mask = (1 - (t == 0).float()).reshape(b, *((1,) * (len(x.shape) - 1)))

        return model_mean + nonzero_mask * (0.5 * model_log_variance).exp() * noise * self.noise_ratio

    @torch.no_grad()
    def p_sample_loop(self, z, shape):
        """
        Full denoising loop to generate actions from noise.

        Args:
            z: latent state [batch_size, latent_dim]
            shape: shape of action tensor [batch_size, action_dim]
        """
        device = self.betas.device
        batch_size = shape[0]
        x = torch.randn(shape, device=device)

        for i in reversed(range(self.n_timesteps)):
            t = torch.full((batch_size,), i, device=device, dtype=torch.long)
            x = self.p_sample(x, t, z)

        return x

    @torch.no_grad()
    def sample(self, z, num_samples=None):
        """
        Sample actions from the diffusion policy.

        Args:
            z: latent state [..., latent_dim] - supports arbitrary batch dimensions
            num_samples: number of action samples per state (default: self.num_samples)

        Returns:
            actions: sampled actions [..., action_dim]
            info: additional information
        """
        if num_samples is None:
            num_samples = self.num_samples

        # Store original shape and flatten to 2D
        original_shape = z.shape[:-1]  # All dims except last
        z_flat = z.reshape(-1, z.shape[-1])  # [total_batch, latent_dim]
        batch_size = z_flat.shape[0]

        if num_samples == 1:
            # Single sample mode
            shape = (batch_size, self.action_dim)
            action = self.p_sample_loop(z_flat, shape)
            action.clamp_(-1., 1.)

            # Reshape back to original batch dimensions
            action = action.reshape(*original_shape, self.action_dim)

            info = TensorDict({
                "mean": action,
                "log_std": torch.zeros_like(action),
                "action_prob": torch.ones(*original_shape, 1, device=z.device),
                "entropy": torch.zeros(*original_shape, 1, device=z.device),
                "scaled_entropy": torch.zeros(*original_shape, 1, device=z.device),
            })
            return action, info
        else:
            # Multi-sample mode: returns the first sample of each state
            z_repeated = z_flat.repeat_interleave(num_samples, dim=0)
            shape = (batch_size * num_samples, self.action_dim)
            actions = self.p_sample_loop(z_repeated, shape)
            actions.clamp_(-1., 1.)

            action = actions[::num_samples]

            # Reshape back to original batch dimensions
            action = action.reshape(*original_shape, self.action_dim)

            info = TensorDict({
                "mean": action,
                "log_std": torch.zeros_like(action),
                "action_prob": torch.ones(*original_shape, 1, device=z.device),
                "entropy": torch.zeros(*original_shape, 1, device=z.device),
                "scaled_entropy": torch.zeros(*original_shape, 1, device=z.device),
            })
            return action, info

    def q_sample(self, x_start, t, noise=None):
        """
        Forward diffusion process: sample x_t from q(x_t | x_0).

        Args:
            x_start: clean action [batch_size, action_dim]
            t: timestep [batch_size]
            noise: optional pre-sampled noise
        """
        if noise is None:
            noise = torch.randn_like(x_start)

        sample = (
            extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
            extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )
        return sample

    def p_losses(self, x_start, z, t, weights=1.0):
        """
        Compute diffusion loss for a batch of clean actions.

        Args:
            x_start: clean actions [batch_size, action_dim]
            z: latent states [batch_size, latent_dim]
            t: timesteps [batch_size]
            weights: sample weights [batch_size, 1] or scalar
        """
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        x_recon = self.model(x_noisy, t, z)

        assert noise.shape == x_recon.shape

        if self.predict_epsilon:
            loss = self.loss_fn(x_recon, noise, weights)
        else:
            loss = self.loss_fn(x_recon, x_start, weights)

        return loss

    def loss(self, x, z, weights=1.0):
        """
        Compute loss for a batch of actions and latent states.

        Args:
            x: target actions [batch_size, action_dim]
            z: latent states [batch_size, latent_dim]
            weights: sample weights [batch_size, 1] or scalar
        """
        batch_size = len(x)
        t = torch.randint(0, self.n_timesteps, (batch_size,), device=x.device).long()
        return self.p_losses(x, z, t, weights)

    def forward(self, z):
        """
        Forward pass: sample actions from latent states.

        Args:
            z: latent state [batch_size, latent_dim]

        Returns:
            action: sampled actions [batch_size, action_dim]
            info: additional information
        """
        return self.sample(z)
