import math as pymath

import torch
import torch.nn.functional as F

from common import math
from common.scale import RunningScale
from common.world_model import WorldModel
from tensordict import TensorDict


class DPMPC(torch.nn.Module):
	"""
	DPMPC agent: TD-MPC2/BMPC-style MPPI planning with a diffusion policy prior that is
	trained by advantage-weighted regression onto MPC plans stored in the replay buffer.
	Single-task only; supports both state and pixel observations.
	"""

	def __init__(self, cfg):
		super().__init__()
		self.cfg = cfg
		self.device = torch.device('cuda:0')
		self.model = WorldModel(cfg).to(self.device)
		self.optim = torch.optim.Adam([
			{'params': self.model._encoder.parameters(), 'lr': self.cfg.lr*self.cfg.enc_lr_scale},
			{'params': self.model._dynamics.parameters()},
			{'params': self.model._reward.parameters()},
			{'params': self.model._Qs.parameters()},
			{'params': self.model._task_emb.parameters() if self.cfg.multitask else []
			 }
		], lr=self.cfg.lr, capturable=True)
		self.pi_optim = torch.optim.Adam(self.model._pi.parameters(), lr=self.cfg.diffusion_lr, eps=1e-5)
		self.model.eval()
		self.scale = RunningScale(cfg)
		self.log_wmax = pymath.log(self.cfg.weight_clamp_max)
		self.cfg.iterations += 2*int(cfg.action_dim >= 20) # Heuristic for large action spaces
		self.discount = torch.tensor(
			[self._get_discount(ep_len) for ep_len in cfg.episode_lengths], device='cuda:0'
		) if self.cfg.multitask else self._get_discount(cfg.episode_length)
		self._prev_mean = torch.nn.Buffer(torch.zeros(1, self.cfg.horizon, self.cfg.action_dim, device=self.device))
		if cfg.compile:
			print('Compiling update function with torch.compile...')
			self._update = torch.compile(self._update, mode="reduce-overhead")
		self.update_count = 0

	@property
	def plan(self):
		_plan_val = getattr(self, "_plan_val", None)
		if _plan_val is not None:
			return _plan_val
		if self.cfg.compile:
			plan = torch.compile(self._plan, mode="reduce-overhead")
		else:
			plan = self._plan
		self._plan_val = plan
		return self._plan_val

	def _get_discount(self, episode_length):
		"""
		Returns discount factor for a given episode length.
		Simple heuristic that scales discount linearly with episode length.
		Default values should work well for most tasks, but can be changed as needed.

		Args:
			episode_length (int): Length of the episode. Assumes episodes are of fixed length.

		Returns:
			float: Discount factor for the task.
		"""
		frac = episode_length/self.cfg.discount_denom
		return min(max((frac-1)/(frac), self.cfg.discount_min), self.cfg.discount_max)

	def save(self, fp):
		"""
		Save state dict of the agent to filepath.

		Args:
			fp (str): Filepath to save state dict to.
		"""
		torch.save({"model": self.model.state_dict()}, fp)

	def load(self, fp):
		"""
		Load a saved state dict from filepath (or dictionary) into current agent.

		Args:
			fp (str or dict): Filepath or state dict to load.
		"""
		state_dict = fp if isinstance(fp, dict) else torch.load(fp, map_location=torch.get_default_device())
		state_dict = state_dict["model"] if "model" in state_dict else state_dict
		self.model.load_state_dict(state_dict)
		return

	@torch.no_grad()
	def act(self, obs, t0=False, eval_mode=False, task=None):
		"""
		Select an action by planning in the latent space of the world model.

		Args:
			obs (torch.Tensor): Observation from the environment.
			t0 (bool): Whether this is the first observation in the episode.
			eval_mode (bool): Whether to use the mean of the action distribution.
			task (int): Task index (only used for multi-task experiments).

		Returns:
			torch.Tensor: Action to take in the environment.
			TensorDict: Planned info.
		"""
		obs = obs.to(self.device, non_blocking=True).unsqueeze(0)
		if task is not None:
			task = torch.tensor([task], device=self.device)
		if self.cfg.mpc:
			action, plan_info = self.plan(obs, batch_size=1, t0=t0, eval_mode=eval_mode, task=task, horizon=self.cfg.horizon)
			return action[0].cpu(), plan_info.cpu()
		z = self.model.encode(obs, task)
		if eval_mode:
			action = self._select_action_by_q(z, task)
		else:
			action, _ = self.model.pi(z, task)
		return action[0].cpu(), None

	@torch.no_grad()
	def _estimate_value(self, z, actions, task, horizon):
		"""Estimate value of a trajectory starting at latent state z and executing given actions."""
		G, discount = 0, 1
		for t in range(horizon):
			reward = math.two_hot_inv(self.model.reward(z, actions[:, t], task), self.cfg)
			z = self.model.next(z, actions[:, t], task)
			G = G + discount * reward
			discount_update = self.discount[torch.tensor(task)] if self.cfg.multitask else self.discount
			discount = discount * discount_update
		if self.cfg.use_v_instead_q:
			return G + discount * self.model.V(z, task, return_type="avg")
		else:
			action, _ = self.model.pi(z, task)
			return G + discount * self.model.Q(z, action, task, return_type='avg')

	@torch.no_grad()
	def _plan(self, obs, batch_size, t0=False, eval_mode=False, task=None, horizon=None, update_prev_mean=True, reanalyze=False):
		"""
		Plan a batched sequence of actions using the learned world model.

		The batched implementation follows the vectorized_env branch of TD-MPC2.

		Args:
			obs (torch.Tensor): observation from which to plan.
			batch_size (int): observation's batch size.
			t0 (bool): Whether this is the first observation in the episode.
			eval_mode (bool): Whether to use the mean of the action distribution.
			task (Torch.Tensor): Task index (only used for multi-task experiments).
			horizon (int): Planning horizon.
			update_prev_mean (bool): Whether to store the final mean for warm-starting the next step
				(False when planning a batch of buffer states during reanalyze).
			reanalyze (bool): Whether this plan is a reanalyze of buffer states.

		Returns:
			torch.Tensor: Action to take in the environment.
			TensorDict: The executed elite's value and the expert action distribution [mean, std].
		"""
		# Sample policy trajectories
		z = self.model.encode(obs, task)
		if self.cfg.num_pi_trajs > 0:
			pi_actions = torch.empty(batch_size, horizon, self.cfg.num_pi_trajs, self.cfg.action_dim, device=self.device)
			_z = z.unsqueeze(1).repeat(1, self.cfg.num_pi_trajs, 1)
			for t in range(horizon-1):
				pi_actions[:,t], _ = self.model.pi(_z, task, expl=reanalyze)
				_z = self.model.next(_z, pi_actions[:,t], task)
			pi_actions[:,-1], _ = self.model.pi(_z, task, expl=reanalyze)

		# Initialize state and parameters
		z = z.unsqueeze(1).repeat(1, self.cfg.num_samples, 1)
		mean = torch.zeros(batch_size, horizon, self.cfg.action_dim, device=self.device)
		std = self.cfg.max_std*torch.ones(batch_size, horizon, self.cfg.action_dim, device=self.device)
		if not t0:
			mean[:, :-1] = self._prev_mean[:, 1:]
		actions = torch.empty(batch_size, horizon, self.cfg.num_samples, self.cfg.action_dim, device=self.device)
		if self.cfg.num_pi_trajs > 0:
			actions[:, :, :self.cfg.num_pi_trajs] = pi_actions
	
		# Iterate MPPI
		for _ in range(self.cfg.iterations):

			# Sample actions
			r = torch.randn(batch_size, horizon, self.cfg.num_samples-self.cfg.num_pi_trajs, self.cfg.action_dim, device=std.device)
			actions_sample = mean.unsqueeze(2) + std.unsqueeze(2) * r
			actions_sample = actions_sample.clamp(-1, 1)
			actions[:, :, self.cfg.num_pi_trajs:] = actions_sample
			if self.cfg.multitask:
				actions = actions * self.model._action_masks[task]

			# Compute elite actions
			value = self._estimate_value(z, actions, task, horizon).nan_to_num(0)
			elite_idxs = torch.topk(value.squeeze(2), self.cfg.num_elites, dim=1).indices
			elite_value = torch.gather(value, 1, elite_idxs.unsqueeze(2))
			elite_actions = torch.gather(actions, 2, elite_idxs.unsqueeze(1).unsqueeze(3).expand(-1, horizon, -1, self.cfg.action_dim))

			# Update parameters
			max_value = elite_value.max(1).values
			score = torch.exp(self.cfg.temperature*(elite_value - max_value.unsqueeze(1)))
			score = (score / score.sum(1, keepdim=True))
			mean = (score.unsqueeze(1) * elite_actions).sum(2) / (score.sum(1, keepdim=True) + 1e-9)
			std = ((score.unsqueeze(1) * (elite_actions - mean.unsqueeze(2)) ** 2).sum(2) / (score.sum(1, keepdim=True) + 1e-9)).sqrt()
			std = std.clamp(self.cfg.min_std, self.cfg.max_std)
			if self.cfg.multitask:
				mean = mean * self.model._action_masks[task]
				std = std * self.model._action_masks[task]

		# Select action
		rand_idx = math.gumbel_softmax_sample(score.squeeze(2), dim=1)  # compatible with CUDA graphs
		actions = elite_actions[torch.arange(batch_size), :, rand_idx]
		action_value = elite_value[torch.arange(batch_size), rand_idx]
		action_dist = torch.cat([actions[:,0],std[:,0]], dim=-1)
		action, std = actions[:, 0], std[:, 0]
		if not eval_mode:
			action = action + std * torch.randn(self.cfg.action_dim, device=std.device)
		if update_prev_mean:
			self._prev_mean.copy_(mean)
		info = TensorDict({"action_value": action_value, "action_dist": action_dist})
		return action.clamp(-1, 1), info

	@torch.no_grad()
	def _select_action_by_q(self, z, task, num_samples=32):
		"""Sample `num_samples` actions from the policy prior and return the one with the highest Q(s,a) = r + γV(s')."""
		z_repeated = z.repeat_interleave(num_samples, dim=0)  # [num_samples, latent_dim]
		actions, _ = self.model.pi(z_repeated, task)  # [num_samples, action_dim]

		next_z = self.model.next(z_repeated, actions, task)
		reward_logits = self.model.reward(z_repeated, actions, task)
		rewards = math.two_hot_inv(reward_logits, self.cfg)
		next_values = self.model.V(next_z, task, return_type='avg', target=False, detach=False)
		discount = self.discount[task].unsqueeze(-1) if self.cfg.multitask else self.discount
		q_values = rewards + discount * next_values  # [num_samples, 1]

		best_idx = q_values.squeeze(-1).argmax()
		return actions[best_idx].unsqueeze(0)  # [1, action_dim]

	def update_pi(self, zs, expert_action_dist, task):
		"""
		Update the diffusion policy by advantage-weighted regression onto actions sampled
		from the expert Gaussian produced by MPC.

		Args:
			zs (torch.Tensor): Sequence of latent states [horizon+1, batch_size, latent_dim].
			expert_action_dist (torch.Tensor): Expert action distribution [horizon, batch_size, 2*action_dim]
				where first half is mean and second half is std.
			task (torch.Tensor): Task index (only used for multi-task experiments).

		Returns:
			TensorDict: Loss and training statistics.
		"""
		mean, std = expert_action_dist.chunk(2, dim=-1)
		std = std.clamp(self.cfg.min_std, self.cfg.max_std)

		# Sample target actions: [horizon, batch_size, num_samples, action_dim]
		num_samples = self.cfg.diffusion_train_samples
		eps = torch.randn(zs.shape[0]-1, zs.shape[1], num_samples, self.cfg.action_dim, device=self.device)
		expert_actions = mean.unsqueeze(2) + std.unsqueeze(2) * eps
		expert_actions = expert_actions.clamp(-1, 1)

		expert_actions_flat = expert_actions.reshape(-1, self.cfg.action_dim)
		zs_repeated = zs[:-1].unsqueeze(2).repeat(1, 1, num_samples, 1)
		zs_flat = zs_repeated.reshape(-1, self.cfg.latent_dim)

		# Advantage weights for each (state, action) pair
		if self.cfg.use_weight_reg:
			weights, weight_stats = self._compute_q_based_weights(zs_flat, expert_actions_flat, task, num_samples)
		else:
			weights = torch.ones(zs_flat.shape[0], 1, device=self.device)
			weight_stats = {}

		# Temporal decay rho^t over the sampled subsequence
		horizon = zs.shape[0] - 1
		batch_size = zs.shape[1]
		rho = torch.pow(self.cfg.rho, torch.arange(horizon, device=self.device))
		rho = rho.view(horizon, 1, 1, 1).expand(horizon, batch_size, num_samples, 1).reshape(-1, 1)
		weights = weights * rho

		if self.cfg.multitask:
			zs_flat = self.model.task_emb(zs_flat, task)

		# Weighted denoising loss
		pi_loss = self.model._pi.loss(expert_actions_flat, zs_flat, weights=weights)

		pi_loss.backward()
		pi_grad_norm = torch.nn.utils.clip_grad_norm_(self.model._pi.parameters(), self.cfg.policy_grad_clip_norm)
		self.pi_optim.step()
		self.pi_optim.zero_grad(set_to_none=True)

		info = TensorDict({
			"pi_loss": pi_loss,
			"pi_grad_norm": pi_grad_norm,
		})
		info.update(weight_stats)  # filtered to every `weight_stats_log_freq` updates in update()
		return info

	@torch.no_grad()
	def _compute_q_based_weights(self, zs_flat, expert_actions_flat, task, num_samples):
		"""
		Compute advantage weights for diffusion policy training:
		w = min(exp(A(s,a) / weight_beta), weight_clamp_max), where A(s,a) = r + γV(s') - V(s)
		is normalized by a running scale.

		Args:
			zs_flat (torch.Tensor): Flattened latent states without task embedding [N, latent_dim].
			expert_actions_flat (torch.Tensor): Flattened expert actions [N, action_dim].
			task (torch.Tensor): Task index (only used for multi-task experiments).
			num_samples (int): Number of action samples per state (e.g., 20).

		Returns:
			tuple: (weights, stats_dict)
				- weights (torch.Tensor): Weights for each sample [N, 1].
				- stats_dict (dict): Dictionary containing statistics for logging.
		"""
		next_z = self.model.next(zs_flat, expert_actions_flat, task)
		reward_logits = self.model.reward(zs_flat, expert_actions_flat, task)
		rewards = math.two_hot_inv(reward_logits, self.cfg)
		next_values = self.model.V(next_z, task, return_type='avg', target=False, detach=False)
		discount = self.discount[task].unsqueeze(-1) if self.cfg.multitask else self.discount
		q_values = rewards + discount * next_values
		state_values = self.model.V(zs_flat, task, return_type='avg', target=False, detach=False)
		advantages = q_values - state_values

		# running scale normalization (scale only, no offset)
		advantages = self.scale(advantages, update=True)

		# Clamping the exponent at ln(weight_clamp_max) avoids float32 overflow for small beta
		weights = torch.exp(torch.clamp(advantages / self.cfg.weight_beta, max=self.log_wmax))
		assert torch.isfinite(weights).all(), "weights are not finite"
		weights = torch.clamp(weights, min=0.0, max=self.cfg.weight_clamp_max)
		if weights.dim() == 1:
			weights = weights.unsqueeze(-1)

		# Per-state statistics over the sampled actions, for logging
		num_states = q_values.shape[0] // num_samples
		q_values_reshaped = q_values.reshape(num_states, num_samples)
		advantages_reshaped = advantages.reshape(num_states, num_samples)

		stats = {
			# Weight statistics
			"weight_mean": weights.mean(),
			"weight_std": weights.std(),
			"weight_min": weights.min(),
			"weight_max": weights.max(),
			# Q-value statistics per state
			"q_mean_per_state": q_values_reshaped.mean(dim=1).mean(),
			"q_std_per_state": q_values_reshaped.std(dim=1).mean(),
			# Advantage statistics per state
			"adv_mean_per_state": advantages_reshaped.mean(dim=1).mean(),
			"adv_std_per_state": advantages_reshaped.std(dim=1).mean(),
			# Overall Q and advantage statistics
			"q_mean": q_values.mean(),
			"q_std": q_values.std(),
			"adv_mean": advantages.mean(),
			"adv_std": advantages.std(),
			"adv_min": advantages.min(),
			"adv_max": advantages.max(),
			"adv_running_scale": self.scale.value.squeeze(),
			# State value statistics
			"state_value_mean": state_values.mean(),
			"state_value_std": state_values.std(),
		}
		return weights, stats

	@torch.no_grad()
	def _td_target_Q(self, next_z, reward, task):
		"""
		Compute the TD-target from a reward and the observation at the following time step.

		Args:
			next_z (torch.Tensor): Latent state at the following time step.
			reward (torch.Tensor): Reward at the current time step.
			task (torch.Tensor): Task index (only used for multi-task experiments).

		Returns:
			torch.Tensor: TD-target.
		"""
		action, _ = self.model.pi(next_z, task)
		discount = self.discount[task].unsqueeze(-1) if self.cfg.multitask else self.discount
		return reward + discount * self.model.Q(next_z, action, task, return_type='avg', target=True)

	@torch.no_grad()
	def _td_target_V(self, zs, task):
		"""
		Compute the model-based TD-target for V: a `td_horizon`-step policy rollout in the
		learned model, bootstrapped with the target V.

		Args:
			zs (torch.Tensor): Latent state from observation.
			task (torch.Tensor): Task index (only used for multi-task experiments).

		Returns:
			torch.Tensor: TD-target.
		"""
		Gs, discount = 0, 1
		zs_ = zs.clone()
		for _ in range(self.cfg.td_horizon):
			actions, _ = self.model.pi(zs_, task)
			rewards = math.two_hot_inv(self.model.reward(zs_, actions, task), self.cfg)
			zs_ = self.model.next(zs_, actions, task)
			Gs += discount * rewards
			discount_update = self.discount[torch.tensor(task)] if self.cfg.multitask else self.discount
			discount = discount * discount_update
		td_target = Gs + discount * self.model.V(zs_, task, return_type="avg", target=True)
		return td_target

	def _update(self, obs, action, reward, expert_action_dist, task=None, pretrain=False):
		# Compute targets
		with torch.no_grad():
			true_zs = self.model.encode(obs, task) # latent from real obs
			next_z = true_zs[1:]
			if self.cfg.use_v_instead_q:
				td_targets = self._td_target_V(true_zs[:-1], task)
			else:
				td_targets = self._td_target_Q(next_z, reward, task)

		# Prepare for update
		self.model.train()

		# Latent rollout
		zs = torch.empty(self.cfg.horizon+1, self.cfg.batch_size, self.cfg.latent_dim, device=self.device)
		z = self.model.encode(obs[0], task)
		zs[0] = z
		consistency_loss = 0
		for t, (_action, _next_z) in enumerate(zip(action.unbind(0), next_z.unbind(0))):
			z = self.model.next(z, _action, task)
			consistency_loss = consistency_loss + F.mse_loss(z, _next_z) * self.cfg.rho**t
			zs[t+1] = z

		# Predictions
		_zs = zs[:-1]
		if self.cfg.use_v_instead_q:
			qs = self.model.V(_zs, task, return_type='all')
		else:
			qs = self.model.Q(_zs, action, task, return_type='all')
		reward_preds = self.model.reward(_zs, action, task)

		# Compute losses
		reward_loss, value_loss = 0, 0
		for t, (rew_pred_unbind, rew_unbind, td_targets_unbind, qs_unbind) in enumerate(zip(reward_preds.unbind(0), reward.unbind(0), td_targets.unbind(0), qs.unbind(1))):
			reward_loss = reward_loss + math.soft_ce(rew_pred_unbind, rew_unbind, self.cfg).mean() * self.cfg.rho**t
			for _, qs_unbind_unbind in enumerate(qs_unbind.unbind(0)):
				value_loss = value_loss + math.soft_ce(qs_unbind_unbind, td_targets_unbind, self.cfg).mean() * self.cfg.rho**t

		consistency_loss = consistency_loss / self.cfg.horizon
		reward_loss = reward_loss / self.cfg.horizon
		value_loss = value_loss / (self.cfg.horizon * self.cfg.num_q)
		total_loss = (
			self.cfg.consistency_coef * consistency_loss +
			self.cfg.reward_coef * reward_loss +
			self.cfg.value_coef * value_loss
		)

		# Update model
		total_loss.backward()
		grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.model_grad_clip_norm)
		self.optim.step()
		self.optim.zero_grad(set_to_none=True)

		# Collect training statistics
		info = TensorDict({
			"consistency_loss": consistency_loss,
			"reward_loss": reward_loss,
			"value_loss": value_loss,
			"total_loss": total_loss,
			"grad_norm": grad_norm,
		})

		# Update policy
		if not pretrain:
			pi_info = self.update_pi(zs.detach(), expert_action_dist, task)
			info.update(pi_info)

		# Update target Q-functions
		self.model.soft_update_target_Q()
		self.model.eval()

		return {k: v.detach().clone().mean().item() for k, v in info.items()}

	def update(self, buffer, pretrain=False):
		"""
		Main update function. Corresponds to one iteration of model learning.

		For every sampled transition, the expert target is drawn uniformly from the filled
		slots of its expert-distribution deque (N(0, 1) if no slot is filled, e.g. seed data).
		Every `reanalyze_interval` updates, the first `reanalyze_batch_size` subsequences are
		re-planned and their newest targets are used directly.

		Args:
			buffer (common.buffer.Buffer): Replay buffer.
			pretrain (bool): World-model pretraining on seed data (no policy update or reanalyze).

		Returns:
			dict: Dictionary of training statistics.
		"""
		obs, action, reward, task, info = buffer.sample()
		N = self.cfg.num_experts
		keys = ["expert_action_dist"] + [f"expert_action_dist_{i+1}" for i in range(1, N)]
		# Deque slots, newest first: [N, H, B, 2*action_dim]
		slots = torch.stack([info[k] for k in keys], dim=0)
		means, stds = slots.chunk(2, dim=-1)  # each [N, H, B, action_dim]

		# Slot validity is per transition: neighbouring states of one subsequence
		# can have different deque occupancy.
		slot_valid = ~torch.isnan(slots).any(dim=-1)  # [N, H, B]

		# Sample a valid slot independently for every (h, b)
		_, H, B, A = means.shape
		slot_weights = slot_valid.float().permute(1, 2, 0).reshape(H*B, N)  # [H*B, N]
		all_invalid = slot_weights.sum(dim=1) == 0  # [H*B]
		slot_weights[all_invalid] = 1.0  # keep multinomial well-defined; handled by the fallback below
		chosen = torch.multinomial(slot_weights, num_samples=1).view(H, B)  # [H, B]

		idx = chosen.view(1, H, B, 1).expand(1, H, B, A)
		mean = means.gather(0, idx).squeeze(0)
		std  = stds.gather(0, idx).squeeze(0)

		# No filled slot (e.g. seed-step transitions): fall back to N(0, 1)
		nan_idx = torch.isnan(mean)
		mean[nan_idx] = torch.zeros_like(action[nan_idx])
		std[nan_idx] = torch.ones_like(action[nan_idx])
		expert_action_dist = torch.cat([mean, std], dim=-1)

		# Lazy reanalyze
		if not pretrain:
			self.update_count += 1
			if (self.cfg.reanalyze_interval > 0) and (self.update_count % self.cfg.reanalyze_interval == 0):
				reanalyzed_action_dist = self.reanalyze(buffer, obs, task, info["index"])
				expert_action_dist[:,:self.cfg.reanalyze_batch_size] = reanalyzed_action_dist

		kwargs = {"pretrain": pretrain}
		if task is not None:
			kwargs["task"] = task
		torch.compiler.cudagraph_mark_step_begin()
		metrics = self._update(obs, action, reward, expert_action_dist, **kwargs)

		# Log weight/Q/advantage statistics only every `weight_stats_log_freq` updates
		log_freq = getattr(self.cfg, 'weight_stats_log_freq', 100)
		if not pretrain and (self.update_count % log_freq != 0):
			weight_stat_keys = [
				"weight_mean", "weight_std", "weight_min", "weight_max",
				"q_mean_per_state", "q_std_per_state",
				"adv_mean_per_state", "adv_std_per_state",
				"q_mean", "q_std", "adv_mean", "adv_std", "adv_min", "adv_max",
				"state_value_mean", "state_value_std"
			]
			for key in weight_stat_keys:
				if key in metrics:
					del metrics[key]

		return metrics

	@torch.no_grad()
	def reanalyze(self, buffer, obs, task, index):
		"""
		Lazy reanalyze: re-plan the first `reanalyze_batch_size` sampled subsequences with the
		current model. Each new expert distribution is pushed to the front of its transition's
		FIFO deque of `num_experts` slots, and the oldest slot is dropped.
		"""
		self.model.eval()
		N = self.cfg.num_experts
		H, Br = self.cfg.horizon, self.cfg.reanalyze_batch_size

		obs_ = obs[:-1,:Br].reshape(H*Br, *obs.shape[2:])
		torch.compiler.cudagraph_mark_step_begin()
		_, plan_info = self.plan(obs_, H*Br, t0=True, task=task, horizon=self.cfg.reanalyze_horizon,
			update_prev_mean=False, reanalyze=True)

		# Write the new plans back to the buffer
		index_list = index[1:, :Br].flatten().tolist()
		storage = buffer._buffer._storage._storage
		device = buffer._buffer._storage.device
		keys = ["expert_action_dist"] + [f"expert_action_dist_{i+1}" for i in range(1, N)]
		with buffer._buffer._replay_lock:
			# Shift slot i -> i+1 (the oldest is dropped) and write the newest plan into slot 1
			for i in range(N-1, 0, -1):
				storage[keys[i]][index_list] = storage[keys[i-1]][index_list]
			storage[keys[0]][index_list] = plan_info["action_dist"].to(device)
			storage['expert_value'][index_list] = plan_info["action_value"].flatten().to(device)

		self.model.train()
		return plan_info["action_dist"].view(H, Br, -1)
