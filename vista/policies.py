"""VISTA and the flat recurrent baseline.

Both read the same observation of one sensor, a flat vector laid out as
    [ego token (12) | teammate tokens (N-1) x 7 | candidate tokens K x 19 | optional blocks]
and choose one of the K candidates (Phase I adds a hold action). The flat baseline feeds the whole vector to an MLP
and an LSTM and has one output per candidate slot. VISTA encodes every token on its own, lets the tokens attend to
each other, keeps an LSTM over the ego token and points at a candidate by comparing it with the LSTM state.

Parameter names are those of the trained checkpoints; module creation order is kept so a fixed seed gives the
same initial weights as the runs behind the paper.
"""
import numpy as np
import torch
from torch import nn
import pufferlib.models
from pufferlib.pytorch import layer_init

EGO, TEAMMATE, CANDIDATE = 12, 7, 19   # token sizes
OBSERVABLE = 12                        # candidate slot that flags an object the sensor can observe now
MESSAGE = 8                            # optional block after the candidates (regional degradation alerts)


def action_mask(obs, num_teammates, k, num_actions):
    """Selectable actions: the observable candidates, plus the hold action when there is one."""
    start = EGO + TEAMMATE * num_teammates
    cand = obs[:, start:start + k * CANDIDATE].view(obs.shape[0], k, CANDIDATE)
    mask = cand[:, :, OBSERVABLE] > 0.5
    if num_actions == k + 1:
        mask = torch.cat([mask, torch.ones(obs.shape[0], 1, dtype=torch.bool, device=obs.device)], dim=1)
    return mask


class OrbitalEyesFlatPolicy(nn.Module):
    """Flat baseline: the whole observation through a two-layer MLP, one output per candidate slot."""

    def __init__(self, env, hidden_size=128, num_agents=1, rso_top_k=30, mask_actions=True, **kwargs):
        super().__init__()
        self.hidden_size = hidden_size
        self.is_continuous = False
        self.num_teammates = num_agents - 1
        self.rso_top_k = rso_top_k
        self.mask_actions = bool(mask_actions)
        self._action_mask = None
        num_obs = int(np.prod(env.single_observation_space.shape))
        self.encoder = nn.Sequential(
            layer_init(nn.Linear(num_obs, hidden_size)), nn.GELU(),
            layer_init(nn.Linear(hidden_size, hidden_size)), nn.GELU())
        self.actor = layer_init(nn.Linear(hidden_size, env.single_action_space.n), std=0.01)
        self.value = layer_init(nn.Linear(hidden_size, 1), std=1)

    def forward(self, observations, state=None):
        return self.decode_actions(self.encode_observations(observations, state), state)

    forward_eval = forward

    def encode_observations(self, observations, state=None):
        obs = observations.view(observations.shape[0], -1).float()
        self._action_mask = (action_mask(obs, self.num_teammates, self.rso_top_k, self.actor.out_features)
                             if self.mask_actions else None)
        return self.encoder(obs)

    def decode_actions(self, hidden, state=None):
        logits = self.actor(hidden)
        if self._action_mask is not None:
            logits = logits.masked_fill(~self._action_mask, -1e9)
        return logits, self.value(hidden)


class OrbitalEyesFlatRecurrent(pufferlib.models.LSTMWrapper):
    """LSTM around the flat baseline; its input and hidden sizes equal the MLP width (`auto` in the configs)."""

    def __init__(self, env, policy, input_size='auto', hidden_size='auto', **kwargs):
        size = int(policy.hidden_size)
        if input_size not in ('auto', size) or hidden_size not in ('auto', size):
            raise ValueError('rnn.input_size and rnn.hidden_size must equal policy.hidden_size (use auto)')
        super().__init__(env, policy, size, size)


class PoolMixLayer(nn.Module):
    """Ablation of the transformer layer: every token receives the projected mean of all tokens instead of an
    attention-weighted sum (a DeepSets layer), with the same residual and feed-forward structure."""

    def __init__(self, d_model, dim_feedforward):
        super().__init__()
        self.value_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        pooled = self.out_proj(self.value_proj(x).mean(dim=1, keepdim=True))
        x = self.norm1(x + pooled.expand_as(x))
        return self.norm2(x + self.linear2(torch.relu(self.linear1(x))))


class OrbitalEyesGraphAttention(nn.Module):
    """VISTA: typed token encoders, self-attention and a pointer over the candidates.

    The ablations of the paper switch one part each:
        mixer='pool'          mean pooling instead of self-attention
        head='categorical'    one output per candidate slot instead of the pointer
        use_teammates=False   no teammate tokens
    Without an LSTM (rnn_name = None in the config) forward() is used directly.
    empty_slots=True (set by the config when env rso_top_k_min > 0): candidate slots left empty, all-zero tokens of
    an episode that shows fewer candidates than the observation holds, are left out of the attention and the pointer.
    """

    def __init__(self, env, num_agents=5, rso_top_k=30, d_model=64, nhead=4, transformer_num_layers=2,
                 hidden_size=128, mask_actions=False, mixer='attention', head='pointer', use_teammates=True,
                 empty_slots=False, **kwargs):
        super().__init__()
        if mixer not in ('attention', 'pool') or head not in ('pointer', 'categorical'):
            raise ValueError(f'unknown mixer {mixer!r} or head {head!r}')
        self.hidden_size = hidden_size
        self.is_continuous = False
        self.d_model = d_model
        self.rso_top_k = rso_top_k
        self.mask_actions = bool(mask_actions)
        self._action_mask = None
        self.mixer, self.head = mixer, head
        self.use_teammates = bool(use_teammates)
        self.empty_slots = bool(empty_slots)
        self._empty = None
        self.num_teammates = num_agents - 1

        self.self_encoder = nn.Sequential(layer_init(nn.Linear(EGO, d_model)), nn.GELU())
        self.agent_encoder = nn.Sequential(layer_init(nn.Linear(TEAMMATE, d_model)), nn.GELU())
        self.rso_encoder = nn.Sequential(layer_init(nn.Linear(CANDIDATE, d_model)), nn.GELU())
        self.type_embed = nn.Embedding(3, d_model)   # ego, teammate, candidate

        # An 8-value message block after the candidates (regional degradation alerts) becomes one more token
        # with its own type vector. The parameters keep the name of the first test that used the block.
        base = EGO + self.num_teammates * TEAMMATE + rso_top_k * CANDIDATE
        extra = int(env.single_observation_space.shape[0]) - base
        if extra not in (0, MESSAGE):
            raise ValueError(f'observation has {extra} unexpected values after the candidate tokens')
        self.use_message = extra == MESSAGE
        if self.use_message:
            self.cue_encoder = nn.Sequential(layer_init(nn.Linear(MESSAGE, d_model)), nn.GELU())
            self.cue_type = nn.Parameter(torch.zeros(d_model))

        if mixer == 'attention':
            layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
                                               batch_first=True, dropout=0.0)
            self.transformer = nn.TransformerEncoder(layer, num_layers=transformer_num_layers)
        else:
            self.pool_mixer = nn.Sequential(*[PoolMixLayer(d_model, d_model * 4)
                                              for _ in range(transformer_num_layers)])
        self.proj = layer_init(nn.Linear(d_model, hidden_size))   # ego token -> recurrent input

        num_actions = int(env.single_action_space.n)
        if num_actions not in (rso_top_k, rso_top_k + 1):
            raise ValueError(f'expected K or K+1 actions, got {num_actions} for K={rso_top_k}')
        self.has_hold = num_actions == rso_top_k + 1
        if head == 'pointer':
            self.pointer_query = nn.Linear(hidden_size, d_model)
            self.pointer_key = nn.Linear(d_model, d_model)
            if self.has_hold:
                self.noop_head = layer_init(nn.Linear(hidden_size, 1), std=0.01)
        else:
            self.slot_head = layer_init(nn.Linear(hidden_size, num_actions), std=0.01)
        self.value = layer_init(nn.Linear(hidden_size, 1), std=1)
        self._candidates = None

    def forward(self, observations, state=None):
        return self.decode_actions(self.encode_observations(observations, state), state)

    forward_eval = forward

    def encode_observations(self, observations, state=None):
        """Encode and mix the tokens. Returns the ego token for the LSTM and keeps the candidate tokens for the
        pointer."""
        B = observations.shape[0]
        obs = observations.view(B, -1).float()
        n_tm, k = self.num_teammates, self.rso_top_k
        ego = obs[:, :EGO]
        mates = obs[:, EGO:EGO + n_tm * TEAMMATE].view(B, n_tm, TEAMMATE)
        start = EGO + n_tm * TEAMMATE
        cand = obs[:, start:start + k * CANDIDATE].view(B, k, CANDIDATE)
        if self.mask_actions:
            self._action_mask = action_mask(obs, n_tm, k, k + int(self.has_hold))

        ego_tok = self.self_encoder(ego).unsqueeze(1) + self.type_embed.weight[0]
        mate_tok = self.agent_encoder(mates) + self.type_embed.weight[1]
        cand_tok = self.rso_encoder(cand) + self.type_embed.weight[2]

        parts = [ego_tok, mate_tok, cand_tok] if self.use_teammates else [ego_tok, cand_tok]
        first = 1 + (n_tm if self.use_teammates else 0)
        if self.use_message:   # last, so the candidates keep their positions
            message = obs[:, start + k * CANDIDATE:start + k * CANDIDATE + MESSAGE]
            parts.append((self.cue_encoder(message) + self.cue_type).unsqueeze(1))
        tokens = torch.cat(parts, dim=1)
        self._tokens = tokens   # read by the evaluator's recorder (attention weights)
        padding = None
        if self.empty_slots:
            self._empty = (cand == 0).all(dim=-1)
            padding = torch.zeros(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
            padding[:, first:first + k] = self._empty
        if self.mixer == 'attention':
            hidden = self.transformer(tokens, src_key_padding_mask=padding)
        else:
            hidden = self.pool_mixer(tokens)
        self._candidates = hidden[:, first:first + k, :]
        return self.proj(hidden[:, 0, :])

    def decode_actions(self, hidden, state=None):
        """Scaled dot product between the recurrent state and every candidate (plus the hold logit), masked."""
        if self.head == 'pointer':
            query = self.pointer_query(hidden).unsqueeze(1)
            keys = self.pointer_key(self._candidates)
            logits = torch.bmm(query, keys.transpose(1, 2)).squeeze(1) / (self.d_model ** 0.5)
            if self.has_hold:
                logits = torch.cat([logits, self.noop_head(hidden)], dim=1)
        else:
            logits = self.slot_head(hidden)
        if self._action_mask is not None:
            logits = logits.masked_fill(~self._action_mask, -1e9)
        if self._empty is not None:
            hold = self._empty.new_zeros(self._empty.shape[0], logits.shape[1] - self._empty.shape[1])
            logits = logits.masked_fill(torch.cat([self._empty, hold], dim=1), -1e9)
        return logits, self.value(hidden)


class OrbitalEyesGraphAttentionLSTM(pufferlib.models.LSTMWrapper):
    """LSTM around VISTA; input_size must equal the policy's hidden_size."""

    def __init__(self, env, policy, input_size=128, hidden_size=128):
        super().__init__(env, policy, input_size, hidden_size)
