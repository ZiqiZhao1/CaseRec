


import math
import logging

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence

logger = logging.getLogger(__name__)

import numpy as np


class Seq2SeqEncoder(nn.Module):

    def __init__(self, vocab_size, embed_size, num_hiddens, num_layers,
                 dropout=0., behaviour_size=2, **kwargs):
        super(Seq2SeqEncoder, self).__init__(**kwargs)
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.rnn = nn.GRU(embed_size, num_hiddens, num_layers,
                          dropout=dropout, batch_first=True)
        self.behaviour_embedding = nn.Embedding(behaviour_size, embed_size)

    def forward(self, X, seq_len, behaviours, *args):
        X = self.embedding(X)
        behaviour_embd = self.behaviour_embedding(behaviours)
        X = X + behaviour_embd
        seq_len[seq_len == 0] = 1
        seq_len = seq_len.to('cpu')
        packed_embedded = pack_padded_sequence(X, lengths=seq_len, batch_first=True, enforce_sorted=False)
        output, state = self.rnn(packed_embedded)
        return output, state


class GELU(nn.Module):
    def forward(self, input):
        return F.gelu(input)


class GPTConfig:
    embd_pdrop = 0.1
    resid_pdrop = 0.1
    attn_pdrop = 0.1

    def __init__(self, vocab_size, block_size, **kwargs):
        self.vocab_size = vocab_size
        self.block_size = block_size
        for k, v in kwargs.items():
            setattr(self, k, v)


class GPT1Config(GPTConfig):
    n_layer = 12
    n_head = 12
    n_embd = 768


class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.key = nn.Linear(config.n_embd, config.n_embd)
        self.query = nn.Linear(config.n_embd, config.n_embd)
        self.value = nn.Linear(config.n_embd, config.n_embd)
        self.attn_drop = nn.Dropout(config.attn_pdrop)
        self.resid_drop = nn.Dropout(config.resid_pdrop)
        self.proj = nn.Linear(config.n_embd, config.n_embd)
        self.register_buffer("mask", torch.tril(torch.ones(config.block_size + 1, config.block_size + 1))
                             .view(1, 1, config.block_size + 1, config.block_size + 1))
        self.n_head = config.n_head

    def forward(self, x, layer_past=None):
        B, T, C = x.size()

        k = self.key(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = self.query(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = self.value(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        y = self.resid_drop(self.proj(y))
        return y


class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.mlp = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.resid_pdrop),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.config = config

        self.model_type = config.model_type

        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_emb = nn.Parameter(torch.zeros(1, config.block_size + 1, config.n_embd))
        self.global_pos_emb = nn.Parameter(torch.zeros(1, config.max_timestep + 1, config.n_embd))
        self.drop = nn.Dropout(config.embd_pdrop)

        self.blocks = nn.Sequential(*[Block(config) for _ in range(config.n_layer)])
        self.block_size = config.block_size
        self.apply(self._init_weights)

        logger.info("number of parameters: %e", sum(p.numel() for p in self.parameters()))

        self.state_encoder = Seq2SeqEncoder(config.vocab_size, config.n_embd, config.n_embd, 2, 0.1,
                                            config.behaviour_size)

        self.rtg_embeddings = nn.Sequential(nn.Linear(1, config.n_embd), nn.Tanh())

        if not self.config.share_encoder:
            self.action_embeddings = nn.Sequential(nn.Embedding(config.vocab_size, config.n_embd), nn.Tanh())
        else:
            self.action_embeddings = nn.Sequential(self.state_encoder.embedding, nn.Tanh())
        nn.init.normal_(self.action_embeddings[0].weight, mean=0.0, std=0.02)

        self.ln_f = nn.LayerNorm(config.n_embd)
        if not self.config.share_para4decoder:
            self.head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

    def get_block_size(self):
        return self.block_size

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def configure_optimizers(self, train_config):

        decay = set()
        no_decay = set()
        whitelist_weight_modules = (torch.nn.Linear, torch.nn.Conv2d, torch.nn.GRU)
        blacklist_weight_modules = (torch.nn.LayerNorm, torch.nn.Embedding)
        for mn, m in self.named_modules():
            for pn, p in m.named_parameters():
                fpn = '%s.%s' % (mn, pn) if mn else pn

                if 'bias' in pn:
                    no_decay.add(fpn)
                elif pn.endswith('weight') and isinstance(m, whitelist_weight_modules):
                    decay.add(fpn)
                elif pn.endswith('weight') and isinstance(m, blacklist_weight_modules):
                    no_decay.add(fpn)
                elif 'weight' in pn and isinstance(m, torch.nn.GRU):
                    decay.add(fpn)

        no_decay.add('pos_emb')
        no_decay.add('global_pos_emb')

        param_dict = {pn: p for pn, p in self.named_parameters()}
        inter_params = decay & no_decay
        union_params = decay | no_decay
        assert len(inter_params) == 0, "parameters %s made it into both decay/no_decay sets!" % (str(inter_params),)
        assert len(
            param_dict.keys() - union_params) == 0, "parameters %s were not separated into either decay/no_decay set!" \
                                                    % (str(param_dict.keys() - union_params),)

        optim_groups = [
            {"params": [param_dict[pn] for pn in sorted(list(decay))], "weight_decay": train_config.weight_decay},
            {"params": [param_dict[pn] for pn in sorted(list(no_decay))], "weight_decay": 0.0},
        ]
        optimizer = torch.optim.AdamW(optim_groups, lr=train_config.learning_rate, betas=train_config.betas)
        return optimizer

    def forward(self, states, actions, seq_len, behaviours, targets=None, rtgs=None, timesteps=None):
        if actions is not None and actions.shape[1] == states.shape[1] - 1 and targets is None:
            actions = torch.cat((actions, actions.new_zeros((actions.shape[0], 1, actions.shape[2]))), dim=1)
        elif actions is not None and actions.shape[1] != states.shape[1]:
            raise ValueError("actions must have one entry per state, or one fewer during inference")
        device = states.device
        state_embeddings = torch.zeros([states.shape[0], states.shape[1], self.config.n_embd]).to(device)
        seq_len_by_step = seq_len.transpose(0, 1).contiguous()
        for i in range(states.shape[1]):
            states_seq = states[:, i, :].type(torch.long)
            behaviours_seq = behaviours[:, i, :].type(torch.long)
            output, state = self.state_encoder(states_seq, seq_len_by_step[i].clone(), behaviours_seq)
            context = state.permute(1, 0, 2)
            state_embeddings[:, i, :] = context[:, -1, :]

        if actions is not None and self.model_type == 'reward_conditioned':
            rtg_embeddings = self.rtg_embeddings(rtgs.type(torch.float32))
            action_embeddings = self.action_embeddings(
                actions.type(torch.long).squeeze(-1))

            token_embeddings = torch.zeros(
                (states.shape[0], states.shape[1] * 3, self.config.n_embd), dtype=torch.float32,
                device=state_embeddings.device)
            token_embeddings[:, ::3, :] = rtg_embeddings
            token_embeddings[:, 1::3, :] = state_embeddings
            token_embeddings[:, 2::3, :] = action_embeddings[:, -states.shape[1]:, :]
        elif actions is None and self.model_type == 'reward_conditioned':
            rtg_embeddings = self.rtg_embeddings(rtgs.type(torch.float32))

            token_embeddings = torch.zeros((states.shape[0], states.shape[1] * 2, self.config.n_embd),
                                           dtype=torch.float32, device=state_embeddings.device)
            token_embeddings[:, ::2, :] = rtg_embeddings
            token_embeddings[:, 1::2, :] = state_embeddings
        elif actions is not None and self.model_type == 'naive':
            action_embeddings = self.action_embeddings(
                actions.type(torch.long).squeeze(-1))

            token_embeddings = torch.zeros(
                (states.shape[0], states.shape[1] * 2, self.config.n_embd), dtype=torch.float32,
                device=state_embeddings.device)
            token_embeddings[:, ::2, :] = state_embeddings
            token_embeddings[:, 1::2, :] = action_embeddings[:, -states.shape[1]:, :]
        elif actions is None and self.model_type == 'naive':
            token_embeddings = state_embeddings
        else:
            raise NotImplementedError()

        token_embeddings = token_embeddings.to(device)

        batch_size = states.shape[0]
        all_global_pos_emb = torch.repeat_interleave(self.global_pos_emb, batch_size,
                                                     dim=0)

        position_embeddings = \
            torch.gather(all_global_pos_emb, 1, torch.repeat_interleave(timesteps, self.config.n_embd, dim=-1)) \
            + self.pos_emb[:, :token_embeddings.shape[1], :]

        x = self.drop(token_embeddings + position_embeddings)
        x = self.blocks(x)
        x = self.ln_f(x)
        if not self.config.share_para4decoder:
            logits = self.head(x)
        else:
            embedding_weights = self.action_embeddings[0].weight
            logits = F.linear(x, embedding_weights)

        if actions is not None and self.model_type == 'reward_conditioned':
            logits = logits[:, 1::3, :]
        elif actions is not None and self.model_type == 'naive':
            logits = logits[:, ::2, :]
        elif actions is None and self.model_type == 'naive':
            logits = logits
        else:
            raise NotImplementedError()

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
                                   ignore_index=0) / self.config.context_length

        return logits, loss

    def predict(self, states, actions, seq_len, behaviours, rtgs=None, timesteps=None, temperature=1.0):
        last_valid_state = (seq_len > 0).sum(dim=1).clamp(min=1) - 1
        logits, _ = self.forward(states, actions=actions, targets=None, rtgs=rtgs, timesteps=timesteps, seq_len=seq_len,
                                 behaviours=behaviours)
        batch_index = torch.arange(logits.shape[0], device=logits.device)
        logits = logits[batch_index, last_valid_state, :] / temperature
        return logits


class RewardTransformer(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.config = config

        self.model_type = config.model_type

        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_emb = nn.Parameter(torch.zeros(1, config.block_size + 1, config.n_embd))
        self.global_pos_emb = nn.Parameter(torch.zeros(1, config.max_timestep + 1, config.n_embd))
        self.drop = nn.Dropout(config.embd_pdrop)

        self.blocks = nn.Sequential(*[Block(config) for _ in range(config.n_layer)])
        self.block_size = config.block_size
        self.apply(self._init_weights)

        logger.info("number of parameters: %e", sum(p.numel() for p in self.parameters()))

        self.state_encoder = Seq2SeqEncoder(config.vocab_size, config.n_embd, config.n_embd, 2, 0.1,
                                            config.behaviour_size)
        if not self.config.share_encoder:
            self.action_embeddings = nn.Sequential(nn.Embedding(config.vocab_size, config.n_embd), nn.Tanh())
        else:
            self.action_embeddings = nn.Sequential(self.state_encoder.embedding, nn.Tanh())
        nn.init.normal_(self.action_embeddings[0].weight, mean=0.0, std=0.02)

        self.ln_f = nn.LayerNorm(config.n_embd)
        self.head = nn.Linear(config.n_embd, 2, bias=False)

    def get_block_size(self):
        return self.block_size

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def configure_optimizers(self, train_config):

        decay = set()
        no_decay = set()
        whitelist_weight_modules = (torch.nn.Linear, torch.nn.Conv2d, torch.nn.GRU)
        blacklist_weight_modules = (torch.nn.LayerNorm, torch.nn.Embedding)
        for mn, m in self.named_modules():
            for pn, p in m.named_parameters():
                fpn = '%s.%s' % (mn, pn) if mn else pn

                if 'bias' in pn:
                    no_decay.add(fpn)
                elif pn.endswith('weight') and isinstance(m, whitelist_weight_modules):
                    decay.add(fpn)
                elif pn.endswith('weight') and isinstance(m, blacklist_weight_modules):
                    no_decay.add(fpn)
                elif 'weight' in pn and isinstance(m, torch.nn.GRU):
                    decay.add(fpn)

        no_decay.add('pos_emb')
        no_decay.add('global_pos_emb')

        param_dict = {pn: p for pn, p in self.named_parameters()}
        inter_params = decay & no_decay
        union_params = decay | no_decay
        assert len(inter_params) == 0, "parameters %s made it into both decay/no_decay sets!" % (str(inter_params),)
        assert len(
            param_dict.keys() - union_params) == 0, "parameters %s were not separated into either decay/no_decay set!" \
                                                    % (str(param_dict.keys() - union_params),)

        optim_groups = [
            {"params": [param_dict[pn] for pn in sorted(list(decay))], "weight_decay": train_config.weight_decay},
            {"params": [param_dict[pn] for pn in sorted(list(no_decay))], "weight_decay": 0.0},
        ]
        optimizer = torch.optim.AdamW(optim_groups, lr=train_config.learning_rate, betas=train_config.betas)
        return optimizer

    def forward(self, states, actions, seq_len, behaviours, targets=None, timesteps=None):
        device = states.device
        state_embeddings = torch.zeros([states.shape[0], states.shape[1], self.config.n_embd]).to(device)
        seq_len_by_step = seq_len.transpose(0, 1).contiguous()
        for i in range(states.shape[1]):
            states_seq = states[:, i, :].type(torch.long)
            behaviours_seq = behaviours[:, i, :].type(torch.long)
            output, state = self.state_encoder(states_seq, seq_len_by_step[i].clone(), behaviours_seq)
            context = state.permute(1, 0, 2)
            state_embeddings[:, i, :] = context[:, -1, :]

        if actions is not None and self.model_type == 'reward_conditioned':
            action_embeddings = self.action_embeddings(
                actions.type(torch.long).squeeze(-1))

            token_embeddings = torch.zeros(
                (states.shape[0], states.shape[1] * 2, self.config.n_embd), dtype=torch.float32,
                device=state_embeddings.device)
            token_embeddings[:, ::2, :] = state_embeddings
            token_embeddings[:, 1::2, :] = action_embeddings[:, -states.shape[1]:, :]
        elif actions is None and self.model_type == 'reward_conditioned':

            token_embeddings = torch.zeros((states.shape[0], states.shape[1] * 1, self.config.n_embd),
                                           dtype=torch.float32, device=state_embeddings.device)
            token_embeddings[:, 1::, :] = state_embeddings
        elif actions is not None and self.model_type == 'naive':
            action_embeddings = self.action_embeddings(
                actions.type(torch.long).squeeze(-1))

            token_embeddings = torch.zeros(
                (states.shape[0], states.shape[1] * 2, self.config.n_embd), dtype=torch.float32,
                device=state_embeddings.device)
            token_embeddings[:, ::2, :] = state_embeddings
            token_embeddings[:, 1::2, :] = action_embeddings[:, -states.shape[1]:, :]
        elif actions is None and self.model_type == 'naive':
            token_embeddings = state_embeddings
        else:
            raise NotImplementedError()

        token_embeddings = token_embeddings.to(device)

        batch_size = states.shape[0]
        all_global_pos_emb = torch.repeat_interleave(self.global_pos_emb, batch_size,
                                                     dim=0)

        position_embeddings = \
            torch.gather(all_global_pos_emb, 1, torch.repeat_interleave(timesteps, self.config.n_embd, dim=-1)) \
            + self.pos_emb[:, :token_embeddings.shape[1], :]

        x = self.drop(token_embeddings + position_embeddings)
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.head(x)

        if actions is not None and self.model_type == 'reward_conditioned':
            logits = logits[:, 1::2, :]
        elif actions is not None and self.model_type == 'naive':
            logits = logits[:, ::2, :]
        elif actions is None and self.model_type == 'naive':
            logits = logits
        else:
            raise NotImplementedError()

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
                                   ignore_index=-1)

        return logits, loss

    def predict(self, states, actions, seq_len, behaviours, timesteps=None, temperature=1.0, prob_depend=False,
                threshold=0.5):
        last_valid_action = (seq_len > 0).sum(dim=1).clamp(min=1) - 1
        logits, _ = self.forward(states, actions=actions, targets=None, timesteps=timesteps, seq_len=seq_len,
                                 behaviours=behaviours)
        batch_index = torch.arange(logits.shape[0], device=logits.device)
        logits = logits[batch_index, last_valid_action, :] / temperature
        probs = F.softmax(logits, dim=-1)
        if prob_depend:
            ix = torch.multinomial(probs, num_samples=1)
        else:
            if threshold != 0.5:
                ix = (probs[:, 1] > threshold).long().unsqueeze(1)
            else:
                _, ix = torch.topk(probs, k=1, dim=-1)
        return ix.squeeze(-1)


class VanillaGPT(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.config = config

        self.model_type = config.model_type

        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_emb = nn.Parameter(torch.zeros(1, config.block_size + 1, config.n_embd))
        self.global_pos_emb = nn.Parameter(torch.zeros(1, config.max_timestep + 1, config.n_embd))
        self.drop = nn.Dropout(config.embd_pdrop)

        self.blocks = nn.Sequential(*[Block(config) for _ in range(config.n_layer)])
        self.block_size = config.block_size
        self.apply(self._init_weights)

        logger.info("number of parameters: %e", sum(p.numel() for p in self.parameters()))


        self.rtg_embeddings = nn.Sequential(nn.Linear(1, config.n_embd), nn.Tanh())

        self.action_embeddings = nn.Sequential(nn.Embedding(config.vocab_size, config.n_embd), nn.Tanh())

        nn.init.normal_(self.action_embeddings[0].weight, mean=0.0, std=0.02)

        self.ln_f = nn.LayerNorm(config.n_embd)
        if not self.config.share_para4decoder:
            self.head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

    def get_block_size(self):
        return self.block_size

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def configure_optimizers(self, train_config):

        decay = set()
        no_decay = set()
        whitelist_weight_modules = (torch.nn.Linear, torch.nn.Conv2d, torch.nn.GRU)
        blacklist_weight_modules = (torch.nn.LayerNorm, torch.nn.Embedding)
        for mn, m in self.named_modules():
            for pn, p in m.named_parameters():
                fpn = '%s.%s' % (mn, pn) if mn else pn

                if 'bias' in pn:
                    no_decay.add(fpn)
                elif pn.endswith('weight') and isinstance(m, whitelist_weight_modules):
                    decay.add(fpn)
                elif pn.endswith('weight') and isinstance(m, blacklist_weight_modules):
                    no_decay.add(fpn)
                elif 'weight' in pn and isinstance(m, torch.nn.GRU):
                    decay.add(fpn)

        no_decay.add('pos_emb')
        no_decay.add('global_pos_emb')

        param_dict = {pn: p for pn, p in self.named_parameters()}
        inter_params = decay & no_decay
        union_params = decay | no_decay
        assert len(inter_params) == 0, "parameters %s made it into both decay/no_decay sets!" % (str(inter_params),)
        assert len(
            param_dict.keys() - union_params) == 0, "parameters %s were not separated into either decay/no_decay set!" \
                                                    % (str(param_dict.keys() - union_params),)

        optim_groups = [
            {"params": [param_dict[pn] for pn in sorted(list(decay))], "weight_decay": train_config.weight_decay},
            {"params": [param_dict[pn] for pn in sorted(list(no_decay))], "weight_decay": 0.0},
        ]
        optimizer = torch.optim.AdamW(optim_groups, lr=train_config.learning_rate, betas=train_config.betas)
        return optimizer

    def forward(self, states, actions, seq_len, behaviours, targets=None, rtgs=None, timesteps=None):
        if actions is not None and actions.shape[1] == states.shape[1] - 1 and targets is None:
            actions = torch.cat((actions, actions.new_zeros((actions.shape[0], 1, actions.shape[2]))), dim=1)
        elif actions is not None and actions.shape[1] != states.shape[1]:
            raise ValueError("actions must have one entry per state, or one fewer during inference")
        device = states.device
        state_embeddings = torch.zeros([states.shape[0], states.shape[1], self.config.n_embd]).to(device)
        seq_len_by_step = seq_len.transpose(0, 1).contiguous()
        for i in range(states.shape[1]):
            states_seq = states[:, i, :].type(torch.long)
            valid = torch.arange(states_seq.shape[1], device=device) < seq_len_by_step[i].unsqueeze(1)
            embedded = self.action_embeddings[0](states_seq)
            state_embeddings[:, i, :] = (embedded * valid.unsqueeze(-1)).sum(dim=1) / \
                seq_len_by_step[i].clamp(min=1).unsqueeze(1)

        if actions is not None and self.model_type == 'reward_conditioned':
            rtg_embeddings = self.rtg_embeddings(rtgs.type(torch.float32))
            action_embeddings = self.action_embeddings(
                actions.type(torch.long).squeeze(-1))

            token_embeddings = torch.zeros(
                (states.shape[0], states.shape[1] * 3, self.config.n_embd), dtype=torch.float32,
                device=state_embeddings.device)
            token_embeddings[:, ::3, :] = rtg_embeddings
            token_embeddings[:, 1::3, :] = state_embeddings
            token_embeddings[:, 2::3, :] = action_embeddings[:, -states.shape[1]:, :]
        elif actions is None and self.model_type == 'reward_conditioned':
            rtg_embeddings = self.rtg_embeddings(rtgs.type(torch.float32))

            token_embeddings = torch.zeros((states.shape[0], states.shape[1] * 2, self.config.n_embd),
                                           dtype=torch.float32, device=state_embeddings.device)
            token_embeddings[:, ::2, :] = rtg_embeddings
            token_embeddings[:, 1::2, :] = state_embeddings
        elif actions is not None and self.model_type == 'naive':
            action_embeddings = self.action_embeddings(
                actions.type(torch.long).squeeze(-1))

            token_embeddings = torch.zeros(
                (states.shape[0], states.shape[1] * 2, self.config.n_embd), dtype=torch.float32,
                device=state_embeddings.device)
            token_embeddings[:, ::2, :] = state_embeddings
            token_embeddings[:, 1::2, :] = action_embeddings[:, -states.shape[1]:, :]
        elif actions is None and self.model_type == 'naive':
            token_embeddings = state_embeddings
        else:
            raise NotImplementedError()

        token_embeddings = token_embeddings.to(device)

        batch_size = states.shape[0]
        all_global_pos_emb = torch.repeat_interleave(self.global_pos_emb, batch_size,
                                                     dim=0)

        position_embeddings = \
            torch.gather(all_global_pos_emb, 1, torch.repeat_interleave(timesteps, self.config.n_embd, dim=-1)) \
            + self.pos_emb[:, :token_embeddings.shape[1], :]

        x = self.drop(token_embeddings + position_embeddings)
        x = self.blocks(x)
        x = self.ln_f(x)
        if not self.config.share_para4decoder:
            logits = self.head(x)
        else:
            embedding_weights = self.action_embeddings[0].weight
            logits = F.linear(x, embedding_weights)

        if actions is not None and self.model_type == 'reward_conditioned':
            logits = logits[:, 1::3, :]
        elif actions is not None and self.model_type == 'naive':
            logits = logits[:, ::2, :]
        elif actions is None and self.model_type == 'naive':
            logits = logits
        else:
            raise NotImplementedError()

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
                                   ignore_index=0) / self.config.context_length

        return logits, loss

    def predict(self, states, actions, seq_len, behaviours, rtgs=None, timesteps=None, temperature=1.0):
        last_valid_state = (seq_len > 0).sum(dim=1).clamp(min=1) - 1
        logits, _ = self.forward(states, actions=actions, targets=None, rtgs=rtgs, timesteps=timesteps, seq_len=seq_len,
                                 behaviours=behaviours)
        batch_index = torch.arange(logits.shape[0], device=logits.device)
        logits = logits[batch_index, last_valid_state, :] / temperature
        return logits
