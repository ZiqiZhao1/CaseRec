import math
from pathlib import Path

import numpy as np
import tqdm
import torch
import torch.nn.functional as F
from torch.optim import Adam
from optim import ScheduledOptim
from utils import recall_at_k, ndcg_k, check_gpu_capability, coverage_at_k, apt_at_k
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix


class DTTrainer:
    def __init__(self, model, train_dataloader,
                 eval_dataloader, test_dataloader, args, evaluation_model=None, niche_set=None):
        if niche_set is None:
            niche_set = set()
        self.args = args
        self.cuda_condition = check_gpu_capability() and not self.args.no_cuda
        self.device = torch.device("cuda" if self.cuda_condition else "cpu")
        self.model = model
        self.evaluation_model = evaluation_model
        if self.cuda_condition:
            self.model.cuda()
            if evaluation_model is not None:
                self.evaluation_model.cuda()
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.test_dataloader = test_dataloader
        raw_model = model.module if hasattr(self.model, "module") else model
        self.optim = raw_model.configure_optimizers(args)

        print("Total Parameters:", sum([p.nelement() for p in self.model.parameters()]))
        with open(self.args.log_file, 'a') as f:
            f.write("Total Parameters:" + str(sum([p.nelement() for p in self.model.parameters()])) + '\n')
        self.eval_pred = None
        self.niche_set = niche_set
        self.tokens = 0

    def train(self, epoch):
        return self.iteration(epoch, self.train_dataloader, train=True)

    @torch.no_grad()
    def valid(self, epoch, full_sort=False):
        return self.iteration(epoch, self.eval_dataloader, train=False)

    @torch.no_grad()
    def test(self, epoch, full_sort=False):
        return self.iteration(epoch, self.test_dataloader, train=False)

    def iteration(self, epoch, dataloader, train=True):
        str_code = "train" if train else "test"

        rec_data_iter = tqdm.tqdm(enumerate(dataloader),
                                  desc="Recommendation EP_%s:%d" % (str_code, epoch),
                                  total=len(dataloader),
                                  bar_format="{l_bar}{r_bar}")
        if train:
            self.model.train()
            avg_loss = 0.0
            for i, batch in rec_data_iter:
                self.optim.zero_grad()
                batch = tuple(t.to(self.device) for t in batch)
                _, label, states, actions, targets, rtgs, timesteps, seq_len, behaviours, _, _ = batch
                logits, loss = self.model(states=states, actions=actions, seq_len=seq_len, behaviours=behaviours,
                                          targets=targets, rtgs=rtgs, timesteps=timesteps)
                loss.backward()
                self.optim.step()

                if self.args.lr_decay:
                    self.tokens += (actions >= 0).sum()
                    if self.tokens < self.args.warmup_tokens:
                        lr_mult = float(self.tokens) / float(max(1, self.args.warmup_tokens))
                    else:
                        progress = float(self.tokens - self.args.warmup_tokens) / float(
                            max(1, self.args.final_tokens - self.args.warmup_tokens))
                        lr_mult = max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))
                    lr = self.args.learning_rate * lr_mult
                    for param_group in self.optim.param_groups:
                        param_group['lr'] = lr
                else:
                    lr = self.args.learning_rate

                avg_loss += loss.item()
            post_fix = {
                "epoch": epoch,
                "loss ": '{:.4f}'.format(avg_loss / len(rec_data_iter)),
                'lr   ': lr
            }
            if (epoch + 1) % self.args.log_freq == 0:
                print('Train:', str(post_fix))

            with open(self.args.log_file, 'a') as f:
                f.write(str(post_fix) + '\n')

            return avg_loss / len(rec_data_iter)
        else:
            self.model.eval()
            pred_list, answer_list = [], []
            for i, batch in rec_data_iter:
                batch = tuple(t.to(self.device) for t in batch)
                user_ids, label, states, actions, targets, rtgs, timesteps, seq_len, behaviours, _, _ = batch
                rating_pred = self.model.predict(states=states, actions=actions, behaviours=behaviours, seq_len=seq_len,
                                                 rtgs=rtgs,
                                                 timesteps=timesteps, temperature=1)
                answers_batch, predictions = dataloader.dataset.rank(user_ids, rating_pred)
                answer_list.extend(answers_batch)
                pred_list.extend(predictions)
            return self.get_full_sort_score(epoch, answer_list, pred_list)

    def get_full_sort_score(self, epoch, answers, pred_list):
        recall, ndcg, coverage, apt, apt_p = [], [], [], [], []
        eval_pred = self.eval_pred if self.args.debias_evaluation_k > 0 else None
        for k in [5, 10, 20]:
            recall.append(recall_at_k(answers, pred_list, k, eval_pred))
            ndcg.append(ndcg_k(answers, pred_list, k, eval_pred))
            coverage.append(coverage_at_k(pred_list, k) / (self.args.item_size - 2))
            _apt, _apt_p = apt_at_k(answers, self.niche_set, pred_list, k, eval_pred)
            apt.append(_apt)
            apt_p.append(_apt_p)

        post_fix = {
            "Epoch": epoch,
            "Expo_eval: K = ": self.args.debias_evaluation_k,
            "Re@5": '{:.4f}'.format(recall[0]), "NDCG@5": '{:.4f}'.format(ndcg[0]),
            "Re@10": '{:.4f}'.format(recall[1]), "NDCG@10": '{:.4f}'.format(ndcg[1]),
            "Re@20": '{:.4f}'.format(recall[2]), "NDCG@20": '{:.4f}'.format(ndcg[2]),
            "coverage@5": '{:.4f}'.format(coverage[0]), "apt@5": '{:.4f}'.format(apt[0]),
            "coverage@10": '{:.4f}'.format(coverage[1]), "apt@10": '{:.4f}'.format(apt[1]),
            "coverage@20": '{:.4f}'.format(coverage[2]), "apt@20": '{:.4f}'.format(apt[2]),
            "apt_p@5": '{:.4f}'.format(apt_p[0]), "apt_p@10": '{:.4f}'.format(apt_p[1]),
            "apt_p@20": '{:.4f}'.format(apt_p[2]),
        }
        print(post_fix)
        with open(self.args.log_file, 'a') as f:
            f.write(str(post_fix) + '\n')
        return [recall[0], ndcg[0], recall[1], ndcg[1], recall[2], ndcg[2]], str(post_fix)

    def save(self, file_name):
        torch.save(self.model.cpu().state_dict(), file_name)
        self.model.to(self.device)

    def load(self, file_name):
        self.model.load_state_dict(torch.load(file_name, map_location=self.device))

    def load_evaluation(self, file_name):
        self.evaluation_model.load_state_dict(torch.load(file_name, map_location=self.device))

    def evaluation_pred(self, ori_test_dataloader):
        dataloader = ori_test_dataloader
        str_code = "calculate_evaluation_pred"
        rec_data_iter = tqdm.tqdm(enumerate(dataloader),
                                  desc="Recommendation EP_%s" % (str_code),
                                  total=len(dataloader),
                                  bar_format="{l_bar}{r_bar}")
        user_tot = 0
        assert self.evaluation_model is not None
        self.evaluation_model.eval()
        for i, batch in rec_data_iter:
            batch = tuple(t.to(self.device) for t in batch)
            _, sasrec_input_ids, rec_answer, seq_position, target_neg, gru_input_ids, seq_len = batch
            batch_size = sasrec_input_ids.shape[0]
            user_tot += batch_size
            with torch.no_grad():
                seq_padding = torch.tensor(0, device=self.device, requires_grad=False).repeat(
                    self.args.exposure_max_length - self.args.max_length).unsqueeze(0).repeat(
                    batch_size, 1)
                evaluation_gru_input_ids = torch.cat((gru_input_ids, seq_padding), dim=1)
                evaluation_seq_len = seq_len.detach()
                evaluation_sasrec_input_ids = torch.cat((seq_padding, sasrec_input_ids), dim=1)
                evaluation_seq_position = torch.cat((seq_padding, seq_position), dim=1)
                exp_rating_pred = self.evaluation_model.predict(evaluation_sasrec_input_ids, evaluation_seq_position,
                                                                evaluation_gru_input_ids, evaluation_seq_len)
                exp_rating_pred = exp_rating_pred.sum(dim=0)
                if self.eval_pred is None:
                    self.eval_pred = exp_rating_pred.clone()
                else:
                    self.eval_pred += exp_rating_pred
        assert user_tot != 0
        self.eval_pred = torch.div(self.eval_pred, user_tot)
        self.eval_pred = torch.pow(self.eval_pred, self.args.debias_evaluation_k).tolist()


class RewardTrainer:
    def __init__(self, model, train_dataloader,
                 eval_dataloader, test_dataloader, args):
        self.args = args
        self.cuda_condition = check_gpu_capability() and not self.args.no_cuda
        self.device = torch.device("cuda" if self.cuda_condition else "cpu")
        self.model = model
        if self.cuda_condition:
            self.model.cuda()
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.test_dataloader = test_dataloader
        raw_model = model.module if hasattr(self.model, "module") else model
        self.optim = raw_model.configure_optimizers(args)

        print("Total Parameters:", sum([p.nelement() for p in self.model.parameters()]))
        with open(self.args.log_file, 'a') as f:
            f.write("Total Parameters:" + str(sum([p.nelement() for p in self.model.parameters()])) + '\n')
        self.eval_pred = None
        self.tokens = 0

    def train(self, epoch):
        return self.iteration(epoch, self.train_dataloader, train=True)

    def valid(self, epoch, full_sort=False):
        return self.iteration(epoch, self.eval_dataloader, train=False)

    def test(self, epoch, full_sort=False):
        return self.iteration(epoch, self.test_dataloader, train=False)

    def iteration(self, epoch, dataloader, train=True):
        str_code = "train" if train else "test"

        rec_data_iter = tqdm.tqdm(enumerate(dataloader),
                                  desc="Recommendation EP_%s:%d" % (str_code, epoch),
                                  total=len(dataloader),
                                  bar_format="{l_bar}{r_bar}")
        if train:
            self.model.train()
            avg_loss = 0.0
            for i, batch in rec_data_iter:
                self.optim.zero_grad()
                batch = tuple(t.to(self.device) for t in batch)
                _, label, states, actions, targets, rtgs, timesteps, seq_len, behaviours, rewards, _ = batch
                logits, loss = self.model(states=states, actions=actions, seq_len=seq_len, behaviours=behaviours,
                                          targets=rewards, timesteps=timesteps)
                loss.backward()
                self.optim.step()
                if self.args.lr_decay:
                    self.tokens += (actions >= 0).sum()
                    if self.tokens < self.args.warmup_tokens:
                        lr_mult = float(self.tokens) / float(max(1, self.args.warmup_tokens))
                    else:
                        progress = float(self.tokens - self.args.warmup_tokens) / float(
                            max(1, self.args.final_tokens - self.args.warmup_tokens))
                        lr_mult = max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))
                    lr = self.args.learning_rate * lr_mult
                    for param_group in self.optim.param_groups:
                        param_group['lr'] = lr
                else:
                    lr = self.args.learning_rate

                avg_loss += loss.item()
            post_fix = {
                "epoch": epoch,
                "loss ": '{:.4f}'.format(avg_loss / len(rec_data_iter)),
                'lr   ': lr
            }
            if (epoch + 1) % self.args.log_freq == 0:
                print('Train:', str(post_fix))

            with open(self.args.log_file, 'a') as f:
                f.write(str(post_fix) + '\n')

            return avg_loss / len(rec_data_iter)
        else:
            self.model.eval()
            pred_list = None
            label_list = None
            for i, batch in rec_data_iter:
                batch = tuple(t.to(self.device) for t in batch)
                user_ids, label, states, actions, _, _, timesteps, seq_len, behaviours, rewards, rewards_label = batch
                predict_rewards = self.model.predict(states=states, actions=actions, seq_len=seq_len,
                                                     behaviours=behaviours, timesteps=timesteps)
                predict_rewards = predict_rewards.cpu().numpy()
                rewards_label = rewards_label.cpu().numpy()
                if i == 0:
                    pred_list = predict_rewards
                    label_list = rewards_label
                else:
                    pred_list = np.append(pred_list, predict_rewards, axis=0)
                    label_list = np.append(label_list, rewards_label, axis=0)
            return self.get_full_evaluate_score(epoch, label_list, pred_list)

    def get_full_evaluate_score(self, epoch, labels, preds):
        accuracy = accuracy_score(labels, preds)
        precision = precision_score(labels, preds)
        recall = recall_score(labels, preds)
        f1 = f1_score(labels, preds)
        conf_matrix = confusion_matrix(labels, preds)
        post_fix = {
            "Epoch": epoch,
            "Expo_eval: K = ": self.args.debias_evaluation_k,
            "accuracy": '{:.4f}'.format(accuracy), "precision": '{:.4f}'.format(precision),
            "recall": '{:.4f}'.format(recall), "f1": '{:.4f}'.format(f1), "conf_matrix": str(conf_matrix)
        }
        print(post_fix)
        with open(self.args.log_file, 'a') as f:
            f.write(str(post_fix) + '\n')
        return [accuracy, precision, recall, f1], str(post_fix)


class RTAugmenter:
    def __init__(self, model, aug_dataloader, args, augment_strategy='random_exposed', recommendation_model=None):
        self.model = model
        self.dataloader = aug_dataloader
        self.args = args
        self.augment_data = []
        self.cuda_condition = check_gpu_capability() and not self.args.no_cuda
        self.device = torch.device("cuda" if self.cuda_condition else "cpu")
        self.augment_strategy = augment_strategy
        if augment_strategy == 'bootstrap':
            if recommendation_model is None:
                raise ValueError('bootstrap requires a trained recommender')
            self.recommender = recommendation_model
        elif augment_strategy == 'random_exposed':
            self.recommender = None
        else:
            raise NotImplementedError

    @staticmethod
    def perturb_and_retrieve(original, weights, candidates, unit_vectors, noise_std):
        source = weights[original]
        query = F.normalize(source + noise_std * torch.randn_like(source), dim=1)
        similarity = query @ unit_vectors.T
        similarity.masked_fill_(candidates[None, :] == original[:, None], -torch.inf)
        return candidates[similarity.argmax(dim=1)]

    @torch.no_grad()
    def bootstrap_augment(self):
        rec_data_iter = tqdm.tqdm(enumerate(self.dataloader),
                                  desc="Recommendation sequence augment",
                                  total=len(self.dataloader),
                                  bar_format="{l_bar}{r_bar}")
        self.model.eval()
        self.recommender.eval()
        weights = self.recommender.action_embeddings[0].weight
        catalog = self.dataloader.dataset.candidate_ids
        if len(catalog) < 2 or catalog[-1] >= weights.size(0) - 1:
            raise ValueError('Need at least two training items in the shared DT and RT vocabulary')
        candidates = torch.tensor(catalog, device=self.device)
        unit_vectors = F.normalize(weights[candidates], dim=1)
        context = self.args.context_length
        for _, batch in rec_data_iter:
            sequence, actions, states, timesteps, seq_len, behaviours = batch
            original = actions[:, context - 1, 0].to(self.device)
            if (original <= 0).any():
                raise ValueError('The original item for bootstrap must not be padding')
            actions = actions[:, :context - 1, :].to(self.device)
            rewards = sequence[:, self.args.encoder_length:, -1].to(self.device)
            future = rewards.flip(1).cumsum(1).flip(1)
            rtgs = F.pad(future, (0, 1)).unsqueeze(-1) + self.args.aug_length
            states = states[:, :self.args.context_length, :].to(self.device)
            behaviours = behaviours[:, :self.args.context_length, :].to(self.device)
            for index in range(self.args.aug_length):
                input_timesteps = timesteps[:, index, :].unsqueeze(-1).to(self.device)
                input_seq_len = seq_len[:, index:index + self.args.context_length].to(self.device)

                input_states = states[:, -context:, :]
                input_behaviours = behaviours[:, -context:, :]
                if index == 0:
                    predicted = self.perturb_and_retrieve(
                        original, weights, candidates, unit_vectors, self.args.noise_std)
                else:
                    input_actions = actions[:, actions.size(1) - context + 1:, :]
                    logits = self.recommender.predict(
                        states=input_states, actions=input_actions, behaviours=input_behaviours,
                        seq_len=input_seq_len, rtgs=rtgs[:, -context:, :], timesteps=input_timesteps)
                    predicted = candidates[logits[:, candidates].argmax(dim=1)]
                predict_actions = predicted.unsqueeze(1)
                actions = torch.cat((actions, predict_actions.unsqueeze(-1)), dim=1)
                input_actions = actions[:, -self.args.context_length:, :]
                predict_rewards = self.model.predict(states=input_states, actions=input_actions, seq_len=input_seq_len,
                                                     behaviours=input_behaviours,
                                                     timesteps=input_timesteps)
                predict_item = torch.cat(
                    (predict_actions.cpu(), predict_rewards.cpu().unsqueeze(-1)),
                    dim=-1)
                sequence = torch.cat((sequence, predict_item.unsqueeze(1)), dim=1)

                last_behaviours = behaviours[:, -1, :]
                new_behaviours = torch.cat((last_behaviours, predict_rewards.unsqueeze(-1)), dim=-1)[:,
                                 -self.args.encoder_length:]
                behaviours = torch.cat((behaviours, new_behaviours.unsqueeze(1)), dim=1)

                last_states = states[:, -1, :]
                new_states = torch.cat((last_states, predict_actions), dim=-1)[:,
                             -self.args.encoder_length:]
                states = torch.cat((states, new_states.unsqueeze(1)), dim=1)

                last_rtgs = rtgs[:, -1, :].squeeze(-1)
                new_rtgs = last_rtgs - predict_rewards
                rtgs = torch.cat((rtgs, new_rtgs.unsqueeze(1).unsqueeze(2)), dim=1)

            self.augment_data.extend(sequence.tolist())

    @torch.no_grad()
    def augment(self):
        if self.augment_strategy == 'bootstrap':
            self.bootstrap_augment()
        elif self.augment_strategy == 'random_exposed':
            self.random_augment()
        else:
            raise NotImplementedError

    def random_augment(self):
        rec_data_iter = tqdm.tqdm(enumerate(self.dataloader),
                                  desc="Recommendation sequence augment",
                                  total=len(self.dataloader),
                                  bar_format="{l_bar}{r_bar}")
        self.model.eval()
        for i, batch in rec_data_iter:
            sequence, actions, states, timesteps, seq_len, behaviours = batch
            for index in range(self.args.aug_length):
                input_actions = actions[:, index:index + self.args.context_length, :]
                predict_actions = input_actions[:, -1, :].squeeze(-1)
                input_actions = input_actions.to(self.device)
                input_states = states[:, index:index + self.args.context_length, :].to(self.device)
                input_timesteps = timesteps[:, index, :].unsqueeze(-1).to(self.device)
                input_seq_len = seq_len[:, index:index + self.args.context_length].to(self.device)
                input_behaviours = behaviours[:, -self.args.context_length:, :].to(self.device)
                predict_rewards = self.model.predict(states=input_states, actions=input_actions, seq_len=input_seq_len,
                                                     behaviours=input_behaviours,
                                                     timesteps=input_timesteps).cpu()
                predict_item = torch.cat((predict_actions.unsqueeze(-1), predict_rewards.unsqueeze(-1)), dim=-1)
                sequence = torch.cat((sequence, predict_item.unsqueeze(1)), dim=1)
                last_behaviours = behaviours[:, -1, :]
                new_behaviours = torch.cat((last_behaviours, predict_rewards.unsqueeze(-1)), dim=-1)[:,
                                 -self.args.encoder_length:]
                behaviours = torch.cat((behaviours, new_behaviours.unsqueeze(1)), dim=1)

            self.augment_data.extend(sequence.tolist())

    def save_data(self, path):
        path = Path(path)
        raw_path = path.with_suffix('.rollouts.txt')
        written = set()
        with raw_path.open('w') as raw, path.open('w') as train:
            for seq in self.augment_data:
                tokens = [f'{item}:{feedback}' for item, feedback in seq]
                raw.write(' '.join(tokens) + '\n')
                for i in range(len(seq) - self.args.aug_length, len(seq)):
                    if seq[i][1] != 1:
                        continue
                    prefix = ' '.join(tokens[:i + 1])
                    if prefix not in written:
                        written.add(prefix)
                        train.write(prefix + '\n')
        return len(written)


if __name__ == '__main__':
    ori_seq = []
    for i in range(19):
        ori_seq.append((i, i % 2))
    seq_tensor = torch.tensor(ori_seq, dtype=torch.long)
    print(seq_tensor.shape)
    rewards = seq_tensor[-9:, -1]
    print(rewards)
    rewards = rewards.unsqueeze(0).expand(64, -1)
    result = torch.zeros_like(rewards)
    for i in range(rewards.size(0)):
        result[i] = rewards[i].flip(dims=(0,)).cumsum(dim=0).flip(dims=(0,))
    print(result)
