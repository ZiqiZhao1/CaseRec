import torch
from torch.utils.data import Dataset as TorchDataset

from datasets import Dataset
from datasets_DT import DTDataset
from utils import generate_rating_matrix


def add_ranking_args(parser):
    parser.add_argument('--eval_targets', type=int, default=2)
    parser.add_argument('--checkpoint_path')
    parser.add_argument('--debias_evaluation_k', default=0.0, type=float)


def validate_ranking_args(parser, args):
    if args.eval_targets < 1:
        parser.error('--eval_targets must be positive')
    if args.eval_targets > 1 and args.debias_evaluation_k != 0:
        parser.error('Multi-target metrics require --debias_evaluation_k 0. '
                     'The old propensity weighting assumes one target.')
    if args.do_eval != bool(args.checkpoint_path):
        parser.error('Use --do_eval and --checkpoint_path together')


class RankingDataset(TorchDataset):

    def __init__(self, args, sequences, *, dt=False):
        histories = []
        self.targets = []
        for row in sequences:
            if dt:
                row = [item for item, feedback in row if feedback == 1]
            clicks = [item for item in row if item > 0]
            cut = max(1, len(clicks) - args.eval_targets)
            history = clicks[:cut]
            seen = set(history)
            targets = [item for item in dict.fromkeys(clicks[cut:]) if item not in seen]
            if not targets:
                continue
            self.targets.append(targets)
            histories.append(history + [0])

        if not histories:
            raise ValueError('No evaluable rows: need history and at least one unseen future click')
        self.stats = dict(rows=len(histories), skipped=len(sequences) - len(histories),
                          multi_target_rows=sum(len(t) > 1 for t in self.targets),
                          mean_targets=sum(map(len, self.targets)) / len(histories))
        self.seen = generate_rating_matrix(histories, args.item_size)
        if dt:
            inputs = [[(item, 1) for item in row] for row in histories]
            self.inputs = DTDataset(inputs, args.context_length, args.encoder_length)
        else:
            self.inputs = Dataset(args, histories, model_name=args.model_name)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.inputs[index]

    @torch.no_grad()
    def rank(self, user_ids, scores, k=20):
        indices = user_ids.cpu().numpy()
        scores = scores.detach().clone()
        scores[:, 0] = scores[:, -1] = -torch.inf
        rows, cols = self.seen[indices].nonzero()
        scores[rows, cols] = -torch.inf
        values, ids = scores.topk(min(k, scores.size(1)), dim=1)
        ranked = ids.masked_fill(~values.isfinite(), 0).tolist()
        return ([self.targets[i] for i in indices],
                [[item for item in row if item] for row in ranked])
