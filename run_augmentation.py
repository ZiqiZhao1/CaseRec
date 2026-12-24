import datetime
import math
import os
import torch
import argparse

from torch.utils.data import DataLoader, RandomSampler

from datasets_DT import AugDataset
from model_DT import RewardTransformer, GPTConfig, GPT
from utils import check_path, set_seed, read_data4DT
from trainer_DT import RTAugmenter


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--data_dir', default='data/', type=str)
    parser.add_argument('--runs_dir', default='runs/', type=str)
    parser.add_argument('--output_dir', default='output/', type=str)
    parser.add_argument('--data_name', default='ZhihuRec', type=str)

    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--model_name", default="RT", type=str)
    parser.add_argument("--hidden_size", type=int, default=64, help="hidden size of transformer model")
    parser.add_argument("--nlayers", type=int, default=2, help="number of layers")
    parser.add_argument('--nhead', default=8, type=int)
    parser.add_argument('--model_type', default="reward_conditioned", type=str)
    parser.add_argument('--context_length', default=10, type=int)
    parser.add_argument('--encoder_length', default=10, type=int)
    parser.add_argument('--max_timestep', default=161, type=int)
    parser.add_argument('--behaviour_size', default=2, type=int)
    parser.add_argument('--share_encoder', action='store_true')
    parser.add_argument('--rec_share_encoder', action=argparse.BooleanOptionalAction, default=None,
                        help='whether the bootstrap DT checkpoint shares its state and action encoder')
    parser.add_argument("--no_cuda", action="store_true")

    parser.add_argument("--rec_hidden_size", type=int, default=64, help="hidden size of transformer model")

    parser.add_argument("--batch_size", type=int, default=64, help="number of batch_size")
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--aug_length", default=10, type=int)
    parser.add_argument("--item_size", type=int, required=True)
    parser.add_argument("--recommendation_item", type=int, default=-1)
    parser.add_argument("--ratio", type=float, default=0.2)
    parser.add_argument("--augment_strategy", choices=['random_exposed', 'bootstrap'], default="random_exposed")
    parser.add_argument("--noise_std", type=float, default=0.01)
    parser.add_argument("--replace_strategy", type=str, default="random")
    parser.add_argument("--recommender_path", type=str)
    args = parser.parse_args()

    if min(args.aug_length, args.context_length, args.encoder_length) < 1 or args.ratio <= 0:
        parser.error('Lengths and augmentation ratio must be positive')
    if not math.isfinite(args.noise_std) or args.noise_std < 0:
        parser.error('--noise_std must be finite and nonnegative')
    if args.augment_strategy == 'bootstrap':
        if not args.recommender_path:
            parser.error('bootstrap requires --recommender_path')
        args.replace_strategy = 'non-replace'

    if args.recommendation_item == -1:
        args.recommendation_item = args.item_size

    set_seed(args.seed)
    check_path(args.output_dir)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    time_stamp = datetime.datetime.now()

    args.data_file = args.data_dir + args.data_name
    augment_save_path = os.path.join(args.data_file,
                                     f'augment_exposure-ratio{args.ratio}-strategy_{args.augment_strategy}.txt')
    args.runs_dir = args.runs_dir + args.data_name
    train_data, train_data4dt, max_item, max_len, _ = read_data4DT(args.runs_dir, args.data_file,
                                                                   'ori_Exposure_Train4RT')

    output_path = os.path.join(args.output_dir, f'{args.model_name}', f'{args.data_name}',
                               f'augmentation-{time_stamp}.txt')
    if not os.path.exists(os.path.dirname(output_path)):
        os.makedirs(os.path.dirname(output_path))
    args.log_file = output_path

    ori_dataset = AugDataset(data=train_data4dt, context_length=args.context_length, encoder_length=args.encoder_length,
                             aug_length=args.aug_length, item_size=args.item_size, ratio=args.ratio,
                             replace_strategy=args.replace_strategy)
    train_sampler = RandomSampler(ori_dataset)
    dataloader = DataLoader(ori_dataset, sampler=train_sampler, batch_size=args.batch_size)

    rt_weights = torch.load(args.model_path, map_location="cpu", weights_only=True)
    rt_max = rt_weights['global_pos_emb'].size(1) - 1
    dt_config = GPTConfig(args.item_size, args.context_length * 2, n_layer=args.nlayers, n_head=args.nhead,
                          n_embd=args.hidden_size, max_timestep=rt_max, model_type=args.model_type,
                          share_encoder=args.share_encoder, context_length=args.context_length,
                          behaviour_size=args.behaviour_size)
    model = RewardTransformer(dt_config).to(device)
    model.load_state_dict(rt_weights)
    del rt_weights
    max_step = rt_max
    if args.augment_strategy == 'bootstrap':
        rec_weights = torch.load(args.recommender_path, map_location="cpu", weights_only=True)
        rec_max = rec_weights['global_pos_emb'].size(1) - 1
        max_step = min(max_step, rec_max)
        rec_share_encoder = args.rec_share_encoder
        if rec_share_encoder is None:
            rec_share_encoder = torch.equal(rec_weights['state_encoder.embedding.weight'],
                                            rec_weights['action_embeddings.0.weight'])
        rec_config = GPTConfig(args.recommendation_item, args.context_length * 3, n_layer=args.nlayers, n_head=args.nhead,
                               n_embd=args.rec_hidden_size, max_timestep=rec_max, model_type=args.model_type,
                               share_para4decoder="head.weight" not in rec_weights, share_encoder=rec_share_encoder,
                               context_length=args.context_length, behaviour_size=args.behaviour_size)
        recommendation_model = GPT(rec_config).to(device)
        recommendation_model.load_state_dict(rec_weights)
        del rec_weights
    else:
        recommendation_model = None
    if args.encoder_length + args.aug_length - 1 > max_step:
        parser.error('Augmentation exceeds the checkpoint position embedding table')
    with open(args.log_file, 'w') as log:
        print(args, file=log)
    augmenter = RTAugmenter(model, dataloader, args, augment_strategy=args.augment_strategy,
                            recommendation_model=recommendation_model)

    augmenter.augment()
    count = augmenter.save_data(augment_save_path)
    summary = (f'Generated {len(augmenter.augment_data)} rollouts, '
               f'{count} unique training prefixes ending in simulated clicks. File: {augment_save_path}')
    print(summary)
    with open(args.log_file, 'a') as log:
        print(summary, file=log)
    if not count:
        print('No simulated clicks. Full sequences saved in .rollouts.txt. Check RT quality before training.')


if __name__ == '__main__':
    main()
