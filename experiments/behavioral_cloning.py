"""Single-run BC commands for later authorized use. No final panel is available."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

import torch

from bc.data import collect_dataset
from bc.evaluation import evaluate_run
from bc.training import Config, PARAMETERS, train


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    collect = sub.add_parser('collect', help='collect both fixed demonstration splits')
    fit = sub.add_parser('train', help='train one initialization through epoch 40')
    evaluate = sub.add_parser('evaluate', help='one frozen diagnostic panel')
    for command in (collect, fit, evaluate):
        command.add_argument('--out', required=True, type=Path, help='new directory outside checkout')
    fit.add_argument('--data', required=True, type=Path)
    fit.add_argument('--architecture', required=True, choices=PARAMETERS)
    fit.add_argument('--seed', required=True, type=int)
    fit.add_argument('--shuffle-seed', default=1729, type=int)
    evaluate.add_argument('--policy', required=True, choices=('teacher', 'uniform', 'untrained', 'final'))
    evaluate.add_argument('--run', type=Path, help='required for final and untrained')
    evaluate.add_argument('--mode', choices=('greedy', 'sampled'), help='required for neural policies')
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    if args.command == 'collect':
        return collect_dataset(args.out)
    if args.command == 'train':
        return train(args.data, args.out, Config(args.architecture, args.seed, args.shuffle_seed))
    return evaluate_run(args.out, args.policy, args.run, args.mode)


if __name__ == '__main__':
    print(main())
