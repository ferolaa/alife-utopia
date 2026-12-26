"""Budgeted imitation study. Explicit commands only, with no final-test interface."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

import torch

from bc.artifacts import ROOT, new_output, sha256, write_json
from bc.data import verify_dataset
from dagger.analysis import analyze
from dagger.campaign import Campaign
from dagger.design import ARCHS, DATASET, METHODS, Plan, initial_data, source_manifest
from dagger.diagnostics import diagnose, result
from dagger.storage import journal, space, unpack
from dagger.verify import accounting, expected, verify


def export(campaign, output):
    """Human-readable summaries only. The DB retains the compact, full evidence."""
    log = campaign.log
    space(Path(output).resolve(), 64*1024**2)
    output = new_output(output)
    write_json(output/'review.json', verify(campaign, require='diagnostic'))
    write_json(output/'comparisons.json', analyze(log, campaign.plan))
    with (output/'events.jsonl').open('x') as f:
        for key, (meta, link) in log.index.items():
            record = dict(key=key, receipt=link, metadata=meta)
            if key.startswith('diagnostic/'):
                summary = result(log, key)
                summary.pop('families')
                record['summary'] = summary
            elif key.startswith('admission/'):
                record['sample'] = unpack(log.read(key))[1]
            f.write(json.dumps(record, allow_nan=False, separators=(',', ':'))+'\n')
    write_json(output/'complete.json', dict(head=log.head,
               files={p.name: sha256(p) for p in output.iterdir()}))
    return dict(directory=str(output), head=log.head)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('preflight', 'init', 'train', 'verify', 'diagnose', 'analyze', 'export'):
        cmd = commands.add_parser(name)
        cmd.add_argument('--data', type=Path, required=True)
        cmd.add_argument('--db', type=Path, required=True)
        if name == 'train':
            cmd.add_argument('--all', action='store_true')
            cmd.add_argument('--architecture', choices=ARCHS)
            cmd.add_argument('--seed', type=int, choices=range(8))
            cmd.add_argument('--method', choices=METHODS)
        if name == 'verify':
            cmd.add_argument('--head')
            cmd.add_argument('--require', choices=('partial','training','diagnostic'), default='partial')
        if name == 'export':
            cmd.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    plan, path = Plan(), args.db.resolve()
    if path == ROOT or ROOT in path.parents or path == args.data.resolve() or args.data.resolve() in path.parents:
        parser.error('use a separate external journal path')
    manifest = source_manifest(plan, DATASET)
    if args.command == 'preflight':
        verify_dataset(args.data, DATASET)
        fit, panels = expected(plan)
        return dict(**space(path, campaign=True), training_records=len(fit), panels=len(panels),
                    budgets={m: plan.budget(m, 40) for m in METHODS}, manifest=manifest['allocation'],
                    dataset=DATASET)
    if args.command == 'train':
        run = (args.architecture, args.seed, args.method)
        if (args.all and any(x is not None for x in run)) or (not args.all and None in run):
            parser.error('choose --all or specify one architecture, seed and method')
    writable = args.command in ('init', 'train', 'diagnose')
    if writable:
        space(path, campaign=True)
    data = initial_data(args.data)
    started = time.perf_counter()
    with journal(path, manifest, create=args.command == 'init', writable=writable,
                 expected_head=getattr(args, 'head', None)) as log:
        campaign = Campaign(log, plan, *data)
        if args.command in ('train', 'diagnose'):
            invocation = f'invocation/{len(log.index)}'
            log.add(invocation+'/start', dict(command=args.command, started_unix=time.time(),
                                               run=run if args.command == 'train' else None))
        if args.command == 'train':
            runs = ((a,s,m) for a,s in plan.pairs() for m in METHODS) if args.all else [run]
            for job in runs:
                print(json.dumps(campaign.fit(*job)), flush=True)
        elif args.command == 'diagnose':
            verify(campaign, require='training')
            diagnose(campaign)
        elif args.command == 'verify':
            return verify(campaign, args.require)
        elif args.command == 'analyze':
            verify(campaign, require='diagnostic')
            return analyze(log, plan)
        elif args.command == 'export':
            return export(campaign, args.out)
        if args.command in ('train', 'diagnose'):
            log.add(invocation+'/finish', dict(wall_seconds=time.perf_counter()-started))
        return dict(head=log.head, records=len(log.index), committed_cost=accounting(log),
                    command_seconds=time.perf_counter()-started)


if __name__ == '__main__':
    print(json.dumps(main(), indent=2, allow_nan=False))
