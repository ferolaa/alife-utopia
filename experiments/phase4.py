"""Closed balanced schedule. Scientific admission and deployment require separate approvals."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

import torch
from bc.artifacts import digest
from phase4.campaign import manifest, reconcile, reviewed, run_block, screen
from phase4.frozen import audit_inputs, historical
from phase4.journal import (capacity, database, external, lock, open_shard, put_json, restore)
from phase4.plan import allocation, config, require, schedule
from phase4.report import analyze, incomplete


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    subs = p.add_subparsers(dest='command', required=True)
    for name in ('plan', 'preflight', 'admit', 'status', 'block', 'restore', 'analyze', 'bounds'):
        cmd = subs.add_parser(name, allow_abbrev=False)
        if name == 'plan':
            cmd.add_argument('--out', type=Path, required=True)
            continue
        if name == 'restore':
            cmd.add_argument('--parts', type=Path, required=True)
            cmd.add_argument('--receipt', required=True)
            cmd.add_argument('--destination', type=Path, required=True)
            continue
        for input_name in ('data', 'training', 'diagnostic'):
            cmd.add_argument('--'+input_name, type=Path, required=True)
        if name == 'preflight':
            cmd.add_argument('--storage', type=Path, required=True)
            continue
        cmd.add_argument('--root', type=Path, required=True)
        if name == 'admit':
            cmd.add_argument('--approved-plan', required=True)
            cmd.add_argument('--authorize-metadata', action='store_true', required=True)
            continue
        cmd.add_argument('--admission', required=True)
        if name in ('block', 'status'):
            cmd.add_argument('--number', type=int, choices=range(8), required=True)
        if name == 'block':
            cmd.add_argument('--authorize-execution', action='store_true', required=True)
            cmd.add_argument('--head', required=True)
            cmd.add_argument('--prior-copies', nargs='*', default=[])
        if name == 'analyze':
            cmd.add_argument('--out', type=Path, required=True)
            cmd.add_argument('--copies', nargs=8, required=True)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    torch.set_num_threads(2)
    if args.command == 'plan':
        doc = allocation()
        put_json(args.out, doc)
        return dict(plan=digest(doc), counts=config()['counts'])
    if args.command == 'restore':
        return dict(restored_head=restore(args.parts, args.receipt, args.destination))
    with historical(args.training, 'training') as train, historical(args.diagnostic, 'diagnostic') as diag:
        prior, endpoints = audit_inputs(args.data, train, diag)
        if args.command == 'preflight':
            return dict(plan=digest(allocation()), endpoints=endpoints, historical_layouts=len(prior),
                        space=capacity(args.storage), training=train.head, diagnostic=diag.head)
        root = external(args.root)
        if args.command == 'admit':
            require(args.approved_plan == digest(allocation()), 'plan digest mismatch')
            return screen(root, prior, endpoints)
        doc = reviewed(root, args.admission, prior, endpoints)
        if args.command == 'block':
            return run_block(root, doc, args.number, train, args.head, args.prior_copies)
        with lock(root):
            if args.command == 'bounds':
                return incomplete(root, doc)
            if args.command == 'status':
                b = args.number
                with open_shard(database(root,b), manifest(doc,b)) as log:
                    return reconcile(log, doc, schedule(b), complete=False, deep=True)
            return analyze(root, doc, train, args.data, args.copies, args.out)


if __name__ == '__main__':
    os.umask(0o077)
    print(json.dumps(main(), indent=2, allow_nan=False))
