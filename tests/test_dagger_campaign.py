"""End-to-end engineering checks with 61 synthetic rows and isolated technical worlds."""
import json
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT)]
from bc.training import Config, Trainer
from dagger import campaign, diagnostics
from dagger.analysis import analyze
from dagger.campaign import Campaign, checkpoint_key, train_keys
from dagger.design import METHODS, Plan, Rows, source_manifest
from dagger.diagnostics import EXPERT, UNIFORM, diagnose, evaluation_keys, result
from dagger.learning import fingerprint
from dagger.storage import journal, unpack
from dagger.verify import accounting, verify
from experiments.dagger import export
from v2.care_task import CareTask
from v2.evaluation import state_hash


@pytest.fixture(autouse=True)
def guard(monkeypatch):
    original = CareTask.initialize
    def isolated(self, seed, condition, split):
        assert split == 'technical' and seed in {9000211, 9000212, 9000213, 9000214, 9000221, 9000222}
        return original(self, seed, condition, split)
    monkeypatch.setattr(CareTask, 'initialize', isolated)
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def fixture():
    plan, g = Plan(True), torch.Generator().manual_seed(811)
    def rows(n):
        return Rows(torch.randn(n, 12, generator=g), torch.randint(6, (n,), generator=g))
    return plan, rows(plan.size), rows(13)


def test_complete_fixture_matrix_and_paired_diagnostics(tmp_path, monkeypatch):
    plan, rows, held = fixture()
    db = tmp_path/'campaign.db'
    manifest = source_manifest(plan, 'fixture')
    with journal(db, manifest, create=True, writable=True) as log:
        runs = Campaign(log, plan, rows, held)
        for a, s in plan.pairs():
            fixed, matched, dagger = [runs.fit(a, s, m) for m in METHODS]
            assert fixed['additional_labels'] == 0
            assert matched['additional_labels'] == dagger['additional_labels'] == 160
            assert matched['incremental_cost']['expert_controlled'] > 160
            assert matched['incremental_cost']['student_controlled'] == 0
            assert dagger['incremental_cost']['expert_controlled'] == 0
            assert dagger['incremental_cost']['expert_rows'] == 160
            assert dagger['incremental_cost']['expert_forward_calls'] == 4
            assert dagger['incremental_cost']['families'] == 8
            endings = [log.meta(checkpoint_key(a, s, m, 40)) for m in METHODS]
            for k in ('initial', 'fork'):
                assert endings[0][k] == endings[1][k] == endings[2][k]
            for k in ('shuffle', 'order'):
                assert endings[1]['states'][k] == endings[2]['states'][k]
            assert endings[1]['aggregate'] != endings[2]['aggregate']
            assert len({e['budget']['presentations'] for e in endings}) == 1
            assert endings[0]['budget']['presentations'] == 61*40
        assert len([key for key in log.index if key.startswith('fit/')]) == 4*(9+32*3)
        assert len([key for key in log.index if key.startswith('rollout/expert/')]) == 4
        assert accounting(log)['physical_updates'] == 4*(8+32*3)
        # An independent call through the unchanged BC trainer must reach the same final state.
        trainer = Trainer(Config('original', 0), 'fixture')
        for i in range(41):
            if i:
                trainer.step(rows.x, rows.y)
            states = log.meta(checkpoint_key('original', 0, 'fixed', i))['states']
            assert states['weights'] == state_hash(trainer.policy)
            assert states['adam'] == fingerprint(trainer.optimizer.state_dict())
            assert states['shuffle'] == fingerprint(trainer.generator.get_state())
        assert verify(runs, 'training')['diagnostics_missing'] == 74
        assert diagnose(runs)['panels'] == 74
        final = log.head
        monkeypatch.setattr(diagnostics, 'collect_panel', lambda *a, **k: pytest.fail('recollection'))
        diagnose(runs)
        assert final == log.head
        with pytest.raises(ValueError, match='closed'):
            runs.fit('deep', 1, 'fixed')
    with journal(db, manifest, expected_head=final) as log:
        runs = Campaign(log, plan, rows, held)
        verified = verify(runs, 'diagnostic')
        assert verified['training_missing'] == verified['diagnostics_missing'] == 0
        assert len(verified['endpoints']) == 12
        for key in (EXPERT, UNIFORM):
            assert result(log, key)['summary']['trials'] == 4
        for key, (_,_,m,i,mode) in evaluation_keys(plan):
            report = result(log, key)
            by = report['by_orientation']
            assert by['east']['families'] + by['non_east']['families'] == 4
            assert sum(by[d]['families'] for d in ('north','east','south','west')) == 4
            scores = report['diagnostics']
            for role in ('student_states', 'teacher_states'):
                assert scores['original_training'][role]['overlap']['reference_rows'] == 61
                current = scores['model_training'][role]
                assert current['overlap']['reference_rows'] == plan.budget(m,i)['aggregate_rows']
                if mode == 'greedy':
                    for weight in ('decision_weighted','unique_observation_weighted'):
                        measures = current['all'][weight]
                        assert measures['argmax_agreement'] == measures['executed_agreement']
            assert scores['diagnostic_teacher_coverage']['all']['decisions'] > 0
        stats = analyze(log, plan)
        assert len(stats['contrasts']) == 3 and stats['families_per_seed'] == 4
        output = tmp_path/'export'
        export(runs, output)
        assert json.loads((output/'complete.json').read_text())['head'] == final
        assert 'student_trace' not in (output/'events.jsonl').read_text()


def test_resume_after_collection_before_admission_and_mid_round(tmp_path, monkeypatch):
    plan, rows, held = fixture()
    manifest = source_manifest(plan, 'fixture')
    db = tmp_path/'restart.db'
    args = ('original', 0, 'dagger')
    raw, labels = train_keys(*args, 1)
    with journal(db, manifest, create=True, writable=True) as log:
        runs = Campaign(log, plan, rows, held)
        with pytest.raises(ValueError, match='incomplete'):
            verify(runs, 'training')
        with monkeypatch.context() as scope:
            def interrupted(*args):
                raise InterruptedError
            scope.setattr(campaign, 'admit', interrupted)
            with pytest.raises(InterruptedError):
                runs.fit(*args)
        assert raw in log.index and labels not in log.index
        receipt = log.link(raw)
    with journal(db, manifest, writable=True) as log:
        runs = Campaign(log, plan, rows, held)
        with monkeypatch.context() as scope:
            add = log.add
            def stop(key, *a):
                if key == checkpoint_key(*args, 12):
                    raise InterruptedError
                return add(key, *a)
            scope.setattr(log, 'add', stop)
            with pytest.raises(InterruptedError):
                runs.fit(*args)
        assert log.link(raw) == receipt
        assert labels in log.index
        assert log.meta(labels)['expert_rows'] == 40
        sample, audit = unpack(log.read(labels))
        assert sample['label'].shape == (40,)
        assert sum(audit['composition']['admitted']['roles']) == 40
        assert sum(audit['composition']['admitted']['tick_deciles']) == 40
    with journal(db, manifest, writable=True) as log:
        runs = Campaign(log, plan, rows, held)
        assert runs.fit(*args)['additional_labels'] == 160
        first = log.head
        runs.fit(*args)
        assert log.head == first
        observed = [log.meta(checkpoint_key(*args, i)) for i in range(41)]
    with journal(tmp_path/'clean.db', manifest, create=True, writable=True) as log:
        Campaign(log, plan, rows, held).fit(*args)
        for i in range(41):
            other = log.meta(checkpoint_key(*args, i))
            for field in ('states', 'budget', 'aggregate', 'scores'):
                assert observed[i][field] == other[field]


def test_short_trajectory_is_preserved_and_blocks_admission(tmp_path, monkeypatch):
    plan, rows, held = fixture()
    manifest = source_manifest(plan, 'fixture')
    db = tmp_path/'short.db'
    collect = campaign.collect_panel

    def synthetic_short(*args):
        panel = collect(*args)
        w = panel.worlds[0]
        stop = w['adult_decisions']
        w.update(adult_decisions=19, parent_death_tick=19, pup_death_tick=26)
        # Artificially truncate one technical fixture only. Leave a coherent actor clock.
        for k, values in panel.arrays.items():
            panel.arrays[k] = values[list(range(19))+list(range(stop, len(values)))]
        return panel

    monkeypatch.setattr(campaign, 'collect_panel', synthetic_short)
    with journal(db, manifest, create=True, writable=True) as log:
        runs = Campaign(log, plan, rows, held)
        args = ('deep', 1, 'matched')
        raw, labels = train_keys(*args, 1)
        with pytest.raises(ValueError, match='short trajectory'):
            runs.fit(*args)
        assert raw in log.index and labels not in log.index
        assert checkpoint_key(*args, 9) not in log.index
        assert unpack(log.read(raw))[1]['worlds'][0]['adult_decisions'] == 19
        log.add('invocation/1/start', dict(command='train'))
        assert accounting(log)['incomplete_commands'] == ['invocation/1']
