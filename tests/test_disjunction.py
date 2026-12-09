import csv
import os
import subprocess
import sys
from collections import Counter

import numpy as np
import pytest
import torch

from minigrid.custom_scripts import disjunction_tasks as tasks
from minigrid.custom_scripts import evaluate
from minigrid.custom_scripts.pickup_disjunction import PickupDisjunction
from minigrid.custom_scripts.pickup_tasks import COLORS


def face_object(env, obj):
    for x in range(env.width):
        for y in range(env.height):
            if env.grid.get(x, y) is obj:
                for direction, (dx, dy) in enumerate(((1, 0), (0, 1), (-1, 0), (0, -1))):
                    if env.grid.get(x-dx, y-dy) is None:
                        env.agent_pos, env.agent_dir = (x-dx, y-dy), direction
                        return
    raise AssertionError("No adjacent empty cell")


def test_split_and_scene_semantics():
    assert len(tasks.SEEN_OR_TASKS) == 12 and len(tasks.TEST_TASKS) == 3
    assert len(tasks.TRAIN_OR_TASKS) == 24
    assert Counter(c for t in tasks.SEEN_OR_TASKS for c in t.colors) == dict.fromkeys(COLORS, 4)
    assert Counter(c for t in tasks.TEST_TASKS for c in t.colors) == dict.fromkeys(COLORS, 1)
    env = PickupDisjunction()
    for task in tasks.TASKS:
        for condition in (tasks.CONDITIONS if task.kind != "positive" else (None,)):
            for seed in range(3):
                obs, _ = env.reset(seed=seed, options={"task": task.id, "condition": condition})
                objects = [o for o in env.grid.grid if o and o.can_pickup()]
                assert len(objects) == len({o.color for o in objects}) == 3
                matches = {o for o in objects if task.matches(o)}
                assert len(matches) == (2 if condition == "both" else 1)
                assert set(env.instrs.desc.obj_set) == matches
                if condition in ("first-only", "second-only"):
                    assert {o.color for o in matches} == {task.colors[condition == "second-only"]}
                assert obs["mission"] == task.mission
                env.check_objs_reachable()
    counts = Counter()
    for seed in range(400):
        env.reset(seed=seed)
        assert env.task in tasks.TRAIN_TASKS
        counts[env.task.kind] += 1
        if env.task.kind != "positive":
            counts[env.scene_condition] += 1
    assert 160 < counts['positive'] < 240
    assert all(40 < counts[c] < 100 for c in tasks.CONDITIONS)
    env.close()


def test_paired_scenes_are_identical_across_instructions_and_order():
    env = PickupDisjunction()
    targets = Counter()
    for seed in range(20):
        scenes = []
        for task in tasks.TEST_TASKS:
            for colors in (task.colors, task.colors[::-1]):
                task = tasks.DisjunctionTask(colors)
                obs, _ = env.reset(seed=seed, options={"task": task.id, "paired": True})
                matches = env.instrs.desc.obj_set
                assert len(matches) == 1
                assert obs['mission'] == task.mission
                targets[matches[0].color] += 1
                scenes.append((env.grid.encode().copy(), tuple(env.agent_pos), env.agent_dir))
        for grid, pos, direction in scenes[1:]:
            np.testing.assert_array_equal(grid, scenes[0][0])
            assert (pos, direction) == scenes[0][1:]
    assert targets == dict.fromkeys(COLORS, 20)
    env.close()


def test_five_objects_semantics_and_sampling():
    env = PickupDisjunction(scene_setup='five-objects')
    sets = tasks.get_instruction_sets('five-objects')
    assert len(sets['unseen']) == 9 and len(sets['seen']) == 54
    assert len(env.positive_tasks) == 18 and len(env.or_tasks) == 72
    assert not set(sets['unseen']) & set(env.training_tasks)
    singleton_types = set()
    for task in tasks.ALL_TASK_BY_ID.values():
        for condition in (tasks.CONDITIONS if task.kind != 'positive' else (None,)):
            for seed in range(3):
                obs, _ = env.reset(seed=seed, options={'task': task.id, 'condition': condition})
                objects = [o for o in env.grid.grid if o and o.can_pickup()]
                counts = Counter(o.type for o in objects)
                assert len(objects) == len({(o.type,o.color) for o in objects}) == 5
                assert set(counts) == {'ball','key','box'} and sorted(counts.values()) == [1,2,2]
                singleton_types.update(t for t,n in counts.items() if n == 1)
                matches = {o for o in objects if task.matches(o)}
                assert len(matches) == (2 if condition == 'both' else 1)
                assert set(env.instrs.desc.obj_set) == matches
                if condition in ('first-only','second-only'):
                    assert {o.color for o in matches} == {task.colors[condition == 'second-only']}
                assert all(any(o.type == kind and o.color in task.colors for o in objects)
                           for kind in counts if kind != task.object_type)
                assert obs['mission'] == task.mission
                env.check_objs_reachable()
    assert singleton_types == {'ball','key','box'}
    counts, kinds = Counter(), Counter()
    for seed in range(600):
        env.reset(seed=seed)
        assert env.task in env.training_tasks
        counts[env.task.kind] += 1
        kinds[env.task.object_type] += 1
    assert 250 < counts['positive'] < 350
    assert all(150 < n < 250 for n in kinds.values())
    env.close()


def test_five_object_paired_scenes():
    env = PickupDisjunction(scene_setup='five-objects')
    for kind in ('ball','key','box'):
        for seed in range(20):
            scenes = []
            for base in tasks.TEST_TASKS:
                for colors in (base.colors, base.colors[::-1]):
                    task = tasks.DisjunctionTask(colors, kind)
                    env.reset(seed=seed, options={'task':task.id,'paired':True})
                    objects = [o for o in env.grid.grid if o and o.can_pickup()]
                    assert len(objects) == 5 and sum(task.matches(o) for o in objects) == 1
                    assert {o.type for o in objects} == {'ball','key','box'}
                    scenes.append((env.grid.encode().copy(),tuple(env.agent_pos),env.agent_dir))
            for grid,pos,direction in scenes[1:]:
                np.testing.assert_array_equal(grid,scenes[0][0])
                assert (pos,direction) == scenes[0][1:]
    env.close()


@pytest.mark.parametrize('cost', [0.1, 1])
@pytest.mark.parametrize('stop,first_only', [(False, True), (True, False), (False, False)])
@pytest.mark.parametrize('scene_setup', ['three-balls', 'five-objects'])
def test_reward_rules_and_reset(cost, stop, first_only, scene_setup):
    env = PickupDisjunction(step_cost=cost, terminate_on_wrong_pickup=stop,
                            first_pickup_reward_only=first_only, scene_setup=scene_setup)
    options = {'task': tasks.TEST_TASKS[0].id, 'condition': 'both'}
    env.reset(seed=3, options=options)
    correct = next(o for o in env.grid.grid if o and env.task.matches(o))
    wrong = next(o for o in env.grid.grid if o and o.can_pickup() and not env.task.matches(o))
    face_object(env, wrong)
    _, reward, done, _, info = env.step(env.actions.pickup)
    assert reward == -2-cost and done == stop and info['wrong_pickup']
    if not stop:
        env.step(env.actions.drop)
        face_object(env, correct)
        _, reward, done, _, info = env.step(env.actions.pickup)
        assert reward == (0 if first_only else 10)-cost and done and info['success']
    env.reset(seed=3, options=options)
    correct = next(o for o in env.grid.grid if o and env.task.matches(o))
    face_object(env, correct)
    _, reward, done, _, info = env.step(env.actions.pickup)
    assert reward == 10-cost and done and info['success']
    env.close()


@pytest.mark.parametrize('scene_setup', ['three-balls', 'five-objects'])
@pytest.mark.parametrize('agent', ['gru', 'frozen-flan'])
def test_training_resume_and_evaluation(tmp_path, monkeypatch, agent, scene_setup):
    command = [sys.executable, '-m', 'minigrid.custom_scripts.train', '--task-family', 'disjunction',
               '--agent', agent, '--model', 'smoke', '--frames', '32', '--procs', '1',
               '--frames-per-proc', '16', '--batch-size', '16', '--epochs', '1', '--threads', '1',
               '--device', 'cpu', '--terminate-on-wrong-pickup', '--step-cost', '.1',
               '--scene-setup', scene_setup]
    if agent == 'frozen-flan':
        pytest.importorskip('transformers')
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast, T5Config, T5EncoderModel
        vocab = {w:i for i,w in enumerate(['[PAD]','[UNK]']+sorted({w for t in tasks.get_training_tasks(scene_setup) for w in t.mission.split()}))}
        backend = Tokenizer(WordLevel(vocab, unk_token='[UNK]'))
        backend.pre_tokenizer = Whitespace()
        model_dir = tmp_path/'tiny_t5'
        PreTrainedTokenizerFast(tokenizer_object=backend, pad_token='[PAD]', unk_token='[UNK]').save_pretrained(model_dir)
        T5EncoderModel(T5Config(vocab_size=len(vocab),d_model=16,d_ff=32,d_kv=4,num_layers=1,num_heads=2)).save_pretrained(model_dir)
        command += ['--llm-model',str(model_dir)]
    env_vars = dict(os.environ, RL_STORAGE=str(tmp_path/'runs'))
    subprocess.run(command, env=env_vars, check=True, capture_output=True, text=True)
    checkpoint = tmp_path/'runs/smoke/status.pt'
    before = torch.load(checkpoint,weights_only=True)
    assert before['num_frames']==32 and before['training_config']['task_family']=='disjunction'
    assert before['environment_config']['objects']==(5 if scene_setup == 'five-objects' else 3)
    if agent=='gru': assert 'or' in before['vocab'] and 'not' not in before['vocab']
    command[command.index('--frames')+1] = '64'
    subprocess.run(command,env=env_vars,check=True,capture_output=True,text=True)
    after = torch.load(checkpoint,weights_only=True)
    assert after['num_frames']==64 and after['update']>before['update']
    if agent=='frozen-flan':
        assert all(torch.equal(v,after['model_state'][k]) for k,v in before['model_state'].items() if k.startswith('encoder.'))
    torch.set_num_threads(1)
    for group,expected in [('unseen',18),('seen',84)]:
        output=tmp_path/group
        evaluate.evaluate(checkpoint,output,group,[0,1],torch.device('cpu'))
        rows=list(csv.DictReader((output/'episodes.csv').open()))
        assert len(rows)==expected * (3 if scene_setup == 'five-objects' else 1)
        assert {r['object_type'] for r in rows} == ({'ball','key','box'} if scene_setup == 'five-objects' else {'ball'})
        assert {r['wording_order'] for r in rows}=={'canonical','reversed'}
        assert {r['scene_condition'] for r in rows} >= set(tasks.CONDITIONS)
        assert all(float(r['original_return'])==pytest.approx(10*int(r['success'])-2*int(r['wrong_pickups'])-.1*int(r['episode_length'])) for r in rows)
        summaries=list(csv.DictReader((output/'summary.csv').open()))
        assert {'condition:first-only','condition:second-only','condition:both','overall'} <= {r['instruction_id'] for r in summaries}
    evaluate.evaluate(checkpoint,tmp_path/'paired','unseen',[0],torch.device('cpu'),paired=True)
    paired=list(csv.DictReader((tmp_path/'paired/episodes.csv').open()))
    assert len(paired)==(18 if scene_setup == 'five-objects' else 6) and {r['paired_scene'] for r in paired}=={'True'}
    assert {r['wording_order'] for r in paired}=={'canonical','reversed'}
    monkeypatch.setattr(evaluate, 'RESULTS_DIR_DEFAULT', tmp_path/'results/evaluation')
    evaluate.main(['--checkpoint',str(checkpoint),'--instruction-set','unseen',
                   '--tasks',tasks.TEST_TASKS[0].id,'--scene-seeds','0','--device','cpu','--threads','1'])
    suffix = 'five_objects_' if scene_setup == 'five-objects' else ''
    assert (tmp_path/f'results/evaluation_disjunction_{suffix}unseen/smoke/summary.csv').exists()
    with pytest.raises(ValueError, match='selected instruction set'):
        evaluate.evaluate(checkpoint,tmp_path/'invalid','seen',[0],torch.device('cpu'),
                          task_ids=[tasks.TEST_TASKS[0].id])
    assert not (tmp_path/'invalid').exists()
    failed=command.copy()
    failed[failed.index('--task-family')+1]='negation'
    failed[failed.index('--scene-setup')+1]='mixed'
    result=subprocess.run(failed,env=env_vars,capture_output=True,text=True)
    assert result.returncode != 0 and 'Checkpoint task_family differs' in result.stderr
