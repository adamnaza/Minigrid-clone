"""Offline frozen-encoder training, resume, and evaluation across all four environments."""
import csv
import os
import subprocess
import sys

import pytest
import torch

from minigrid.custom_scripts import evaluate
from minigrid.custom_scripts import disjunction_tasks
from minigrid.custom_scripts.pickup_tasks import TASKS

SETUPS = [('negation', 'two-balls'), ('negation', 'mixed'),
          ('disjunction', 'three-balls'), ('disjunction', 'five-objects')]


@pytest.fixture
def encoder_path(tmp_path):
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, T5Config, T5EncoderModel
    words = sorted({w for t in (*TASKS, *disjunction_tasks.ALL_EVALUATION_TASKS) for w in t.mission.split()})
    vocab = {w: i for i,w in enumerate(['[PAD]', '[UNK]'] + words)}
    backend = Tokenizer(WordLevel(vocab, unk_token='[UNK]'))
    backend.pre_tokenizer = Whitespace()
    path = tmp_path/'tiny_t5'
    PreTrainedTokenizerFast(tokenizer_object=backend, pad_token='[PAD]', unk_token='[UNK]').save_pretrained(path)
    T5EncoderModel(T5Config(vocab_size=len(vocab), d_model=32, d_ff=32,
                           d_kv=8, num_layers=1, num_heads=4)).save_pretrained(path)
    return path


@pytest.mark.parametrize('family,scene', SETUPS)
@pytest.mark.parametrize('no_projection', [False, True])
def test_training_resume_evaluation(tmp_path, encoder_path, family, scene, no_projection):
    command = [sys.executable, '-m', 'minigrid.custom_scripts.train',
               '--agent', 'frozen-flan', '--llm-model', str(encoder_path),
               '--task-family', family, '--scene-setup', scene, '--model', 'smoke',
               '--frames', '16', '--procs', '1', '--frames-per-proc', '8',
               '--batch-size', '8', '--epochs', '1', '--threads', '1', '--device', 'cpu',
               '--terminate-on-wrong-pickup', '--step-cost', '.1']
    if no_projection:
        command.append('--no-text-projection')
    env_vars = dict(os.environ, RL_STORAGE=str(tmp_path/'runs'))
    def run(cmd):
        result = subprocess.run(cmd, env=env_vars, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
    run(command)
    checkpoint = tmp_path/'runs/smoke/status.pt'
    before = torch.load(checkpoint, weights_only=True)
    assert before['training_config']['no_text_projection'] is no_projection
    assert any(k.startswith('projection.') for k in before['model_state']) != no_projection
    command[command.index('--frames')+1] = '32'
    run(command)
    after = torch.load(checkpoint, weights_only=True)
    assert after['num_frames'] == 32 and after['update'] > before['update']
    assert all(torch.equal(v, after['model_state'][k]) for k,v in before['model_state'].items()
               if k.startswith('encoder.'))
    assert any(not torch.equal(v, after['model_state'][k]) for k,v in before['model_state'].items()
               if k.startswith('actor.'))
    torch.set_num_threads(1)
    for subset in ('seen','unseen'):
        sets = disjunction_tasks.get_instruction_sets(scene) if family=='disjunction' else evaluate.INSTRUCTION_SETS
        task = sets[subset][0]
        evaluate.evaluate(checkpoint, tmp_path/subset, subset, [0], torch.device('cpu'), task_ids=[task.id])
        rows = list(csv.DictReader((tmp_path/subset/'episodes.csv').open()))
        assert len(rows) == (3 if family=='disjunction' else 1)
        assert {r['no_text_projection'] for r in rows} == {str(no_projection)}
        assert {r['scene_setup'] for r in rows} == {scene}
    incompatible = ([x for x in command if x != '--no-text-projection'] if no_projection
                    else command + ['--no-text-projection'])
    result = subprocess.run(incompatible, env=env_vars, capture_output=True, text=True)
    assert result.returncode != 0 and 'Checkpoint text projection differs' in result.stderr
    assert torch.load(checkpoint, weights_only=True)['num_frames'] == 32


def test_legacy_projected_checkpoint(tmp_path, encoder_path):
    from minigrid.custom_scripts.pickup_negation import PickupNegation
    from minigrid.custom_scripts.frozen_llm_model import FrozenLLMACModel
    from minigrid.custom_scripts.frozen_llm_preprocessor import get_obss_preprocessor
    env = PickupNegation()
    space, _ = get_obss_preprocessor(env.observation_space, str(encoder_path))
    model = FrozenLLMACModel(space, env.action_space, model_name=str(encoder_path))
    checkpoint = tmp_path/'status.pt'
    torch.save({'num_frames':32, 'training_config':{'agent':'frozen-flan', 'llm_model':str(encoder_path),
                'correct_reward':10, 'wrong_reward':-2, 'step_cost':0},
                'model_state':model.state_dict()}, checkpoint)
    loaded_env, loaded, _, metadata = evaluate.load_agent(checkpoint, torch.device('cpu'))
    assert isinstance(loaded.projection, torch.nn.Linear)
    assert loaded.text_embedding_size == 128 and not metadata['no_text_projection']
    for k,v in model.state_dict().items():
        torch.testing.assert_close(v, loaded.state_dict()[k])
    env.close(); loaded_env.close()
