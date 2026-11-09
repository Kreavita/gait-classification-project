"""Exercise the real shell orchestration with recorded, synthetic Python commands."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.fixture
def chain(tmp_path):
    scripts = tmp_path / 'scripts'
    scripts.mkdir()
    for name in ('run_full_chain.sh', 'run_chain.sh'):
        shutil.copyfile(Path('scripts') / name, scripts / name)
    binary = tmp_path / 'bin'
    binary.mkdir()
    python = binary / 'python'
    python.write_text(f'#!{sys.executable}\n' + '''import json, os, sys
args = sys.argv[1:]
with open(os.environ['CHAIN_LOG'], 'a') as stream:
    stream.write(json.dumps({'args': args, 'cache': os.environ['CACHE_ROOT'],
                             'torch_home': os.environ['TORCH_HOME']}) + '\\n')
if (os.environ.get('FAIL_BAG_SMOKE') == '1' and args[0] == 'scripts/run_suite.py'
        and 'configs/suite_bag.yaml' in args and '--smoke-only' in args):
    sys.exit(2)
''')
    python.chmod(0o755)
    env = {**os.environ, 'PATH': str(binary) + os.pathsep + os.environ['PATH'],
           'DATA_ROOT': str(tmp_path / 'zips'), 'WORK_ROOT': str(tmp_path / 'work'),
           'CACHE_ROOT': str(tmp_path / 'cache'), 'RUNS_ROOT': str(tmp_path / 'runs'),
           'MANIFEST_ROOT': str(tmp_path / 'manifests'),
           'CHAIN_LOG': str(tmp_path / 'commands.jsonl'), 'TORCH_HOME': str(tmp_path / 'torch')}
    env.pop('REID_CACHE_ROOT', None)
    env.pop('RECORDING_METADATA', None)
    env.pop('REQUIRE_RECORDING_METADATA', None)
    def run(*args, fail=False):
        result = subprocess.run(['bash', str(scripts / 'run_full_chain.sh'), '--task', 'all', *args],
                                env={**env, 'FAIL_BAG_SMOKE': '1' if fail else '0'},
                                capture_output=True, text=True)
        assert Path(env['CHAIN_LOG']).exists(), result.stderr
        commands = [json.loads(line) for line in Path(env['CHAIN_LOG']).read_text().splitlines()]
        return result, commands, env
    return run


def test_all_smokes_precede_training_and_use_separate_reid_cache(chain):
    result, commands, env = chain('--resume', '--seeds', '42', '43', '44')
    assert result.returncode == 0, result.stderr
    suite_calls = [c for c in commands if c['args'][0] == 'scripts/run_suite.py']
    assert len(suite_calls) == 6
    assert all('--smoke-only' in c['args'] for c in suite_calls[:3])
    assert all('--skip-smoke' in c['args'] for c in suite_calls[3:])
    assert all('--resume' in c['args'] and c['args'][-3:] == ['42', '43', '44'] for c in suite_calls)
    assert sum(c['args'][0] == 'scripts/audit_dataset.py' for c in commands) == 1
    audit_call = next(c for c in commands if c['args'][0] == 'scripts/audit_dataset.py')
    assert '--label-policy' in audit_call['args']
    assert '--require-metadata' not in audit_call['args']
    for c in suite_calls:
        assert c['cache'] == env['CACHE_ROOT'] + ('_reid' if 'configs/suite_reid.yaml' in c['args'] else '')
        assert c['torch_home'] == env['TORCH_HOME']


def test_any_blocked_smoke_prevents_all_training(chain):
    result, commands, _ = chain(fail=True)
    assert result.returncode == 2
    assert not any('--skip-smoke' in c['args'] for c in commands)
    assert not any('configs/suite_reid.yaml' in c['args'] for c in commands)


def test_smoke_only_never_starts_training(chain):
    result, commands, _ = chain('--smoke-only')
    assert result.returncode == 0, result.stderr
    assert len([c for c in commands if c['args'][0] == 'scripts/run_suite.py']) == 3
    assert not any('--skip-smoke' in c['args'] for c in commands)
