"""Single, lazy command router. Help never starts an experiment."""
import argparse
import importlib
import os
from pathlib import Path
import sys

from gpufault.io import ROOT

METHODS = ('scale', 'propagation', 'rdg-direction', 'instruction-bit', 'combined', 'semantic-message')
TASKS = {
    'semantic-encoder': 'gpufault.training.semantic_encoder',
    'prepare-classical': 'gpufault.data.prepare_classical_features',
    'prepare-opcode': 'gpufault.data.prepare_opcode_features',
    'classical': 'gpufault.training.train_classical_baselines',
    'freeze': 'gpufault.evaluation.freeze_classical_baselines',
    'final-test': 'gpufault.evaluation.evaluate_frozen_baselines',
    'robustness': 'gpufault.training.run_feature_robustness',
    'statistics': 'gpufault.analysis.explore_data',
    'sensitivity': 'gpufault.analysis.analyze_input_sensitivity',
    'dynamic-analysis': 'gpufault.analysis.analyze_dynamic_inputs',
    'instruction-audit': 'gpufault.data.audit_instruction_mapping',
    'profiles': 'gpufault.evaluation.diagnose_input_profiles',
}


def forwarded(call, args):
    previous = sys.argv
    sys.argv = [previous[0], *args]
    try:
        return call()
    finally:
        sys.argv = previous


def main(argv=None):
    parser = argparse.ArgumentParser(description='GPUFaultDetection: one environment, one entry point')
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('doctor', help='Verify dependencies and CUDA')
    p.add_argument('--cuda', action='store_true')
    p = commands.add_parser('data', help='Import/verify public data; create immutable splits')
    p.add_argument('action', choices=['import', 'verify', 'split'])
    p.add_argument('--archive', type=Path)
    p.add_argument('--allow-final-test', action='store_true')
    commands.add_parser('prepare', help='Build graph features once, or verify existing files')
    for command in ('run', 'analyze'):
        p = commands.add_parser(command, add_help=False, help='Candidate lifecycle' if command == 'run' else 'Analyze candidates only')
        p.add_argument('method', choices=METHODS)
    p = commands.add_parser('task', add_help=False, help='Supporting preprocessing, statistics and classical tasks')
    p.add_argument('task', choices=tuple(TASKS))
    p.add_argument('--allow-final-test', action='store_true')
    p = commands.add_parser('audit', help='Verify frozen source/data/results and saved metrics')
    p.add_argument('--scope', choices=['all', 'data', 'results'], default='all')
    p.add_argument('--metrics', action='store_true')
    p = commands.add_parser('reproduce', help='Replay the original source in an isolated directory')
    p.add_argument('recipe', help='list, prepare, or a recipe from list')
    p.add_argument('--directory', type=Path, default=Path('results/reproductions/historical'))
    p.add_argument('--allow-final-test', action='store_true')
    p = commands.add_parser('env', help='Switch dependencies in the SAME .venv, explicitly')
    p.add_argument('--profile', choices=['current', 'historical-classical'], default='current')
    p = commands.add_parser('package', help='Export portable code + results, including checkpoints')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--code-only', action='store_true')
    commands.add_parser('test', help='Synthetic/protocol tests without real training')
    raw = list(sys.argv[1:] if argv is None else argv)
    replay_arguments = []
    if raw[:1] == ['reproduce'] and '--' in raw:
        separator = raw.index('--')
        replay_arguments, raw = raw[separator+1:], raw[:separator]
    args, extra = parser.parse_known_args(raw)
    if extra and args.command not in ('run', 'analyze', 'task'):
        parser.error('Unrecognized arguments: '+' '.join(extra))
    os.chdir(ROOT)
    if args.command in ('run', 'analyze'):
        from gpufault.reproduction import require_environment
        require_environment('current')
        from gpufault.training.engine import main as run
        if args.command == 'analyze':
            if '--stage' in extra or any(x.startswith('--stage=') for x in extra):
                parser.error('analyze does not accept --stage')
            extra = ['--stage', 'analyze', *extra]
        return forwarded(lambda: run(args.method.replace('-', '_')), extra)
    if args.command == 'task':
        if args.task == 'final-test' and not args.allow_final_test:
            parser.error('final-test requires --allow-final-test after freezing the model')
        return forwarded(importlib.import_module(TASKS[args.task]).main, extra)
    from gpufault import reproduction as r
    if args.command == 'doctor':
        return r.doctor(args.cuda)
    if args.command == 'audit':
        return r.audit(args.scope, args.metrics)
    if args.command == 'env':
        return r.switch_environment(args.profile)
    if args.command == 'package':
        return r.package(args.out, not args.code_only)
    if args.command == 'test':
        import subprocess
        raise SystemExit(subprocess.call([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], cwd=ROOT))
    if args.command == 'reproduce':
        if args.recipe == 'list':
            for name, (profile, module) in r.RECIPES.items():
                print(f'{name:20s} {profile:22s} {module or "unittest"}')
            return
        if args.recipe == 'prepare':
            print(r.prepare_replay(args.directory))
            return
        return r.replay(args.recipe, args.directory, replay_arguments, args.allow_final_test)
    if args.command == 'data':
        if args.action == 'import':
            if args.archive is None:
                parser.error('data import requires --archive')
            return r.import_data(args.archive)
        if args.action == 'verify':
            report = r.verify_manifest(ROOT/'reproducibility/public_dataset.json')
            print(__import__('json').dumps(report, ensure_ascii=False, indent=2))
            if report['status'] != 'passed':
                raise SystemExit(1)
            return
        if (ROOT/'datasets/splits').exists():
            print('Frozen split files verified:', r.verify_splits())
            return
        if not args.allow_final_test:
            parser.error('Creating frozen train/validation/test files requires data split --allow-final-test')
        from gpufault.data import create_input_splits
        temporary = ROOT/'tmp/split-preparation'
        if temporary.exists():
            parser.error('tmp/split-preparation exists; inspect/remove it before retrying')
        forwarded(create_input_splits.main, ['--output-root', str(temporary/'splits'),
                                           '--report', str(temporary/'audit.json')])
        historical = ROOT/'results/input_split_audit.json'
        if historical.exists():
            expected = r.read_json(historical)['programs']
            actual = r.read_json(temporary/'audit.json')['programs']
            for program in expected:
                for split in expected[program]['splits']:
                    if actual[program]['splits'][split]['output_sha256'] != expected[program]['splits'][split]['output_sha256']:
                        raise ValueError(f'Rebuilt frozen split differs: {program}/{split}')
        else:
            historical.parent.mkdir(parents=True, exist_ok=True)
            __import__('shutil').copy2(temporary/'audit.json', historical)
        (temporary/'splits').replace(ROOT/'datasets/splits')
        print('Frozen splits created and verified:', r.verify_splits())
        return
    if args.command == 'prepare':
        from gpufault.data.graph_data import prepare_all
        from gpufault.data.prepared import load_prepared
        programs = r.read_json(ROOT/'config/input_split.json')['programs']
        destination = ROOT/'results/graph_preparation'
        if destination.exists():
            for program in programs:
                load_prepared(program)
            print('Existing graphs verified; Word2Vec was not retrained')
        else:
            r.verify_splits()
            prepare_all()
