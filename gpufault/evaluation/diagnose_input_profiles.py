"""Inference-only profile interventions on frozen D checkpoints (inputs 13..15).

No optimizer, backward pass, training, or final-test label access.
Run with .venv/Scripts/python.exe main.py task profiles.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from gpufault.provenance import historical, require
from gpufault.data.audit_instruction_mapping import sha256
from gpufault.models.dual_flow_model import DualFlow, GraphBatches
from gpufault.data.graph_data import write_json
from gpufault.data.prepared import training_profile_mean
from gpufault.data.prepared import load_prepared
from gpufault.training.train_classical_baselines import evaluate


# Zero-based profile indices only. Fault inputs, contexts, nodes and labels stay fixed.
MAPPINGS = {'correct': (12, 13, 14), 'swap_forward': (13, 14, 12),
            'swap_reverse': (14, 12, 13)}
CONDITIONS = (*MAPPINGS, 'train_mean')
from gpufault.io import code_files
CODE = code_files()

METRICS = ('macro_f1', 'balanced_accuracy', 'accuracy')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def replacement_profiles(arrays, condition):
    """Three complete node profiles in the order of TARGET inputs 13,14,15."""
    if condition == 'train_mean':
        return np.repeat(training_profile_mean(arrays)[None], 3, axis=0)
    if condition not in MAPPINGS:
        raise ValueError(f'Unknown condition: {condition}')
    return arrays['dynamic'][list(MAPPINGS[condition])].copy()


def predict(model, graphs, arrays, profiles, micro):
    """Change only the profile bank. Always restore the original graph object."""
    require(set(arrays['validation_input']) == {12, 13, 14}, 'Expected validation inputs 13..15')
    original = graphs.dynamic
    changed = original.clone()
    changed[12:15] = torch.as_tensor(profiles, device=graphs.device)
    graphs.dynamic = changed
    model.eval()
    try:
        while True:
            outputs = []
            try:
                with torch.inference_mode():
                    for start in range(0, len(arrays['validation_label']), micro):
                        ix = slice(start, start + micro)
                        batch = graphs.pack(arrays['validation_node'][ix], arrays['validation_input'][ix],
                                            arrays['validation_context'][ix])
                        outputs.append(model(*batch).softmax(-1).cpu())
                return torch.cat(outputs).numpy(), micro
            except torch.cuda.OutOfMemoryError:
                outputs.clear()
                if 'batch' in locals():
                    del batch
                if micro == 1:
                    raise
                micro = max(1, micro // 2)
                torch.cuda.empty_cache()
    finally:
        graphs.dynamic = original


def change_metrics(probabilities, correct, labels):
    delta = np.abs(probabilities.astype(np.float64) - correct)
    prediction = probabilities.argmax(-1)
    return {'metrics': evaluate(labels, prediction),
            'prediction_change_rate': float(np.mean(prediction != correct.argmax(-1))),
            'probability_mean_abs_change': float(delta.mean()),
            'probability_max_abs_change': float(delta.max())}


def weighted_change(delta, weights):
    if weights.sum() == 0:
        return 0.
    return float(np.sum(delta.mean(-1) * weights) / weights.sum())


def gate_rows(model, graphs, arrays, program, seed):
    """Gate factor = 2*sigmoid(gate(profile)); include sampled receptive fields."""
    correct = arrays['dynamic'][12:15]
    with torch.inference_mode():
        original_gate = (2*torch.sigmoid(model.gate(
            torch.as_tensor(correct, device=graphs.device)))).cpu().numpy()
    result = []
    for condition in CONDITIONS:
        profiles = replacement_profiles(arrays, condition)
        with torch.inference_mode():
            changed_gate = (2*torch.sigmoid(model.gate(
                torch.as_tensor(profiles, device=graphs.device)))).cpu().numpy()
        for i in range(3):
            mask = arrays['validation_input'] == 12+i
            target_weights = np.bincount(arrays['validation_node'][mask], minlength=len(correct[i]))
            neighborhood_weights = np.zeros(len(correct[i]), dtype=np.float64)
            for node in np.flatnonzero(target_weights):
                neighborhood_weights[graphs.subgraphs[node][0]] += target_weights[node]
            delta = np.abs(changed_gate[i].astype(np.float64)-original_gate[i])
            profile_delta = np.abs(profiles[i].astype(np.float64)-correct[i])
            result.append({'program': program, 'seed': seed, 'condition': condition, 'input': i+13,
                           'profile_count_mae': float(profile_delta[:, 0].mean()),
                           'profile_active_mae': float(profile_delta[:, 1].mean()),
                           'identical_profile': bool(np.array_equal(profiles[i], correct[i])),
                           'gate_mean_abs_change': float(delta.mean()),
                           'gate_max_abs_change': float(delta.max()),
                           'neighborhood_gate_mae': weighted_change(delta, neighborhood_weights),
                           'target_gate_mae': weighted_change(delta, target_weights),
                           'correct_gate_distance_from_one': float(np.abs(original_gate[i]-1).mean())})
    return result


def make_identity(program, seed, arrays, reference, device, micro):
    prep = Path('results/graph_preparation')/program
    return {'schema_version': 1, 'program': program, 'seed': seed,
            'reference_signature': reference['signature'],
            'checkpoint_sha256': reference['checkpoint_sha256'],
            'reference_predictions_sha256': reference['predictions_sha256'],
            'config': reference['identity']['config'], 'device': str(device), 'requested_micro_batch': micro,
            'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
            'packages': {p: importlib.metadata.version(p) for p in ('torch', 'numpy', 'pandas', 'scikit-learn')},
            'sources': {str(p): sha256(p) for p in (prep/'data.npz', prep/'audit.json', prep/'nodes.json',
                       Path('config/input_split.json'), Path('config/data_exclusions.json'))},
            'code': {p: sha256(Path(p)) for p in CODE},
            'training_mean_sha256': hashlib.sha256(training_profile_mean(arrays).tobytes()).hexdigest(),
            'conditions': {k: [v+1 for v in values] for k, values in MAPPINGS.items()},
            'mean_source_inputs': list(range(1, 13)), 'target_inputs': [13, 14, 15]}


def validate_cached(folder, report, identity, arrays):
    require(report['status'] == 'complete' and report['identity'] == identity and
            report['signature'] == digest(identity) and report['weights_unchanged'] and
            report['optimizer_steps'] == report['training_epochs'] == 0,
            f'{folder}: incompatible/incomplete diagnostic report')
    for file, field in [('predictions.npz', 'predictions_sha256'), ('gate_changes.csv', 'gates_sha256')]:
        require(sha256(folder/file) == report[field], f'{folder}: corrupt diagnostic output')
    with np.load(folder/'predictions.npz', allow_pickle=False) as saved:
        require(np.array_equal(saved['conditions'], CONDITIONS) and
                np.array_equal(saved['true_label'], arrays['validation_label']) and
                np.array_equal(saved['input_number'], arrays['validation_input']+1) and
                np.array_equal(saved['node_id'], arrays['validation_node']), f'{folder}: changed diagnostic rows')
        probabilities = saved['probabilities']
        require(probabilities.shape == (len(CONDITIONS), len(arrays['validation_label']), 3) and
                np.isfinite(probabilities).all() and ((probabilities >= 0) & (probabilities <= 1)).all() and
                np.allclose(probabilities.sum(-1), 1, atol=1e-6), f'{folder}: invalid probabilities')
        for i, condition in enumerate(CONDITIONS):
            actual = change_metrics(probabilities[i], probabilities[0], arrays['validation_label'])
            for key, value in actual.items():
                require(report['conditions'][condition][key] == value, f'{folder}: stale cached metrics')
            for inp in (12, 13, 14):
                mask = arrays['validation_input'] == inp
                detail = change_metrics(probabilities[i][mask], probabilities[0][mask], arrays['validation_label'][mask])
                require(report['conditions'][condition]['per_input'][str(inp+1)] == detail,
                        f'{folder}: stale cached per-input metrics')


def run(program, seed, arrays, reference, device, requested_micro, root):
    micro = requested_micro or reference['actual_micro_batch']
    ident = make_identity(program, seed, arrays, reference, device, micro)
    signature = digest(ident)
    folder = root/program/f'seed_{seed}'
    path = folder/'diagnostics.json'
    if path.exists():
        previous = read_json(path)
        require(previous['signature'] == signature, f'{folder}: changed source/config; use a new --output-root')
        validate_cached(folder, previous, ident, arrays)
        print(program, seed, 'reused completed diagnostics', flush=True)
        return previous
    cfg = reference['identity']['config']
    model = DualFlow(arrays['embeddings'].shape[1], arrays['train_context'].shape[1], cfg,
                     variant='dynamic').to(device).eval()
    checkpoint = Path('results/input_aware_dual_flow')/program/f'seed_{seed}'/'best_model.pt'
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    require(saved['signature'] == reference['signature'] and saved['identity'] == reference['identity'],
            'Checkpoint identity mismatch')
    model.load_state_dict(saved['model'], strict=True)
    before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    graphs = GraphBatches(arrays, cfg, device)
    started = time.perf_counter()
    probabilities, results = [], {}
    for condition in CONDITIONS:
        profiles = replacement_profiles(arrays, condition)
        probs, micro = predict(model, graphs, arrays, profiles, micro)
        require(np.isfinite(probs).all() and np.allclose(probs.sum(1), 1, atol=1e-6), 'Invalid probabilities')
        probabilities.append(probs)
        if condition == 'correct':
            historical_frame = pd.read_csv(checkpoint.parent/'validation_predictions.csv')
            expected = historical_frame[['p_0', 'p_1', 'p_2']].to_numpy()
            require(np.allclose(probs, expected, atol=1e-6, rtol=1e-5) and
                    np.array_equal(probs.argmax(1), historical_frame.predicted_label),
                    'Correct-profile predictions do not reproduce saved D; check device/batch/dependencies')
            baseline_max_error = float(np.abs(probs-expected).max())
        outcome = change_metrics(probs, probabilities[0], arrays['validation_label'])
        outcome['per_input'] = {}
        for inp in (12, 13, 14):
            mask = arrays['validation_input'] == inp
            outcome['per_input'][str(inp+1)] = change_metrics(probs[mask], probabilities[0][mask],
                                                              arrays['validation_label'][mask])
        for metric in METRICS:
            outcome['delta_'+metric] = outcome['metrics'][metric]-results.get(
                'correct', outcome)['metrics'][metric]
        outcome['identical_profiles_to_correct'] = bool(np.array_equal(profiles, arrays['dynamic'][12:15]))
        if outcome['identical_profiles_to_correct']:
            require(np.allclose(probs, probabilities[0], atol=1e-6, rtol=1e-5) and
                    outcome['prediction_change_rate'] == 0, 'Identical-profile negative control failed')
        results[condition] = outcome
    gates = gate_rows(model, graphs, arrays, program, seed)
    require(all(torch.equal(before[k], v.detach().cpu()) for k, v in model.state_dict().items()),
            'Diagnostic must not modify model weights')
    require(sha256(checkpoint) == reference['checkpoint_sha256'], 'Checkpoint file changed during diagnosis')
    folder.mkdir(parents=True, exist_ok=True)
    temporary = folder/'predictions.tmp.npz'
    np.savez_compressed(temporary, conditions=np.array(CONDITIONS), probabilities=np.stack(probabilities),
                        input_number=arrays['validation_input']+1, node_id=arrays['validation_node'],
                        true_label=arrays['validation_label'])
    temporary.replace(folder/'predictions.npz')
    pd.DataFrame(gates).to_csv(folder/'gate_changes.csv', index=False)
    report = {'signature': signature, 'identity': ident, 'program': program, 'seed': seed,
              'status': 'complete', 'optimizer_steps': 0, 'training_epochs': 0,
              'weights_unchanged': True, 'test_labels_accessed': False,
              'baseline_max_probability_error': baseline_max_error, 'actual_micro_batch': micro,
              'seconds': time.perf_counter()-started, 'conditions': results,
              'predictions_sha256': sha256(folder/'predictions.npz'),
              'gates_sha256': sha256(folder/'gate_changes.csv')}
    write_json(path, report)
    print(program, seed, 'diagnostics complete; no training', flush=True)
    return report


def summarize(reports, programs, seeds, root):
    rows, per_input, gate_frames = [], [], []
    for r in reports:
        for condition, outcome in r['conditions'].items():
            base = {'program': r['program'], 'seed': r['seed'], 'condition': condition}
            rows.append(base | {k: outcome['metrics'][k] for k in METRICS} |
                        {k: outcome[k] for k in ('delta_macro_f1', 'delta_balanced_accuracy', 'delta_accuracy',
                           'prediction_change_rate', 'probability_mean_abs_change', 'probability_max_abs_change')})
            for inp, detail in outcome['per_input'].items():
                per_input.append(base | {'input': int(inp)} | {k: detail['metrics'][k] for k in METRICS} |
                                 {k: detail[k] for k in ('prediction_change_rate', 'probability_mean_abs_change')})
        gate_frames.append(pd.read_csv(root/r['program']/f"seed_{r['seed']}"/'gate_changes.csv'))
    frame = pd.DataFrame(rows)
    root.mkdir(parents=True, exist_ok=True)
    frame.to_csv(root/'seed_metrics.csv', index=False)
    pd.DataFrame(per_input).to_csv(root/'per_input_metrics.csv', index=False)
    gates = pd.concat(gate_frames, ignore_index=True)
    gates.to_csv(root/'gate_changes.csv', index=False)
    means = frame.groupby(['program', 'condition']).mean(numeric_only=True)
    means.to_csv(root/'program_summary.csv')
    gates.groupby(['program', 'condition']).mean(numeric_only=True).to_csv(root/'gate_summary.csv')
    overall = means.groupby('condition').mean(numeric_only=True).drop(columns='seed').to_dict('index')
    # Average the TWO separate interventions, never their probabilities before scoring.
    swap = means.reset_index().query("condition in ['swap_forward', 'swap_reverse']")
    swap_program = swap.groupby('program').mean(numeric_only=True)
    swap_program.to_csv(root/'swap_program_summary.csv')
    overall['swap_average'] = swap_program.mean().drop(labels='seed').to_dict()
    audit = {'status': 'complete', 'programs': programs, 'seeds': seeds,
             'completed_checkpoints': len(reports), 'expected_checkpoints': len(programs)*len(seeds),
             'inference_conditions': len(CONDITIONS), 'optimizer_steps': 0, 'training_epochs': 0,
             'test_labels_accessed': False, 'equal_program_means': overall}
    write_json(root/'summary.json', audit)
    lines = ['# 同检查点输入画像诊断', '',
             f'已完成 {len(reports)}/{audit["expected_checkpoints"]} 个 D 检查点，每个检查点四种画像条件；无训练、无参数更新。', '',
             '故障记录、节点、上下文和标签保持不变，只替换输入画像的计数及执行标志两个通道。', '',
             '交换A：13→14、14→15、15→13；交换B：13→15、14→13、15→14。两个交换都没有输入保留自己的画像。平均画像仅由训练输入1—12等权计算。', '',
             '## 程序等权结果', '',
             '| 条件 | Macro-F1 | 相对正确画像差值（百分点） | 预测标签改变比例 | 概率平均绝对变化 |',
             '| --- | ---: | ---: | ---: | ---: |']
    for condition, title in [('correct', '正确画像'), ('swap_average', '两种交换平均'), ('train_mean', '训练平均画像')]:
        m = overall[condition]
        lines.append(f'| {title} | {m["macro_f1"]:.4f} | {100*m["delta_macro_f1"]:+.3f} | '
                     f'{100*m["prediction_change_rate"]:.3f}% | {m["probability_mean_abs_change"]:.6f} |')
    lines += ['', '先在程序内平均种子，再对程序等权平均；交换结果平均两个条件各自的指标，不合并概率后重新分类。', '',
              'gate_changes.csv 包含画像差异、实际门控倍数差异，以及按验证故障记录加权的目标节点/两跳邻域门控差异。门控倍数为2×sigmoid，1代表不缩放。', '',
              '正确画像与保存的历史预测需重载一致；画像完全相同的条件还需通过预测不变检查。门控或预测变化只能证明模型敏感，正确画像是否更好还需比较分数。', '',
              '平均画像替换可能偏离训练时单次输入画像分布；分数不变也可能因为不同输入的画像本就接近。不能单凭这些对照推断因果关系或显著性。', '',
              '此诊断只覆盖输入13—15开发验证集，不属于最终测试。所有原始检查点和历史结果均保留。']
    (root/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--program', default='all')
    parser.add_argument('--seed', type=int, choices=[42, 43, 44])
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--micro-batch', type=int)
    parser.add_argument('--output-root', type=Path, default=Path('results/current/profile_diagnostics'))
    args = parser.parse_args()
    if args.micro_batch is not None and args.micro_batch < 1:
        parser.error('--micro-batch must be positive')
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    config = read_json('config/input_split.json')
    programs = config['programs'] if args.program == 'all' else args.program.split(',')
    require(len(set(programs)) == len(programs) and set(programs) <= set(config['programs']),
            'Unknown/duplicate/excluded program')
    seeds = [args.seed] if args.seed is not None else read_json('config/experiments.json')['seeds']
    device = torch.device(args.device)
    reports = []
    for program in programs:
        arrays = load_prepared(program)
        for seed in seeds:
            reference = historical(program, 'dynamic', seed, arrays)
            require(reference is not None, f'Missing D checkpoint: {program}/{seed}')
            reports.append(run(program, seed, arrays, reference, device, args.micro_batch, args.output_root))
    audit = summarize(reports, programs, seeds, args.output_root)
    print(json.dumps({'status': audit['status'], 'completed_checkpoints': len(reports),
                      'output_root': str(args.output_root), 'training_epochs': 0}, ensure_ascii=False))


if __name__ == '__main__':
    main()
