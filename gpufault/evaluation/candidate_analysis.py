"""Audited single-factor and combined comparisons; no training or test labels."""
from pathlib import Path
import importlib.metadata

import numpy as np
import pandas as pd
import torch

from gpufault.data.audit_instruction_mapping import sha256
from gpufault.data.graph_data import write_json
from gpufault.training.train_classical_baselines import evaluate
from gpufault.data.candidate_features import prepare_features
from gpufault.models.candidate_model import SPECS
from gpufault.training.engine import (read_json, digest, identity, output_dir, load_config,
                                           persist_features)
from gpufault.provenance import historical, verify_snapshot_identity


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_run(folder, expected_identity, arrays):
    """Validate a committed report against its source data and actual predictions."""
    if not (folder/'metrics.json').exists(): return None
    report = read_json(folder/'metrics.json')
    signature = digest(expected_identity)
    require(report['identity']==expected_identity and report['signature']==signature, f'{folder}: identity mismatch')
    for key in ('method', 'program', 'variant', 'seed'):
        require(report[key] == expected_identity[key], f'{folder}: report {key} mismatch')
    require(read_json(folder/'run_state.json') == {'status':'complete','signature':signature}, f'{folder}: not complete')
    require(report['reload_verified'], f'{folder}: missing reload verification')
    for file, field in [('best_model.pt','checkpoint_sha256'),('epochs.json','epochs_sha256'),
                        ('validation_predictions.csv','predictions_sha256')]:
        require((folder/file).exists() and sha256(folder/file)==report[field], f'{folder}: invalid {file}')
    f = pd.read_csv(folder/'validation_predictions.csv')
    require(np.array_equal(f.true_label,arrays['validation_label']), f'{folder}: validation label order changed')
    require(np.array_equal(f.input_number,arrays['validation_input']+1), f'{folder}: validation groups changed')
    require(np.array_equal(f.node_id,arrays['validation_node']), f'{folder}: validation nodes changed')
    probs = f[['p_0','p_1','p_2']].to_numpy()
    require(np.isfinite(probs).all() and ((probs>=0)&(probs<=1)).all()
            and np.allclose(probs.sum(1),1,atol=1e-6), f'{folder}: invalid probabilities')
    require(np.array_equal(probs.argmax(1),f.predicted_label), f'{folder}: invalid predictions')
    metrics = evaluate(f.true_label.to_numpy(),f.predicted_label.to_numpy())
    require(metrics==report['metrics'], f'{folder}: metrics mismatch')
    matrices = []
    for inp,g in f.groupby('input_number'):
        m = evaluate(g.true_label.to_numpy(),g.predicted_label.to_numpy())
        require(m==report['per_input'][f"{report['program']}_{inp}"], f'{folder}: per-input metrics mismatch')
        matrices.append(m['confusion_matrix'])
    require(np.array_equal(np.sum(matrices,0),metrics['confusion_matrix']), f'{folder}: confusion aggregation mismatch')
    epochs = read_json(folder/'epochs.json')
    require(len(epochs)==report['completed_epochs'] and 1<=len(epochs)<=expected_identity['config']['epochs'],
            f'{folder}: invalid epoch count')
    require([e['epoch'] for e in epochs]==list(range(1,len(epochs)+1)), f'{folder}: epoch sequence mismatch')
    best = max(epochs,key=lambda e:e['validation_macro_f1'])
    require(best['epoch']==report['best_epoch'] and best['validation_macro_f1']==metrics['macro_f1'],
            f'{folder}: best checkpoint/epoch mismatch')
    saved = torch.load(folder/'best_model.pt',map_location='cpu',weights_only=True)
    require(saved['signature']==signature and saved['identity']==expected_identity
            and saved['epoch']+1==report['best_epoch'], f'{folder}: checkpoint metadata mismatch')
    from gpufault.models.candidate_model import make_model, parameter_counts, specification
    model = make_model(arrays, expected_identity['config'], specification(report['method'], report['variant']))
    model.load_state_dict(saved['model'], strict=True)
    for key, value in parameter_counts(model).items():
        require(report[key] == value, f'{folder}: parameter count mismatch')
    require(all(torch.isfinite(v).all() for v in saved['model'].values()), f'{folder}: nonfinite model weights')
    counts = np.bincount(arrays['train_label'],minlength=3)
    expected_weights = np.divide(len(arrays['train_label']),3*counts,out=np.zeros(3),where=counts>0)
    require(np.array_equal(expected_weights,np.asarray(report['class_weights'])), f'{folder}: non-training class weights')
    return report


METRICS = ('accuracy', 'macro_f1', 'balanced_accuracy')
CONTRASTS = {
    'scale': [('real_scale', 'zero_scale')],
    'propagation': [('real_propagation', 'zero_propagation')],
    'rdg_direction': [('reversed', 'original'), ('bidirectional', 'original')],
    'instruction_bit': [('real_encoding', 'zero_encoding')],
    'combined': [('combined_original', 'combined_control'), ('combined_reversed', 'combined_control'),
                 ('combined_bidirectional', 'combined_control'),
                 ('combined_reversed', 'combined_original'), ('combined_bidirectional', 'combined_original')],
}
REFERENCE_CANDIDATES = {
    'combined_original': [('scale', 'real_scale'), ('propagation', 'real_propagation'),
                          ('instruction_bit', 'real_encoding')],
    'combined_reversed': [('rdg_direction', 'reversed')],
    'combined_bidirectional': [('rdg_direction', 'bidirectional')],
}


def hierarchical_bootstrap(pairs, programs, repetitions=10000, seed=20261206):
    """ONE value per program/input, already averaged over the matched three seeds."""
    if not programs:
        return None
    vectors = []
    for program in programs:
        g = pairs[pairs.program == program]
        require(not g.input.duplicated().any() and set(g.input) == {13, 14, 15},
                'Bootstrap requires three unique held-out inputs per complete program')
        vectors.append(g.sort_values('input')['accuracy_delta'].to_numpy(dtype=np.float64))
    values = np.stack(vectors)
    rng = np.random.default_rng(seed)
    chosen_program = rng.integers(0, len(programs), size=(repetitions, len(programs)))
    chosen_input = rng.integers(0, 3, size=(repetitions, len(programs), 3))
    samples = values[chosen_program[:, :, None], chosen_input].mean(axis=(1, 2))
    low, high = np.quantile(samples, [.025, .975])
    return {'estimand': 'equal-program, equal-input accuracy difference; seeds averaged first',
            'mean_accuracy_delta': float(values.mean()), 'ci95_low': float(low), 'ci95_high': float(high),
            'programs': programs, 'program_input_pairs': int(values.size),
            'repetitions': repetitions, 'seed': seed,
            'multiple_comparisons': 'unadjusted exploratory intervals; no best-only reporting'}


def conclusion(accuracy_delta, interval, sdc_recall_delta, complete, other_deltas=()):
    if not complete or interval is None:
        return '待完成，不能形成正式结论'
    if accuracy_delta > 0 and sdc_recall_delta < 0:
        return '存在指标取舍：Accuracy提高，但SDC召回下降'
    if accuracy_delta > 0 and any(value < 0 for value in other_deltas):
        return '存在指标取舍：Accuracy提高，但其他分类指标下降'
    if accuracy_delta > 0 and interval['ci95_low'] > 0:
        return '支持改善：Accuracy配对区间为正，仍需最终测试'
    return '无明确改善：当前证据不足以支持稳定收益'


def summarize(method, records, programs, seeds, root, config, references=()):
    summary = root/'summary'
    summary.mkdir(parents=True, exist_ok=True)
    rows, inputs, classes, matrices = [], [], [], []
    for r in [*records, *references]:
        common = {'program': r['program'], 'variant': r['variant'], 'seed': r['seed'],
                  'source_method': r.get('method', 'historical')}
        rows.append(common | {k: r['metrics'][k] for k in METRICS} |
                    {f'SDC_{k}': r['metrics']['per_class']['SDC'][k] for k in ('precision', 'recall', 'f1')} |
                    {k: r.get(k) for k in ('training_seconds', 'inference_seconds', 'run_wall_seconds',
                       'peak_allocated_bytes', 'total_parameters', 'forward_parameters', 'best_epoch')})
        for inp, m in r['per_input'].items():
            inp = int(inp.rsplit('_', 1)[-1])
            inputs.append(common | {'input': inp} | {k: m[k] for k in METRICS} |
                          {f'SDC_{k}': m['per_class']['SDC'][k] for k in ('precision', 'recall', 'f1')})
            for cls, values in m['per_class'].items():
                classes.append(common | {'input': inp, 'class': cls} | values)
            for a, line in enumerate(m['confusion_matrix']):
                for b, count in enumerate(line):
                    matrices.append(common | {'input': inp, 'true_label': a, 'predicted_label': b, 'count': count})
    score_columns = [*METRICS, 'SDC_precision', 'SDC_recall', 'SDC_f1']
    frame = pd.DataFrame(rows, columns=['program', 'variant', 'seed', 'source_method', *score_columns,
                         'training_seconds', 'inference_seconds', 'run_wall_seconds', 'peak_allocated_bytes',
                         'total_parameters', 'forward_parameters', 'best_epoch'])
    frame.to_csv(summary/'seed_metrics.csv', index=False)
    pd.DataFrame(inputs, columns=['program', 'variant', 'seed', 'source_method', 'input', *score_columns]).to_csv(
        summary/'per_input_metrics.csv', index=False)
    pd.DataFrame(classes).to_csv(summary/'per_input_class_metrics.csv', index=False)
    pd.DataFrame(matrices).to_csv(summary/'confusion_matrices.csv', index=False)
    frame.groupby(['program', 'source_method', 'variant'])[score_columns].agg(['mean', 'std', 'count']).to_csv(
        summary/'program_summary.csv')
    primary = {(r['program'], r['variant'], r['seed']): r for r in records}
    reference = {(r['program'], r.get('method', 'historical'), r['variant'], r['seed']): r for r in references}
    contrasts = [(a, None, b, 'primary') for a, b in CONTRASTS[method]]
    for a in SPECS[method]:
        contrasts += [(a, 'historical', 'dynamic', 'reference'),
                      (a, 'historical', 'node_concat', 'reference')]
        if method == 'combined':
            contrasts += [(a, m, b, 'cross_method_reference') for m, b in REFERENCE_CANDIDATES.get(a, [])]
    pooled, paired, totals = [], [], {}
    for a, reference_method, b, kind in contrasts:
        name = f'{a}_minus_{reference_method+"_" if reference_method else ""}{b}'
        paired_rows, pooled_rows, eligible = [], [], []
        for p in programs:
            comparisons = []
            for seed in seeds:
                left = primary.get((p, a, seed))
                right = (primary.get((p, b, seed)) if reference_method is None else
                         reference.get((p, reference_method, b, seed)))
                if left is None or right is None:
                    continue
                lc, rc = left['identity']['config'], right['identity']['config']
                excluded = ('micro_batch', 'bootstrap_repetitions', 'bootstrap_seed')
                require({k: v for k, v in lc.items() if k not in excluded} ==
                        {k: v for k, v in rc.items() if k not in excluded}, 'Paired hyperparameters differ')
                if kind == 'primary':
                    require(lc.get('micro_batch') == rc.get('micro_batch'), 'Paired initial micro-batches differ')
                require(left['class_weights'] == right['class_weights'], 'Paired class weights differ')
                base = {'program': p, 'seed': seed, 'contrast': name, 'kind': kind}
                values = {k+'_delta': left['metrics'][k]-right['metrics'][k] for k in METRICS}
                values.update({f'SDC_{k}_delta': left['metrics']['per_class']['SDC'][k]-
                               right['metrics']['per_class']['SDC'][k] for k in ('precision', 'recall', 'f1')})
                pooled_rows.append(base | values)
                comparisons.append(seed)
                require(set(left['per_input']) == set(right['per_input']), 'Paired validation inputs differ')
                for inp, m in left['per_input'].items():
                    other = right['per_input'][inp]
                    paired_rows.append(base | {'input': int(inp.rsplit('_', 1)[-1])} |
                                       {k+'_delta': m[k]-other[k] for k in METRICS} |
                                       {'SDC_recall_delta': m['per_class']['SDC']['recall']-
                                         other['per_class']['SDC']['recall']})
            if set(comparisons) == set(seeds):
                eligible.append(p)
        pooled.extend(pooled_rows)
        paired.extend(paired_rows)
        if eligible:
            pf, ip = pd.DataFrame(pooled_rows), pd.DataFrame(paired_rows)
            differences = pf[pf.program.isin(eligible)].groupby('program')[[k for k in pf if k.endswith('_delta')]].mean().mean().to_dict()
            input_means = ip[ip.program.isin(eligible)].groupby(['program', 'input']).accuracy_delta.mean().reset_index()
            interval = hierarchical_bootstrap(input_means, eligible, config['bootstrap_repetitions'], config['bootstrap_seed'])
        else:
            differences, interval = {}, None
        full = set(eligible) == set(programs)
        totals[name] = {'kind': kind, 'complete_programs': eligible, 'all_requested_programs_complete': full,
                        'pooled_metric_differences': differences, 'accuracy_input_bootstrap': interval,
                        'conclusion': conclusion(differences.get('accuracy_delta', 0), interval,
                                                  differences.get('SDC_recall_delta', 0), full,
                                                  [differences.get(k+'_delta', 0) for k in ('macro_f1', 'balanced_accuracy')])}
    pair_columns = ['program', 'seed', 'contrast', 'kind', 'input', 'accuracy_delta', 'macro_f1_delta',
                    'balanced_accuracy_delta', 'SDC_recall_delta']
    pd.DataFrame(pooled, columns=[c for c in pair_columns if c != 'input']+['SDC_precision_delta', 'SDC_f1_delta']).to_csv(
        summary/'pooled_deltas.csv', index=False)
    pooled_frame = pd.DataFrame(pooled, columns=[c for c in pair_columns if c != 'input']+
                                ['SDC_precision_delta', 'SDC_f1_delta'])
    delta_columns = [c for c in pooled_frame if c.endswith('_delta')]
    pooled_frame.groupby(['program', 'contrast', 'kind'])[delta_columns].agg(['mean', 'std', 'count']).to_csv(
        summary/'program_deltas.csv')
    pair_frame = pd.DataFrame(paired, columns=pair_columns)
    pair_frame.to_csv(summary/'paired_input_deltas.csv', index=False)
    pair_frame.groupby(['program', 'input', 'contrast', 'kind'])[
        ['accuracy_delta', 'macro_f1_delta', 'balanced_accuracy_delta', 'SDC_recall_delta']].mean().to_csv(
            summary/'input_seed_mean_deltas.csv')
    write_json(summary/'comparisons.json', totals)
    timing_rows = []
    for p in programs:
        path = root/'preparation'/p/'timing.json'
        if path.exists():
            timing_rows.append({'program': p} | read_json(path))
    pd.DataFrame(timing_rows, columns=['program', 'feature_prepare_seconds', 'includes']).to_csv(
        summary/'preparation_timings.csv', index=False)
    return totals


def load_record(method, root, program, variant, seed, arrays, feature_audit, canonical):
    folder = output_dir(root, program, variant, seed, 'train')
    if not (folder/'metrics.json').exists():
        return None
    saved = read_json(folder/'metrics.json')
    actual, env = saved['identity']['config'], saved['identity']['environment']
    require({k: v for k, v in actual.items() if k != 'micro_batch'} ==
            {k: v for k, v in canonical.items() if k != 'micro_batch'} and
            1 <= actual['micro_batch'] <= actual['batch_size'], f'{folder}: noncanonical settings')
    for package, version in env['packages'].items():
        require(importlib.metadata.version(package) == version, f'{folder}: dependency differs: {package}')
    ident = saved['identity']
    verify_snapshot_identity(ident)
    from gpufault.models.candidate_model import specification, spec_dict, directed_rdg
    from gpufault.data.candidate_features import array_digest
    require(all(ident[k] == value for k, value in
                [('method', method), ('program', program), ('variant', variant), ('seed', seed), ('stage', 'train')]),
            f'{folder}: wrong recorded run')
    require(ident['feature_audit'] == feature_audit, f'{folder}: feature audit changed')
    spec = specification(method, variant)
    require(ident['specification'] == spec_dict(spec), f'{folder}: unsupported recorded specification')
    require(ident['derived_rdg_sha256'] == array_digest(directed_rdg(arrays['rdg'], spec.direction)),
            f'{folder}: different derived RDG')
    return validate_run(folder, ident, arrays)


def frozen_features(root, program, method):
    """Read committed feature cache without running a newer feature implementation."""
    from gpufault.data.prepared import load_prepared
    from gpufault.data.candidate_features import array_digest
    folder = root/'preparation'/program
    if not (folder/'audit.json').exists():
        return prepare_features(program, method)
    arrays = load_prepared(program)
    audit = read_json(folder/'audit.json')
    require(sha256(folder/'features.npz') == audit['features_file_sha256'], 'Frozen feature file corrupted')
    require(sha256(Path('results/graph_preparation')/program/'data.npz') == audit['prepared_source_sha256'],
            'Frozen feature base data changed')
    with np.load(folder/'features.npz', allow_pickle=False) as cached:
        for key in cached.files:
            value = cached[key].copy()
            require(array_digest(value) == audit['feature_hashes'][key], 'Frozen feature array corrupted')
            arrays[key] = value
        require(set(cached.files) == set(audit['feature_hashes']), 'Frozen feature names differ')
    return arrays, audit


def optional_references(program, arrays, config):
    refs, missing = [], []
    for seed in config['seeds']:
        d = historical(program, 'dynamic', seed, arrays)
        if d is None:
            missing.append(f'{program}/historical_D/{seed}')
        else:
            refs.append(d)
        path = Path('results/module_ablations/node_concat')/program/f'seed_{seed}'/'metrics.json'
        if not path.exists():
            missing.append(f'{program}/historical_node_concat/{seed}')
            continue
        from gpufault.provenance import validate_historical as validate_old
        from gpufault.provenance import recorded_identity as old_identity
        old = read_json(path)
        ident = old_identity(program, 'node_concat', seed, old['identity']['config'], 'train',
                             old['identity']['environment'], arrays)
        validated = validate_old(path.parent, ident, arrays)
        # Distinguish historical references from newly trained candidate results.
        refs.append({k: v for k, v in validated.items() if k != 'method'})
    return refs, missing


def analyze(method, root, programs):
    config = load_config()
    records, references, missing, missing_refs = [], [], [], []
    try:
        for p in programs:
            arrays, audit = frozen_features(root, p, method)
            if 'features_file_sha256' not in audit:
                audit = persist_features(root, p, arrays, audit)
            for variant in SPECS[method]:
                for seed in config['seeds']:
                    report = load_record(method, root, p, variant, seed, arrays, audit, config)
                    if report is None:
                        missing.append(f'{p}/{variant}/{seed}')
                    else:
                        records.append(report)
            refs, absent = optional_references(p, arrays, config)
            references.extend(refs)
            missing_refs.extend(absent)
            if method == 'combined':
                for other_method in ('scale', 'propagation', 'instruction_bit', 'rdg_direction'):
                    other_root = root.parent/other_method
                    other_variants = [v for v in SPECS[other_method] if
                                      any((other_method, v) in choices for choices in REFERENCE_CANDIDATES.values())]
                    if not any(output_dir(other_root, p, v, s, 'train').joinpath('metrics.json').exists()
                               for v in other_variants for s in config['seeds']):
                        missing_refs.extend(f'{p}/{other_method}/{v}/{s}' for v in other_variants for s in config['seeds'])
                        continue
                    other_arrays, other_audit = frozen_features(other_root, p, other_method)
                    if 'features_file_sha256' not in other_audit:
                        other_audit = persist_features(other_root, p, other_arrays, other_audit)
                    for v in other_variants:
                        for seed in config['seeds']:
                            report = load_record(other_method, other_root, p, v, seed, other_arrays, other_audit, config)
                            if report is None:
                                missing_refs.append(f'{p}/{other_method}/{v}/{seed}')
                            else:
                                references.append(report)
        comparisons = summarize(method, records, programs, config['seeds'], root, config, references)
    except Exception as error:
        write_json(root/'audit.json', {'status': 'invalid', 'method': method, 'error': str(error),
                                      'test_labels_accessed': False})
        raise
    audit = {'status': 'complete' if not missing else ('incomplete' if records else 'not_started'),
             'method': method, 'programs': programs, 'seeds': config['seeds'],
             'completed_runs': len(records), 'expected_runs': len(programs)*len(SPECS[method])*len(config['seeds']),
             'missing': missing, 'missing_supplementary_references': missing_refs, 'test_labels_accessed': False,
             'analysis_code_sha256': sha256(Path(__file__))}
    write_json(root/'audit.json', audit)
    lines = [f'# 候选实验 {method}', '',
             f"状态：{audit['status']}；正式运行 {len(records)}/{audit['expected_runs']}；补充参照缺失 {len(missing_refs)} 项。", '',
             '输入1—12训练、13—15开发验证；不读取最终测试标签。选轮按Macro-F1，主要关注Accuracy变化及SDC漏报取舍。', '',
             '| 对照（前者减后者） | 类型 | 完整程序 | Accuracy百分点 | 逐输入Accuracy差95%区间（百分点） | Macro-F1百分点 | SDC召回百分点 | 判断 |',
             '| --- | --- | ---: | ---: | --- | ---: | ---: | --- |']
    for name, item in comparisons.items():
        d, ci = item['pooled_metric_differences'], item['accuracy_input_bootstrap']
        if not d:
            lines.append(f"| {name} | {item['kind']} | 0 | — | — | — | — | 待完成 |")
            continue
        lines.append(f"| {name} | {item['kind']} | {len(item['complete_programs'])} | {100*d['accuracy_delta']:+.3f} | "
                     f"[{100*ci['ci95_low']:+.3f}, {100*ci['ci95_high']:+.3f}] | {100*d['macro_f1_delta']:+.3f} | "
                     f"{100*d['SDC_recall_delta']:+.3f} | {item['conclusion']} |")
    if records:
        frame = pd.read_csv(root/'summary/pooled_deltas.csv')
        lines += ['', '## 逐程序主对照差值', '',
                  '| 程序 | 对照 | 齐全种子数 | Accuracy百分点 | Macro-F1百分点 | SDC召回百分点 |',
                  '| --- | --- | ---: | ---: | ---: | ---: |']
        for (p, name), group in frame[frame.kind == 'primary'].groupby(['program', 'contrast']):
            if set(group.seed) != set(config['seeds']):
                lines.append(f'| {p} | {name} | {len(group)} | 待完成 | 待完成 | 待完成 |')
            else:
                means = group[['accuracy_delta', 'macro_f1_delta', 'SDC_recall_delta']].mean()*100
                lines.append(f'| {p} | {name} | {len(group)} | {means.accuracy_delta:+.3f} | '
                             f'{means.macro_f1_delta:+.3f} | {means.SDC_recall_delta:+.3f} |')
    lines += ['', 'primary是预先固定的同结构对照；reference与cross_method_reference只作补充，不将组合收益归因于单个模块。', '',
              '仅完整三个种子的程序进入成对均值；先在程序内汇总种子，再程序等权。Bootstrap先平均种子，再重采样程序和程序内输入，10000次、种子20261206。区间未作多重比较校正，属于探索性开发验证。', '',
              '合并故障行的Macro-F1与逐输入等权指标分开保存，不用它们相互代替。指标取舍包含SDC召回下降；不存在必须获胜的要求。最终选择仍需冻结后的未见输入测试。', '',
              '详细指标、逐类指标、混淆矩阵、效率和参数量、逐输入差值见summary目录。smoke和check结果不进入正式汇总。']
    (root/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(__import__('json').dumps(audit, ensure_ascii=False))
    if missing:
        raise SystemExit(2)
