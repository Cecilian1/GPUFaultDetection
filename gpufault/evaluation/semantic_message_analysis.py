"""Four real-only models: whole-scheme comparisons, never dynamic-gain claims."""
from pathlib import Path

import numpy as np
import pandas as pd

from gpufault.data.graph_data import write_json
from gpufault.data.semantic_data import prepare_message_data
from gpufault.io import read_json
from gpufault.models.candidate_model import SPECS
from gpufault.evaluation.candidate_analysis import load_record, hierarchical_bootstrap

CONTRASTS = {
    'wh_minus_wd': {'wh_real': 1, 'wd_real': -1},
    'td_minus_wd': {'td_real': 1, 'wd_real': -1},
    'th_minus_wd': {'th_real': 1, 'wd_real': -1},
    'th_minus_td': {'th_real': 1, 'td_real': -1},
    'th_minus_wh': {'th_real': 1, 'wh_real': -1},
    'real_interaction': {'th_real': 1, 'td_real': -1, 'wh_real': -1, 'wd_real': 1},
}


def calibration(labels, probabilities):
    labels = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    if not len(labels) or p.shape != (len(labels), 3) or not np.isfinite(p).all():
        raise ValueError('Invalid calibration inputs')
    if ((p < 0) | (p > 1)).any() or not np.allclose(p.sum(1), 1, atol=1e-6):
        raise ValueError('Invalid calibration probabilities')
    confidence = p.max(1)
    correct = p.argmax(1) == labels
    bins = np.minimum((confidence*15).astype(int), 14)
    ece = sum(float((bins == i).mean())*abs(float(correct[bins == i].mean())-
                                         float(confidence[bins == i].mean()))
              for i in range(15) if (bins == i).any())
    observed = np.bincount(labels, minlength=3)/len(labels)
    predicted = p.mean(0)
    return {'brier': float(np.square(p-np.eye(3)[labels]).sum(1).mean()), 'ece_15': ece,
            'observed_proportions': observed.tolist(), 'predicted_proportions': predicted.tolist(),
            'proportion_total_variation': float(np.abs(predicted-observed).sum()/2)}


def compare(records, programs, config):
    lookup = {(r['program'], r['variant'], r['seed']): r for r in records}
    comparisons, paired_rows = {}, []
    seeds = config['seeds']
    for name, coefficients in CONTRASTS.items():
        rows, eligible = [], []
        for program in programs:
            if not all((program, variant, seed) in lookup for variant in coefficients for seed in seeds):
                continue
            eligible.append(program)
            for seed in seeds:
                selected = {v: lookup[program, v, seed] for v in coefficients}
                configs = [r['identity']['config'] for r in selected.values()]
                if any(c != configs[0] for c in configs[1:]):
                    raise ValueError('Paired training configurations differ (including initial micro-batch)')
                weights = [r['class_weights'] for r in selected.values()]
                if any(w != weights[0] for w in weights[1:]):
                    raise ValueError('Paired class weights differ')
                for inp in (13, 14, 15):
                    delta = sum(coef*selected[v]['per_input'][f'{program}_{inp}']['accuracy']
                                for v, coef in coefficients.items())
                    sdc = sum(coef*selected[v]['per_input'][f'{program}_{inp}']['per_class']['SDC']['recall']
                              for v, coef in coefficients.items())
                    rows.append({'program': program, 'input': inp, 'seed': seed,
                                 'contrast': name, 'accuracy_delta': delta, 'SDC_recall_delta': sdc})
        paired_rows.extend(rows)
        ci, sdc_delta = None, None
        if rows:
            frame = pd.DataFrame(rows)
            means = frame.groupby(['program', 'input'])[['accuracy_delta', 'SDC_recall_delta']].mean().reset_index()
            ci = hierarchical_bootstrap(means, eligible, config['bootstrap_repetitions'], config['bootstrap_seed'])
            sdc_delta = float(means.groupby('program').SDC_recall_delta.mean().mean())
        comparisons[name] = {'complete_programs': eligible, 'all_requested_programs_complete': eligible == programs,
                             'accuracy_input_bootstrap': ci, 'SDC_recall_delta': sdc_delta,
                             'interpretation': 'real-only whole-scheme/semantic comparison; no dynamic contribution estimate'}
    return comparisons, paired_rows


def analyze(root, programs, config):
    root = Path(root)
    records, missing, scores, per_input = [], [], [], []
    try:
        for program in programs:
            for variant in SPECS['semantic_message']:
                for seed in config['seeds']:
                    folder = root/variant/program/f'seed_{seed}'
                    if not (folder/'metrics.json').exists():
                        missing.append(f'{variant}/{program}/{seed}')
                        continue
                    arrays, audit = prepare_message_data(program, variant, seed, root, config['semantic_message']['encoder'])
                    record = load_record('semantic_message', root, program, variant, seed, arrays, audit, config)
                    records.append(record)
                    frame = pd.read_csv(folder/'validation_predictions.csv')
                    common = {'program': program, 'variant': variant, 'seed': seed}
                    calibrated = calibration(frame.true_label, frame[['p_0', 'p_1', 'p_2']])
                    scores.append(common | {k: record['metrics'][k] for k in ('accuracy', 'macro_f1', 'balanced_accuracy')} |
                                  {f'{c}_{m}': value for c, values in record['metrics']['per_class'].items()
                                   for m, value in values.items()} |
                                  {k: calibrated[k] for k in ('brier', 'ece_15', 'proportion_total_variation')} |
                                  {k: record[k] for k in ('training_seconds', 'inference_seconds', 'run_wall_seconds',
                                                        'peak_allocated_bytes', 'total_parameters', 'forward_parameters', 'best_epoch')})
                    for inp, group in frame.groupby('input_number'):
                        per_input.append(common | {'input': int(inp),
                            'metrics': record['per_input'][f'{program}_{inp}'],
                            'calibration': calibration(group.true_label, group[['p_0', 'p_1', 'p_2']])})
        comparisons, paired = compare(records, programs, config)
        summary = root/'summary'
        summary.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(scores).to_csv(summary/'seed_metrics.csv', index=False)
        if scores:
            frame = pd.DataFrame(scores)
            numeric = frame.select_dtypes(include='number').columns.difference(['seed'])
            frame.groupby(['variant', 'program'])[numeric].agg(['mean', 'std', 'count']).to_csv(summary/'program_metrics.csv')
            frame.groupby(['variant', 'program'])[numeric].mean().groupby('variant').mean().to_csv(summary/'model_means.csv')
        write_json(summary/'per_input.json', per_input)
        write_json(summary/'comparisons.json', comparisons)
        pd.DataFrame(paired).to_csv(summary/'paired_input_deltas.csv', index=False)
        audit = {'status': 'complete' if not missing else 'incomplete', 'phase': 'A_real_only',
                 'completed_runs': len(records), 'expected_runs': len(programs)*4*len(config['seeds']),
                 'missing': missing, 'test_labels_accessed': False, 'dynamic_contribution': 'not_evaluated'}
        write_json(root/'audit.json', audit)
        lines = ['# A组四种real组合', '', f"状态：{audit['status']}；{len(records)}/{audit['expected_runs']}次。", '',
                 '输入1—12训练，13—15开发验证，排除lud；不是最终测试。选轮按Macro-F1。', '',
                 'D/H是输入范围、初始化和消息机制的整体方案比较；没有mean，不估计动态贡献增量。', '',
                 '| 比较 | 齐全程序 | 输入等权Accuracy差（百分点） | 95%区间 | SDC召回差（百分点） |',
                 '| --- | ---: | ---: | --- | ---: |']
        for name, item in comparisons.items():
            ci = item['accuracy_input_bootstrap']
            if ci is None:
                lines.append(f'| {name} | 0 | — | — | — |')
            else:
                lines.append(f"| {name} | {len(item['complete_programs'])} | {100*ci['mean_accuracy_delta']:+.3f} | "
                             f"[{100*ci['ci95_low']:+.3f}, {100*ci['ci95_high']:+.3f}] | {100*item['SDC_recall_delta']:+.3f} |")
        lines += ['', '仅完整三个种子的程序进入比较；先平均种子，再程序/输入分层配对bootstrap。',
                  '区间为未校正的探索性开发验证；SDC召回下降属于指标取舍。全分类指标、混淆矩阵、校准与效率见summary及逐运行metrics。']
        (root/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    except Exception as error:
        write_json(root/'audit.json', {'status': 'invalid', 'error': str(error), 'test_labels_accessed': False})
        raise
    print(audit)
    if missing:
        raise SystemExit(2)
    return audit
