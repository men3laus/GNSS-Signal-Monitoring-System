# === BEGIN AI-WRITTEN CODE (OpenAI Codex) ===
"""Machine-readable evaluation shared by dataset scripts and inference repeats."""
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path, PureWindowsPath
from uuid import uuid4

import numpy as np
from sklearn import metrics


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def timestamp():
    return datetime.now(timezone(timedelta(hours=4))).isoformat(timespec='seconds')


def append_record(path, record, emit=True):
    """Append one strict JSON object per line; stdout contains JSON only."""
    line = json.dumps(record, allow_nan=False)
    with Path(path).open('a', encoding='utf-8') as stream:
        stream.write(line + '\n')
    if emit:
        print(line)


def score_metrics(y_true, scores, threshold):
    scores = np.asarray(scores, dtype=float)
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError('Risk scores must be finite and within [0, 1].')
    predicted = (scores >= threshold).astype(int)
    precision, recall, f1, _ = metrics.precision_recall_fscore_support(
        y_true, predicted, average='binary', zero_division=float('nan'),
    )
    tn, fp, fn, tp = metrics.confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        'accuracy': float(metrics.accuracy_score(y_true, predicted)),
        'auc': float(metrics.roc_auc_score(y_true, scores)) if len(set(y_true)) == 2 else None,
        'precision': float(precision) if np.isfinite(precision) else None,
        'recall': float(recall) if np.isfinite(recall) else None,
        'f1': float(f1) if np.isfinite(f1) else None,
        'confusion_matrix': dict(zip(('tn', 'fp', 'fn', 'tp'), map(int, (tn, fp, fn, tp)))),
    }


def load_test_labels(dataset, labels_path, files_path):
    labels_path, files_path = Path(labels_path), Path(files_path)
    labels = json.loads(labels_path.read_text(encoding='utf-8'))
    if not isinstance(labels, list) or not labels or not all(type(label) is int and label in (0, 1) for label in labels):
        raise ValueError('Labels must be a nonempty array containing only 0 and 1.')
    if dataset == 'YUMCD' and len(labels) != 1771:
        raise ValueError('YUMCD requires 1771 labels.')
    files = files_path.read_text(encoding='utf-8').splitlines()
    tensor_ids = [int(PureWindowsPath(file.strip()).stem.removeprefix('tensor')) for file in files]
    start_id = 571 if dataset == 'YUMCD' else len(labels) // 3
    if len(tensor_ids) != len(set(tensor_ids)) or set(tensor_ids) != set(range(start_id, len(labels))):
        raise ValueError('Test tensor IDs must uniquely cover the complete test split.')
    return labels, tensor_ids


def evaluate_run(dataset, scenario, labels_path, output_path, metadata=None):
    labels_path, output_path = Path(labels_path), Path(output_path)
    files_path = output_path / 'test_clustering' / 'file_list.txt'
    labels, tensor_ids = load_test_labels(dataset, labels_path, files_path)
    fused_path = output_path / 'fusion' / 'fused_results.jsonl'
    rows = [json.loads(line) for line in fused_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    rows.sort(key=lambda row: row['sample_index'])
    if not rows or [row['sample_index'] for row in rows] != list(range(len(tensor_ids))):
        raise ValueError('Fusion indices must match the complete test file list without gaps or duplicates.')
    y_true = [labels[index] for index in tensor_ids]
    fused_scores = [row['final_risk'] for row in rows]
    llm_scores = [row['llm_cluster_risk'] for row in rows]
    threshold = 0.5
    if any(row['final_label'] != ('abnormal' if row['final_risk'] >= threshold else 'normal') for row in rows):
        raise ValueError('Fusion labels disagree with the decision threshold.')
    model_metadata_path = output_path / 'llm' / 'run_metadata.json'
    model_metadata = json.loads(model_metadata_path.read_text(encoding='utf-8')) if model_metadata_path.exists() else {}
    record = {
        'model': None,
        'temperature': None,
        **model_metadata,
        **(metadata or {}),
        'record_type': 'run',
        'run_id': uuid4().hex,
        'timestamp': timestamp(),
        'dataset': dataset,
        'scenario': scenario,
        'task': 'spoofing',
        'method': 'LLM+GMM',
        'threshold': threshold,
        'labels_file': str(labels_path),
        'labels_sha256': fingerprint(labels_path),
        'test_files_sha256': fingerprint(files_path),
        'sample_count': len(rows),
        'nominal_count': y_true.count(0),
        'spoofing_count': y_true.count(1),
        **score_metrics(y_true, fused_scores, threshold),
        'llm_only': score_metrics(y_true, llm_scores, threshold),
    }
    return record, rows


def summarize_runs(records, score_runs, llm_score_runs):
    """Table I: AUC mean/std and mean of per-sample score std across runs."""
    if len(records) < 2:
        raise ValueError('Repeated-inference statistics require at least two runs.')

    def summarize(values, scores):
        result = {}
        for key in ('accuracy', 'auc', 'precision', 'recall', 'f1'):
            numbers = [row[key] for row in values]
            defined = all(number is not None for number in numbers)
            result[key + '_mean'] = float(np.mean(numbers)) if defined else None
            result[key + '_std'] = float(np.std(numbers, ddof=0)) if defined else None
        result['mean_std_score'] = float(np.std(np.asarray(scores), axis=0, ddof=0).mean())
        return result

    first = records[0]
    common_keys = ('experiment_id', 'dataset', 'scenario', 'task', 'model', 'temperature',
                   'threshold', 'labels_file', 'labels_sha256', 'test_files_sha256',
                   'upstream_sha256', 'sample_count', 'nominal_count', 'spoofing_count',
                   'experiment_dir')
    return {
        **{key: first[key] for key in common_keys if key in first},
        'record_type': 'summary',
        'timestamp': timestamp(),
        'method': 'LLM+GMM',
        'run_count': len(records),
        'std_ddof': 0,
        **summarize(records, score_runs),
        'llm_only': summarize([record['llm_only'] for record in records], llm_score_runs),
    }
# === END AI-WRITTEN CODE (OpenAI Codex) ===
