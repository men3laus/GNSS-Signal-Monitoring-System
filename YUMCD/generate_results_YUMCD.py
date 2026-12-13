# =============================================================================
# BEGIN AI-WRITTEN CODE (OpenAI Codex)
# Generate YUMCD evaluation metrics and append a formatted report for each run.
# =============================================================================
import json
from configparser import ConfigParser
from datetime import datetime, timedelta, timezone
from math import isnan
from pathlib import Path, PureWindowsPath
from sklearn import metrics as sk

cnfg = ConfigParser()
cnfg.read('config.ini')
OUTPUT_PATH = Path(cnfg['output']['outputs_path'])
RESULTS_PATH = Path(__file__).with_name('YUMCD_results')
# The extractor skips 29 epochs, then switches to testing at 12:40:00.
TEST_START_ID = 10 * 60 - 29


def evaluate_results():
    """Print and append metrics, matching tensor<N>.json to labels[N] (1 = spoofing)."""
    labels_path = Path(__file__).with_name('yumcd_labels.json')
    labels = json.loads(labels_path.read_text(encoding = 'utf-8'))
    if not labels or not all(label in (0, 1) for label in labels):
        raise ValueError('YUMCD labels must contain 0 (normal) or 1 (spoofing).')

    files = (OUTPUT_PATH / 'test_clustering' / 'file_list.txt').read_text(encoding = 'utf-8').splitlines()
    rows = [json.loads(line) for line in
            (OUTPUT_PATH / 'fusion' / 'fused_results.jsonl').read_text(encoding = 'utf-8').splitlines()
            if line.strip()]
    rows.sort(key = lambda row: row['sample_index'])
    if not rows or [row['sample_index'] for row in rows] != list(range(len(files))):
        raise ValueError('Fusion results must match the test file list, indexed from 0 without gaps.')

    tensor_ids = [int(PureWindowsPath(file.strip()).stem.removeprefix('tensor')) for file in files]
    if len(set(tensor_ids)) != len(tensor_ids) or not all(TEST_START_ID <= i < len(labels) for i in tensor_ids):
        raise ValueError('Test tensor IDs must be unique and covered by the YUMCD test split (571 onward).')
    y_true = [labels[i] for i in tensor_ids]
    y_pred = [{'normal': 0, 'abnormal': 1}[row['final_label']] for row in rows]

    precision, recall, f1, _ = sk.precision_recall_fscore_support(
        y_true, y_pred, average = 'binary', zero_division = float('nan'),
    )
    tn, fp, fn, tp = sk.confusion_matrix(y_true, y_pred, labels = [0, 1]).ravel()
    auc = sk.roc_auc_score(y_true, [row['final_risk'] for row in rows]) if len(set(y_true)) == 2 else None
    timestamp = datetime.now(timezone(timedelta(hours = 4))).isoformat(sep = ' ', timespec = 'seconds')

    def format_metric(value, percent = True):
        return 'N/A' if isnan(value) else format(value, '.2%' if percent else '.4f')

    report = '\n'.join([
        '', '=' * 64, 'YUMCD EVALUATION | SPOOFING'.center(64), '=' * 64,
        f'Run time: {timestamp} (Dubai)',
        f'Labels:   {labels_path.name}',
        f'Samples:  {len(rows)} | Normal: {y_true.count(0)} | Spoofing: {y_true.count(1)}',
        '-' * 64,
        f'Accuracy:  {sk.accuracy_score(y_true, y_pred):.2%}',
        f'Precision: {format_metric(precision)}',
        f'Recall:    {format_metric(recall)}',
        f'F1 score:  {format_metric(f1, percent = False)}',
        f'ROC AUC:   {auc:.4f}' if auc is not None else 'ROC AUC:   N/A (only one class present)',
        '', 'Precision, recall and F1 use Spoofing (1) as the positive class.', '',
        'Confusion matrix (rows = actual, columns = predicted)',
        f"{'Actual / Predicted':<22}{'Normal':>12}{'Spoofing':>12}",
        f"{'Normal':<22}{tn:>12}{fp:>12}",
        f"{'Spoofing':<22}{fn:>12}{tp:>12}", '',
        'N/A means the metric is undefined for these labels or predictions.',
        '=' * 64, '',
    ])
    with RESULTS_PATH.open('a', encoding = 'utf-8') as results_file:
        results_file.write(report)
    print(report, end = '')
    print(f'Appended to: {RESULTS_PATH}')


if __name__ == '__main__':
    evaluate_results()
# =============================================================================
# END AI-WRITTEN CODE (OpenAI Codex)
# =============================================================================
