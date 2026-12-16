# ===== BEGIN AI-CREATED CODE =====
import argparse
import json
from configparser import ConfigParser
from pathlib import Path, PureWindowsPath
from sklearn.metrics import accuracy_score, roc_auc_score

cnfg = ConfigParser()
cnfg.read('config.ini')
OUTPUT_PATH = Path(cnfg['output']['outputs_path'])
RESULTS_PATH = Path(__file__).with_name('TEXBAT_results')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def evaluate_results(scenario='ds2', experiment_id=None, protocol_2=False):
    """Append a YUMCD-style JSON record for the selected TEXBAT scenario."""
    suffix = '_2' if protocol_2 else ''
    labels = read_json(Path(__file__).with_name(f'{scenario}_labels{suffix}.json'))
    split_ids = {
        split: [int(PureWindowsPath(name).stem.removeprefix('tensor'))
                for name in path.read_text(encoding='utf-8').splitlines()]
        for split, path in (
            ('train', OUTPUT_PATH / 'gmm_out' / 'train_file_list.txt'),
            ('test', OUTPUT_PATH / 'test_clustering' / 'file_list.txt'),
        )
    }
    rows = sorted((json.loads(line) for line in
                   (OUTPUT_PATH / 'fusion' / 'fused_results.jsonl').read_text(encoding='utf-8').splitlines()
                   if line.strip()), key=lambda row: row['sample_index'])
    if not all(split_ids.values()) or sorted(split_ids['train'] + split_ids['test']) != list(range(len(labels))):
        raise ValueError('Train and test file lists must cover every label exactly once.')
    if [row['sample_index'] for row in rows] != list(range(len(split_ids['test']))):
        raise ValueError('Fusion results must match the test file list without gaps or duplicates.')
    if not all(label in (0, 1) for label in labels):
        raise ValueError('Labels must be 0 (nominal) or 1 (spoofing).')

    splits = {split: [labels[i] for i in ids] for split, ids in split_ids.items()}
    y_true = splits['test']
    record = {
        'experiment_id': experiment_id,
        'accuracy': accuracy_score(y_true, [{'normal': 0, 'abnormal': 1}[row['final_label']] for row in rows]),
        'roc_auc': roc_auc_score(y_true, [row['final_risk'] for row in rows]) if len(set(y_true)) == 2 else None,
        'labels': {split: {'total': len(values), 'nominal': values.count(0), 'spoofing': values.count(1),
                           'nominal_fraction': values.count(0) / len(values)} for split, values in splits.items()},
        'scenario': scenario,
        **read_json(OUTPUT_PATH / 'llm' / 'run_settings.json'),
    }
    with RESULTS_PATH.open('a', encoding='utf-8') as results_file:
        results_file.write(json.dumps(record, allow_nan=False) + '\n')
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Evaluate TEXBAT pipeline results.')
    parser.add_argument('--scenario', choices = ['ds2', 'ds3', 'ds7'], default = 'ds2')
    parser.add_argument('--ID', type=str)
    parser.add_argument('--protocol-2', action='store_true', help='Use labels from the second tensor creator.')
    args = parser.parse_args()
    evaluate_results(args.scenario, args.ID, args.protocol_2)
# ===== END AI-CREATED CODE =====
