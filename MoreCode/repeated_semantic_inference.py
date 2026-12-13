# === BEGIN AI-WRITTEN CODE (OpenAI Codex) ===
"""Repeat only semantic inference and fusion on fixed upstream results (IV.B)."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from configparser import ConfigParser
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from MoreCode.evaluation import append_record, evaluate_run, fingerprint, load_test_labels, summarize_runs


def run_repeated_inference(scenario='yumcd'):
    config = ConfigParser()
    config.read('config.ini')
    output_path = Path(config['output']['outputs_path'])
    dataset = 'YUMCD' if scenario == 'yumcd' else 'TEXBAT'
    if scenario not in ('yumcd', 'ds2', 'ds3', 'ds7'):
        raise ValueError('Unknown dataset/scenario.')
    labels_path = Path(dataset) / ('yumcd_labels.json' if dataset == 'YUMCD' else f'{scenario}_labels.json')
    results_path = Path(dataset) / f'{dataset}_results.jsonl'
    gmm_path = output_path / 'gmm_out'
    fixed_paths = [
        Path('MoreCode/SPOOFING_cluster_prompt.txt'), labels_path,
        Path('MoreCode/semantic_assessment.py'), Path('SourceCode/Concat.py'),
        output_path / 'cluster_information' / 'cluster_summaries_for_llm.txt',
        output_path / 'test_clustering' / 'file_list.txt',
        output_path / 'test_clustering' / 'kmeans_labels.npy',
        *(gmm_path / name for name in ('gmm.pkl', 'latent_scaler.pkl', 'z_train.npy', 'z_test.npy')),
    ]
    # Include optional PCA artifacts and verify their presence is also fixed.
    def upstream_paths():
        return sorted(set(fixed_paths) | set(gmm_path.glob('*.npy')) | set(gmm_path.glob('*.pkl')))

    hashes = {str(path): fingerprint(path) for path in upstream_paths()}
    load_test_labels(dataset, labels_path, output_path / 'test_clustering' / 'file_list.txt')
    upstream_hash = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    experiment_id = uuid4().hex
    archive = output_path / 'semantic_repeats' / scenario / experiment_id
    archive.mkdir(parents=True)
    for path in upstream_paths():
        shutil.copy2(path, archive / path.name)
    (archive / 'manifest.json').write_text(json.dumps({
        'experiment_id': experiment_id, 'upstream_sha256': upstream_hash,
        'input_hashes': hashes, 'model': 'gpt-4o', 'temperature': 0.2, 'run_count': 10,
    }, allow_nan=False), encoding='utf-8')

    def assert_fixed():
        if {str(path): fingerprint(path) for path in upstream_paths()} != hashes:
            raise ValueError('Upstream inputs changed during repeated inference; comparison stopped.')

    records, scores, llm_scores = [], [], []
    baseline = None
    for repeat_index in range(1, 11):
        assert_fixed()
        run_path = archive / f'run_{repeat_index:02d}'
        run_path.mkdir()
        # No AE, GMM fitting, clustering, feature extraction, or prompt generation here.
        subprocess.run([sys.executable, 'MoreCode/semantic_assessment.py',
                        '--model', 'gpt-4o', '--temperature', '0.2'], check=True, stdout=sys.stderr)
        for name in ('llm_output.txt', 'run_metadata.json'):
            shutil.copy2(output_path / 'llm' / name, run_path / name)
        subprocess.run([sys.executable, 'SourceCode/Concat.py'], check=True, stdout=sys.stderr)
        assert_fixed()
        shutil.copy2(output_path / 'fusion' / 'fused_results.jsonl', run_path / 'fused_results.jsonl')
        record, rows = evaluate_run(dataset, 'spoofing' if scenario == 'yumcd' else scenario,
                                    labels_path, output_path, {
            'experiment_id': experiment_id, 'repeat_index': repeat_index, 'run_count': 10,
            'experiment_dir': str(archive), 'artifacts_dir': str(run_path),
            'upstream_sha256': upstream_hash,
        })
        # GMM confidence and sample/cluster identities must be identical in all repeats.
        identity = [(row['sample_index'], row['cluster_id'], row['p_gmm']) for row in rows]
        if baseline is None:
            baseline = identity
        elif identity != baseline:
            raise ValueError('Sample identities, clusters, or GMM confidence changed between repeats.')
        (run_path / 'metrics.json').write_text(json.dumps(record, allow_nan=False), encoding='utf-8')
        append_record(results_path, record)
        records.append(record)
        scores.append([row['final_risk'] for row in rows])
        llm_scores.append([row['llm_cluster_risk'] for row in rows])

    summary = summarize_runs(records, scores, llm_scores)
    (archive / 'summary.json').write_text(json.dumps(summary, allow_nan=False), encoding='utf-8')
    append_record(results_path, summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Ten semantic inference repeats on fixed upstream results.')
    parser.add_argument('--scenario', choices=['yumcd', 'ds2', 'ds3', 'ds7'], default='yumcd')
    run_repeated_inference(parser.parse_args().scenario)
# === END AI-WRITTEN CODE (OpenAI Codex) ===
