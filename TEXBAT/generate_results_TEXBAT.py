# === BEGIN AI-WRITTEN CODE (OpenAI Codex) ===
"""Print and append a plain JSON evaluation record for a TEXBAT scenario."""
import argparse
import sys
from configparser import ConfigParser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from MoreCode.evaluation import append_record, evaluate_run

cnfg = ConfigParser()
cnfg.read('config.ini')
OUTPUT_PATH = Path(cnfg['output']['outputs_path'])
RESULTS_PATH = Path(__file__).with_name('TEXBAT_results.jsonl')


def evaluate_results(scenario='ds2', metadata=None, emit=True):
    if scenario not in ('ds2', 'ds3', 'ds7'):
        raise ValueError('Unknown TEXBAT scenario.')
    record, _ = evaluate_run('TEXBAT', scenario, Path(__file__).with_name(f'{scenario}_labels.json'),
                             OUTPUT_PATH, metadata)
    append_record(RESULTS_PATH, record, emit=emit)
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate TEXBAT pipeline results as JSON.')
    parser.add_argument('--scenario', choices=['ds2', 'ds3', 'ds7'], default='ds2')
    evaluate_results(parser.parse_args().scenario)
# === END AI-WRITTEN CODE (OpenAI Codex) ===
