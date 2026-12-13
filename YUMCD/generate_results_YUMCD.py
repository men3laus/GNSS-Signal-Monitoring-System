# === BEGIN AI-WRITTEN CODE (OpenAI Codex) ===
"""Print and append a plain JSON evaluation record for YUMCD."""
import sys
from configparser import ConfigParser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from MoreCode.evaluation import append_record, evaluate_run

cnfg = ConfigParser()
cnfg.read('config.ini')
OUTPUT_PATH = Path(cnfg['output']['outputs_path'])
RESULTS_PATH = Path(__file__).with_name('YUMCD_results.jsonl')


def evaluate_results(metadata=None, emit=True):
    record, _ = evaluate_run('YUMCD', 'spoofing', Path(__file__).with_name('yumcd_labels.json'),
                             OUTPUT_PATH, metadata)
    append_record(RESULTS_PATH, record, emit=emit)
    return record


if __name__ == '__main__':
    evaluate_results()
# === END AI-WRITTEN CODE (OpenAI Codex) ===
