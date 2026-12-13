from pathlib import Path
from configparser import ConfigParser
import argparse
# === BEGIN AI-WRITTEN CODE (OpenAI Codex) ===
import json
# === END AI-WRITTEN CODE (OpenAI Codex) ===

from openai import OpenAI

# get path to outputs & LLM prompt
cnfg = ConfigParser()
cnfg.read('config.ini')
OUTPUT_PATH = Path(cnfg['output']['outputs_path'])
LLM_CLUSTER_SUMMARIES = OUTPUT_PATH / 'cluster_information' / 'cluster_summaries_for_llm.txt'
SPOOFING_CLUSTER_PROMPT = Path('MoreCode') / 'SPOOFING_cluster_prompt.txt'

# outputh dir that Concat.py expects
OUTPUT_DIR = OUTPUT_PATH / 'llm'
OUTPUT_DIR.mkdir(parents = True, exist_ok = True)

# get API key for LLM calls
GPT_API_key = cnfg['keys']['OPENAI_API_key']

arg_parser = argparse.ArgumentParser()
arg_parser.add_argument(
    '--model',
    default = 'gpt-4o'
)
arg_parser.add_argument(
    '--temperature',
    type = float,
    default = 0.2
)

# === BEGIN AI-WRITTEN CODE (OpenAI Codex) ===
args = arg_parser.parse_args()
# === END AI-WRITTEN CODE (OpenAI Codex) ===

# make LLM call and get semantic assessment from LLM
client = OpenAI(api_key = GPT_API_key)
with (open(SPOOFING_CLUSTER_PROMPT, 'r', encoding = 'utf-8') as spoofing_file,
      open(LLM_CLUSTER_SUMMARIES, 'r', encoding = 'utf-8') as summaries_file,
      open(OUTPUT_DIR / 'llm_output.txt', 'w', encoding = 'utf-8') as output_file):
    
    spoofing_cluster_prompt = spoofing_file.read()
    llm_cluster_summaries = summaries_file.read()
    print("Making LLM call...")
    # === BEGIN AI-WRITTEN CODE (OpenAI Codex) ===
    response = client.responses.create(
        model = args.model,
        temperature = args.temperature,
        instructions = spoofing_cluster_prompt,
        input = llm_cluster_summaries
    )
    # === END AI-WRITTEN CODE (OpenAI Codex) ===

    # write response
    output_file.write(response.output_text)

# === BEGIN AI-WRITTEN CODE (OpenAI Codex) ===
with open(OUTPUT_DIR / 'run_metadata.json', 'w', encoding='utf-8') as metadata_file:
    json.dump({'model': args.model, 'temperature': args.temperature,
               'response_id': response.id, 'response_model': response.model}, metadata_file)
# === END AI-WRITTEN CODE (OpenAI Codex) ===

