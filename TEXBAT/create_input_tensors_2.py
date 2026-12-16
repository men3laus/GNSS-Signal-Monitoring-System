from configparser import ConfigParser
from pathlib import Path
from scipy.io import loadmat
from gnss_lib_py import RinexNav
import json
import argparse
# ===== BEGIN AI-CREATED CODE =====
import numpy as np
from sklearn.preprocessing import MinMaxScaler
# ===== END AI-CREATED CODE =====

# get path to TEXBAT data
cnfg = ConfigParser()
cnfg.read('config.ini') 
texbat_data_path = Path(cnfg['data']['TEXBAT_data_path'])
processed_data_path = texbat_data_path / 'TBAT_processed'
tensors_data_path = Path(cnfg['data']['Tensors_data_path'])

# add main folder to the virtual environment's Python search path
import sys
sys.path.insert(0, str(texbat_data_path.parent))

# get helper function
from MoreCode.pseudorange_residuals import calculate_pseudorange_residual

# path to data pulled from CDDIS
cddis_data_path = texbat_data_path / 'CDDIS'

train_data_path = tensors_data_path / 'train'
test_data_path = tensors_data_path / 'test'
train_data_path.mkdir(exist_ok = True)
test_data_path.mkdir(exist_ok = True)

# allow desired scenario to be passed as a command-line argument
arg_parser = argparse.ArgumentParser()
arg_parser.add_argument(
    '--scenario',
    choices = ['ds2', 'ds3', 'ds7'],
    default = 'ds2',
)

# store spoofing signal start times (offsets) for each scenario according to Table 2, Lemmenes paper
# NOTE: these are calculated "in seconds after start of scenario two" 
ONSETS = {'ds2':110.1, 'ds3': 118.9, 'ds7':110}

# store signal start offsets relative to cleanStatic
# "time into recording at which sample 0 was received"
OFFSETS = {'ds2': 2.99691752, 'ds3': 2.20332084, 'ds7': 0}

# CHOOSE SCENARIO TO WORK WITH FROM THOSE INSTALLED; DEFAULT IS 'ds2'
scenario = arg_parser.parse_args().scenario

# CHOOSE DAY WHOSE EPHEMERIS DATA WE WANT TO PULL FROM CDDIS;
# DEFAULT IS 258 BECAUSE cleanStatic was recorded on the 14th of Sep
# NOTE: it is assumed that the chosen day's ephemeris data is already downloaded from CDDIS (see: tasks.py)
cddis_day = 258

# pull data from TEXBAT files
channel_data = loadmat(processed_data_path / scenario / 'channel.mat')['channel'].T
navsol_data = loadmat(processed_data_path / scenario / 'navsol.mat')['navsol'].T
ch_entries, ch_features = channel_data.shape
navsol_entries, navsol_fields = navsol_data.shape

# aggregate entries by ORT into timestamped, cross-satellite ‘samples’
samples = []
samples_len = 0
last_ORT = -1
for entry_index in range(ch_entries):
    entry = channel_data[entry_index]

    # filter out entries with invalid ORT, pseudorange, or carrier phase measurements
    if entry[2] == 9999 or entry[9] == 0:
        continue

    # place entry in sample based on whole seconds of week + fractional
    if entry[3] + entry[4] != last_ORT:
       samples.append([])
       samples_len += 1
       samples[samples_len-1].append(entry)
       last_ORT = entry[3] + entry[4]
    else:
       samples[samples_len-1].append(entry)

# keep every native epoch (approximately 5 Hz)
# these will become the input tensors for the pipeline
pre_tensors = []
F_INDEX = 0 # index of the first entry to be selected
for i in range(F_INDEX, samples_len):
    pre_tensors.append(samples[i])

# remove all pre-tensors without corresponding navsol data for their timestamps
pre_tensors_2 = []
for pre_tensor in pre_tensors:
    entry = pre_tensor[0]
    entry_ORT = entry[3] + entry[4]

    for solution in navsol_data:
        if solution[1] + solution[2] == entry_ORT:
            pre_tensors_2.append(pre_tensor)
            break

# parse CDDIS data for the chosen day
ephemerides = RinexNav(cddis_data_path / str(cddis_day) / f"brdc{cddis_day}0.12n")

# create tensors and their ground truth label
tensors = []
tensor_labels = []
onset = ONSETS[scenario] + OFFSETS['ds2'] - OFFSETS[scenario]
for pre_tensor_id in range(24, len(pre_tensors_2)):
    pre_tensor = pre_tensors_2[pre_tensor_id]
    tensor = []
    for i in range(32):
        tensor.append([0]*6)
    
    # create the set of features for the satellites who correspond to an entry in the pre-tensor
    # and pad the rest of the 32 x 6 tensor with 0
    for entry in pre_tensor:
        satellite_number = int(entry[13])

        if satellite_number <= 32:
            # get corresponding navsol data for the timestamp
            solution = []
            for solution_it in navsol_data:
                if solution_it[1] + solution_it[2] == entry[3] + entry[4]:
                    solution = solution_it
                    break

            # Carrier-over-Noise ration and its temporal statistics
            tensor[satellite_number - 1][0] = entry[8]

            mean = 0; mean_cnt = 0
            for sum_idx in range(25):
                # for the rolling mean, use the previous pre-tensors' measurements for the same satellite
                for past_entry in pre_tensors_2[pre_tensor_id - sum_idx]:
                    if past_entry[13] == satellite_number and past_entry[8] != 0:
                        mean += past_entry[8]
                        mean_cnt += 1
            if mean_cnt != 0:
                mean /= mean_cnt
            tensor[satellite_number - 1][1] = mean
                
            var = 0; var_cnt = 0
            for var_idx in range(25):
                for past_entry in pre_tensors_2[pre_tensor_id - var_idx]:
                    if past_entry[13] == satellite_number and past_entry[8] != 0:
                        var += (past_entry[8] - mean) ** 2
                        var_cnt += 1
            if var_cnt != 0:
                var /= var_cnt
            tensor[satellite_number - 1][2] = var

            # Doppler shift, pseudorange, and pseudorange residual
            tensor[satellite_number - 1][3] = entry[5]
            tensor[satellite_number - 1][4] = entry[7]
            tensor[satellite_number - 1][5] = calculate_pseudorange_residual(entry, solution, ephemerides)

    tensors.append(tensor)
    if pre_tensor[0][1] >= onset:
        tensor_labels.append(1)
    else:
        tensor_labels.append(0)

# ===== BEGIN AI-CREATED CODE =====
labels = np.asarray(tensor_labels)
train_ids, test_ids = [], []
for label in (0, 1):
    ids = np.flatnonzero(labels == label)
    boundary = len(ids) // 3
    # Purge 24 epochs after class/split boundaries so 25-epoch histories do not overlap.
    train_ids.append(ids[(24 if label else 0):boundary])
    test_ids.append(ids[boundary + 24:])
n_train = 2 * min(map(len, train_ids))
n_test = 2 * min(map(len, test_ids))
if not n_train or not n_test:
    raise ValueError('Not enough nominal/spoofing samples for balanced, purged splits.')
indices = np.concatenate([ids[:n_train // 2] for ids in train_ids]
                         + [ids[:n_test // 2] for ids in test_ids])
x = np.asarray(tensors, dtype=float)[indices]
tensor_labels = labels[indices].tolist()
valid = x.any(axis=2)
scaler = MinMaxScaler(clip=True).fit(x[:n_train][valid[:n_train]])
x[valid] = scaler.transform(x[valid])
tensors = x.tolist()
# ===== END AI-CREATED CODE =====

# create the JSON files with training tensors first, matching the reordered labels
for i in range(n_train):
    with open(train_data_path / f'tensor{i}.json', 'w') as tensor_file:
        json.dump(tensors[i], tensor_file, indent = 4)

for i in range(n_train, len(tensors)):
    with open(test_data_path / f'tensor{i}.json', 'w') as tensor_file:
        json.dump(tensors[i], tensor_file, indent = 4)

# create a JSON file with ground truth labels
with open(Path.cwd() / 'TEXBAT' / f'{scenario}_labels_2.json', 'w') as label_file:
    json.dump(tensor_labels, label_file, indent = 4)

