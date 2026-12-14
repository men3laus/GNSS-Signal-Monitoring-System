from configparser import ConfigParser
from pathlib import Path
import json
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import argparse

# get path to YUMCD data
cnfg = ConfigParser()
cnfg.read('config.ini') 
yumcd_data_path = Path(cnfg['data']['YUMCD_data_path'])
processed_data_path = yumcd_data_path / '1221' / 'Processed data'
tensors_data_path = Path(cnfg['data']['Tensors_data_path'])

train_data_path = tensors_data_path / 'train'
test_data_path = tensors_data_path / 'test'
train_data_path.mkdir(exist_ok = True)
test_data_path.mkdir(exist_ok = True)

# allow for timeframe's start and end to be passed as command line arguments; set defaults from framework paper
arg_parser = argparse.ArgumentParser()
arg_parser.add_argument('--start-time-hour', type = int, default = 12)
arg_parser.add_argument('--end-time-hour', type = int, default = 13)
arg_parser.add_argument('--start-time-minute', type = int, default = 30)
arg_parser.add_argument('--end-time-minute', type = int, default = '00')
args = arg_parser.parse_args()

start_time = args.start_time_hour * 3600 + args.start_time_minute * 60
end_time = args.end_time_hour * 3600 + args.end_time_minute * 60
hours = range(start_time // 3600, (end_time - 1) // 3600 + 1)

# concatenate all observation and satellite information for the hours within the timeframe
total_observation_dict = {}
total_satellite_dict = {}
for hour in hours:
    with open(processed_data_path / f'observation{hour}.json', 'r') as observation_file:
        for (key, value) in json.load(observation_file).items():
            total_observation_dict.setdefault(key, []).extend(value)
    with open(processed_data_path / f'satelliteInfomation{hour}.json', 'r') as satellite_file:
        for (key, value) in json.load(satellite_file).items():
            if hour == 14 and key == 'prRes_G':
                value.insert(53 * 60 + 56, [0] * 32) # pads one identified missing record to avoid misalignment
            total_satellite_dict.setdefault(key, []).extend(value)

# get day-wide spoofing timings from paper
day_spoofing_log = []
for i in range(24 * 3600):
    # ===== BEGIN AI-CREATED CODE =====
    if (
        45150 <= i <= 45420
        or 45521 <= i <= 45680
        or 45845 <= i <= 46550
        or 46620 <= i <= 46920
        or 47910 <= i <= 48220
        or 48470 <= i <= 49070
        or 49020 <= i <= 49560
        or 49630 <= i <= 50160
        or 50165 <= i <= 50399
        or 50700 <= i <= 51018
        or 51120 <= i <= 51300
        or 51480 <= i <= 52200
        or 52500 <= i <= 52815
        or 53100 <= i <= 53430
        or 53520 <= i <= 53880
        or 54660 <= i <= 54900
        or 55020 <= i <= 55800
        or 56580 <= i <= 56880
        or 57300 <= i <= 57600
        or 58200 <= i <= 58530
        or 58800 <= i <= 58980
        or 59400 <= i <= 59760
        or 60000 <= i <= 60240
    ):
        # ===== END AI-CREATED CODE =====
        day_spoofing_log.append(1)
    else:
        day_spoofing_log.append(0)

# parse processed data and arrange train/test samples as outlined in section IV.A. for the SPOOFING scenario
test_time = start_time + (end_time - start_time) // 3
tensors = []
ground_truth_labels = []
# we'll start 29 seconds in to be able to calculate 30s moving mean/variance
for idx in range(start_time + 29, end_time):
    time_idx = idx - (start_time // 3600) * 3600
    tensor_temp = []
    for satll_idx in range(32):
        features = []

        # Carrier-over-Noise ration and its temporal statistics
        features.append(total_observation_dict['cn0_G1'][time_idx][satll_idx])

        mean = 0; mean_cnt = 0
        if features[0] != 0:
            for sum_idx in range(time_idx, time_idx - 30, -1):
                if(total_observation_dict['cn0_G1'][sum_idx][satll_idx] != 0):
                    mean += total_observation_dict['cn0_G1'][sum_idx][satll_idx]
                    mean_cnt += 1
            if mean_cnt != 0:
                mean /= mean_cnt
        features.append(mean)

        var = 0; var_cnt = 0
        if features[0] != 0:
            for var_idx in range(time_idx, time_idx - 30, -1):
                if(total_observation_dict['cn0_G1'][var_idx][satll_idx] != 0):
                    var += (total_observation_dict['cn0_G1'][var_idx][satll_idx] - mean) ** 2
                    var_cnt += 1
            if var_cnt != 0:
                var /= var_cnt
        features.append(var)
        
        # Doppler shift, pseudorange, and pseudorange residual
        features.append(
            total_observation_dict['cpMes_G1'][time_idx][satll_idx]
        ) # NOTE: swap
        features.append(
            total_observation_dict['prMes_G1'][time_idx][satll_idx]
        )
        features.append(
            total_satellite_dict['prRes_G'][time_idx][satll_idx]
        )
        
        tensor_temp.append(features)
        
    tensors.append(tensor_temp)
    ground_truth_labels.append(day_spoofing_log[idx])

with open(Path.cwd() / 'YUMCD' /  'yumcd_labels.json', 'w') as log_file:
    json.dump(ground_truth_labels, log_file, indent = 4)

# ===== BEGIN AI-CREATED CODE =====
n_train = test_time - start_time - 29
x = np.asarray(tensors, dtype=float)
valid = x.any(axis=2)
scaler = MinMaxScaler(clip=True).fit(x[:n_train][valid[:n_train]])
x[valid] = scaler.transform(x[valid])
tensors = x.tolist()

for tensor, sample in enumerate(tensors):
    output_path = train_data_path if tensor < n_train else test_data_path
    with open(output_path / f'tensor{tensor}.json', 'w') as tensor_file:
        json.dump(sample, tensor_file, indent = 4)

with open(tensors_data_path / 'yumcd_run.json', 'w') as run_file:
    json.dump({key: f'{seconds // 3600:02}:{seconds % 3600 // 60:02}:{seconds % 60:02}'
               for key, seconds in (('start', start_time), ('test_start', test_time), ('end', end_time))}, run_file)
# ===== END AI-CREATED CODE =====
