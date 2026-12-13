from configparser import ConfigParser
from pathlib import Path
import json
# === BEGIN AI-WRITTEN CODE (OpenAI Codex) ===
import numpy as np
# === END AI-WRITTEN CODE (OpenAI Codex) ===

# get path to YUMCD data
cnfg = ConfigParser()
cnfg.read('config.ini') 
yumcd_data_path = Path(cnfg['data']['YUMCD_data_path'])
processed_data_path = yumcd_data_path / '1221' / 'Processed data'
tensors_data_path = Path(cnfg['data']['Tensors_data_path'])

tensor = 0
train_data_path = tensors_data_path / 'train'
test_data_path = tensors_data_path / 'test'
train_data_path.mkdir(exist_ok = True)
test_data_path.mkdir(exist_ok = True)

# parse processed data and arrange train/test samples as outlined in section IV.A. for the SPOOFING scenario
with (
    open(processed_data_path / 'observation12.json', 'r') as observation_file,
    open(processed_data_path / 'satelliteInfomation12.json', 'r') as satellite_file
):
    observation_dict = json.load(observation_file)
    satellite_dict = json.load(satellite_file)

    # training samples are selected from 12:30:00 to 12:39:59, testing from 12:40:00 to 12:59:59
    st_index = 30 * 60
    test_index = st_index + 10 * 60
    fn_index = st_index + 30 * 60

    # 
    tensor_labels = []
    # === BEGIN AI-WRITTEN CODE (OpenAI Codex) ===
    # Revised attack 3 ends at 12:49:10 inclusive (1150 s after 12:30:00),
    # replacing Table 13's 12:55:50 endpoint; all other intervals stay unchanged.
    for time_idx in range(29, fn_index - st_index):
        if time_idx >= 150 and time_idx <= 420 \
            or time_idx >= 521 and time_idx <= 680  \
                or time_idx >= 845 and time_idx <= 1150 \
                    or time_idx >= 1620 and time_idx <= 1920:
            tensor_labels.append(1)
        else:
            tensor_labels.append(0)
    # === END AI-WRITTEN CODE (OpenAI Codex) ===
    with open(Path.cwd() / 'YUMCD' / f'yumcd_labels.json', 'w') as label_file:
        json.dump(tensor_labels, label_file, indent = 4)

    # we'll start at 12:30:29 to be able to calculate 30s moving mean/variance
    # === BEGIN AI-WRITTEN CODE (OpenAI Codex) ===
    tensors = []
    # === END AI-WRITTEN CODE (OpenAI Codex) ===
    for time_idx in range(st_index + 29, fn_index):
        tensor_temp = []
        for satll_idx in range(32):
            features = []

            # Carrier-over-Noise ration and its temporal statistics
            features.append(observation_dict['cn0_G1'][time_idx][satll_idx])

            mean = 0; mean_cnt = 0
            if features[0] != 0:
                for sum_idx in range(time_idx, time_idx - 30, -1):
                    if(observation_dict['cn0_G1'][sum_idx][satll_idx] != 0):
                        mean += observation_dict['cn0_G1'][sum_idx][satll_idx]
                        mean_cnt += 1
                if mean_cnt != 0:
                    mean /= mean_cnt
            features.append(mean)

            var = 0; var_cnt = 0
            if features[0] != 0:
                for var_idx in range(time_idx, time_idx - 30, -1):
                    if(observation_dict['cn0_G1'][var_idx][satll_idx] != 0):
                        var += (observation_dict['cn0_G1'][var_idx][satll_idx] - mean) ** 2
                        var_cnt += 1
                if var_cnt != 0:
                    var /= var_cnt
            features.append(var)
            
            # Doppler shift, pseudorange, and pseudorange residual
            features.append(
                observation_dict['cpMes_G1'][time_idx][satll_idx]
            ) # NOTE: swap
            features.append(
                observation_dict['prMes_G1'][time_idx][satll_idx]
            )
            features.append(
                satellite_dict['prRes_G'][time_idx][satll_idx]
            )
            
            tensor_temp.append(features)

        # === BEGIN AI-WRITTEN CODE (OpenAI Codex) ===
        tensors.append(tensor_temp)
        # === END AI-WRITTEN CODE (OpenAI Codex) ===

    # === BEGIN AI-WRITTEN CODE (OpenAI Codex) ===
    # Figure 3 requires features in [0, 1]. Fit each feature's bounds across
    # training epochs and satellites only, excluding all-zero padding rows.
    tensors = np.asarray(tensors, dtype = np.float64)
    train_count = test_index - (st_index + 29)
    valid_satellites = np.any(tensors != 0, axis = 2)
    train_features = tensors[:train_count][valid_satellites[:train_count]]
    if train_features.size == 0:
        raise ValueError('Cannot normalize YUMCD features without valid training satellites.')
    feature_min = train_features.min(axis = 0)
    feature_range = train_features.max(axis = 0) - feature_min

    # Constant training features map to zero. Test values beyond the training
    # bounds are clipped, and absent satellites retain their all-zero padding.
    normalized = np.zeros_like(tensors)
    np.divide(tensors - feature_min, feature_range, out = normalized,
              where = feature_range > 0)
    np.clip(normalized, 0.0, 1.0, out = normalized)
    normalized[~valid_satellites] = 0.0

    for tensor, tensor_temp in enumerate(normalized):
        split_path = train_data_path if tensor < train_count else test_data_path
        with open(split_path / f'tensor{tensor}.json', 'w') as tensor_file:
            json.dump(tensor_temp.tolist(), tensor_file, indent = 4)
    # === END AI-WRITTEN CODE (OpenAI Codex) ===


        

    


