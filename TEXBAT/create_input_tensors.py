from configparser import ConfigParser
from pathlib import Path
from scipy.io import loadmat

# get path to TEXBAT data
cnfg = ConfigParser()
cnfg.read('config.ini') 
texbat_data_path = Path(cnfg['data']['TEXBAT_data_path'])
processed_data_path = texbat_data_path / 'TBAT_processed'
tensors_data_path = Path(cnfg['data']['Tensors_data_path'])

# get normalization scalars
Dopp_norm = int(cnfg['feature_normalization']['DOPPLER_SHIFT_NORMALIZATION_SCALAR'])
pRange_norm = int(cnfg['feature_normalization']['PSEUDORANGE_NORMALIZATION_SCALAR'])
pReRange_norm = int(cnfg['feature_normalization']['PSEUDORANGE_RES_NORMALIZATION_SCALAR'])

train_data_path = tensors_data_path / 'train'
test_data_path = tensors_data_path / 'test'
train_data_path.mkdir(exist_ok = True)
test_data_path.mkdir(exist_ok = True)

# CHOOSE SCENARIO TO WORK WITH FROM THOSE INSTALLED; DEFAULT IS 'ds2'
scenario = 'ds2'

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

# select a subset of entries spaced at 1 second intervals (1Hz)
# these will become the input tensors for the pipeline
pre_tensors = []
F_INDEX = 0 # index of the first entry to be selected; can take values between 0 and 4, as selection takes 1 in 5 entries
for i in range(F_INDEX, samples_len, 5):
    pre_tensors.append(samples[i])

# parse CDDIS data for the chosen day

