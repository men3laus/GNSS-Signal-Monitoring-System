from pathlib import Path
from invoke import task
import shutil
from configparser import ConfigParser
import requests
from unlzw3 import unlzw

# verify that a virtual environment was created successfully
venv_path = Path('.venv')
if not venv_path.is_dir():
    raise RuntimeError("Virtual environment was not configured. Please run launch.py!")

# get path to venv's Python installation
with open('venvPython_path.txt', 'r') as file:
    venv_Python_path = Path(file.read())

# get paths
cnfg = ConfigParser()
cnfg.read('config.ini')
DATA_PATH = Path(cnfg['data']['Tensors_data_path'])
OUTPUT_PATH = Path(cnfg['output']['outputs_path'])
TEXBAT_PATH = Path(cnfg['data']['TEXBAT_data_path'])

# hardcode TEXBAT retrieval URL 
TEXBAT_URL = 'https://rnl-data.ae.utexas.edu/datastore/texbat/processed/'
CDDIS_2012_URL = 'https://cddis.nasa.gov/archive/gnss/data/daily/2012/'

# get login credentials
earthdataUsername = cnfg['authentication']['EARTHDATA_LOGIN_USERNAME']
earthdataPassword = cnfg['authentication']['EARTHDATA_LOGIN_PASSWORD']

global GLOBAL_ID
GLOBAL_ID = 0

@task
# only delete pipeline artifacts, keep /.venv
def clearPipeline(cxt):
    # created tensors
    shutil.rmtree(DATA_PATH / 'train', ignore_errors = True)
    shutil.rmtree(DATA_PATH / 'test', ignore_errors = True)

    # installed data
    shutil.rmtree(TEXBAT_PATH / 'TBAT_processed', ignore_errors = True)
    shutil.rmtree(TEXBAT_PATH / 'CDDIS', ignore_errors = True)
    
    # outputs
    shutil.rmtree(OUTPUT_PATH, ignore_errors = True)

@task
def runPipelineWithYUMCD(cxt, id, model = 'gpt-4o', temperature = '0.2', time_frame = [12, 30, 13, 0]):
    # created tensors
    shutil.rmtree(DATA_PATH / 'train', ignore_errors = True)
    shutil.rmtree(DATA_PATH / 'test', ignore_errors = True)
    
    start_hour, start_minute, end_hour, end_minute = time_frame

    cxt.run(f'"{venv_Python_path}" YUMCD/create_input_tensors.py \
            --start-time-hour {start_hour} --start-time-minute {start_minute}\
            --end-time-hour {end_hour} --end-time-minute {end_minute}')
    runPipelineFromTensorsShortcut(cxt)

    for _ in range(10):
        cxt.run(f'"{venv_Python_path}" MoreCode/semantic_assessment.py --model {model} --temperature {temperature}')
        cxt.run(f'"{venv_Python_path}" SourceCode/Concat.py')
        cxt.run(f'"{venv_Python_path}" YUMCD/generate_results_YUMCD.py --ID {id}')

@task
def replicateYUMCDResults(cxt):
    # installed data
    shutil.rmtree(TEXBAT_PATH / 'TBAT_processed', ignore_errors = True)
    shutil.rmtree(TEXBAT_PATH / 'CDDIS', ignore_errors = True)
        
    # outputs
    shutil.rmtree(OUTPUT_PATH, ignore_errors = True)

    global GLOBAL_ID
    for model in ['gpt-4o', 'gpt-5.6', 'gpt-6.1-terra']:
        for temp in [0.2, 0.1, 0]:
            runPipelineWithYUMCD(cxt, id = str(GLOBAL_ID + 1) + str((GLOBAL_ID + 1)**2), model = model, temperature = temp)
            GLOBAL_ID += 1

@task
def expandYUMCDResults(cxt):
    # installed data
    shutil.rmtree(TEXBAT_PATH / 'TBAT_processed', ignore_errors = True)
    shutil.rmtree(TEXBAT_PATH / 'CDDIS', ignore_errors = True)

    # outputs
    shutil.rmtree(OUTPUT_PATH, ignore_errors = True)

    global GLOBAL_ID
    for time_frame in [[12, 30, 13,  0], [14, 12, 14, 42], [14, 43, 15, 13], [15, 36, 16,  6], [16, 16, 16, 46], [13, 16, 14, 16], [15, 36, 16, 36]]:
        start_hour, start_minute, end_hour, end_minute = time_frame
        id = f'{GLOBAL_ID + 1}{(GLOBAL_ID + 1)**2}'
        runPipelineWithYUMCD(cxt, id = id, time_frame = time_frame)
        GLOBAL_ID += 1

@task
def YUMCDResults(cxt):
    clearPipeline(cxt)

    # any previous results
    (Path.cwd() / 'YUMCD' / 'YUMCD_results').unlink(missing_ok = True)

    global GLOBAL_ID
    GLOBAL_ID = 0

    replicateYUMCDResults(cxt)
    expandYUMCDResults(cxt)

@task
def installTEXBAT(cxt):    
    # define which scenarios present within the (cloud) 'processed' folder we're interested in
    scenarios = ['ds2', 'ds3', 'ds7']
    
    # define which files we want from each scenario present within the (cloud) 'processed' folder
    target_files = [
        'channel.mat', 'navsol.mat'
    ]

    # define which days' ephemeris data we want to pull from CDDIS; format is DDD
    cddis_days = ['258', '259', '260']

    # define location for local version of the 'processed' folder
    PROCESSED_PATH = TEXBAT_PATH / 'TBAT_processed'
    PROCESSED_PATH.mkdir(parents = True, exist_ok = True)

    # define location for data pulled from CDDIS
    CDDIS_PATH = TEXBAT_PATH / 'CDDIS'
    CDDIS_PATH.mkdir(parents = True, exist_ok = True)

    for scenario in scenarios:
        (PROCESSED_PATH / scenario).mkdir(parents = True, exist_ok = True)
        
        for target_file in target_files:
            # retrieve file
            print(f"Retrieving {TEXBAT_URL[8:]}{scenario}/{target_file} ...", flush = True)
            possible_quick_access_Path = Path('data_samples') / 'TBAT_processed' / scenario / target_file
            final_destination_Path = PROCESSED_PATH / scenario / target_file

            # check if file is among those pre-installed within data_samples
            if possible_quick_access_Path.is_file():
                shutil.copy(possible_quick_access_Path, final_destination_Path)
                continue
            
            response = requests.get(TEXBAT_URL + scenario + '/' + target_file)
            response.raise_for_status()

            with open(final_destination_Path, 'wb') as file:
                file.write(response.content)

    # open session for Earthdata login
    login_session = requests.session()
    login_session.auth = (earthdataUsername, earthdataPassword)

    for day in cddis_days:
        (CDDIS_PATH / day).mkdir(parents = True, exist_ok = True)
        filename = f'brdc{day}0.12n.Z'

        # retrieve file
        print(f"Retrieving {CDDIS_2012_URL[8:]}{day}/12n/{filename}")
        possible_quick_access_Path = Path('data_samples') / 'CDDIS' / day / filename[:len(filename)-2]
        final_destination_Path = CDDIS_PATH / day / filename[:len(filename)-2]

        # check if file is among those pre-installed within data_samples
        if possible_quick_access_Path.is_file():
            shutil.copy(possible_quick_access_Path, final_destination_Path)
            continue
        
        response1 = login_session.get(CDDIS_2012_URL + day + '/' + '12n/' + filename)
        response1.raise_for_status()

        # check if request got redirected to the Earthdata login portal
        redirect_flag = False
        for response in response1.history:
            if response.status_code == 302:
                redirect_flag = True
                break
        if redirect_flag:
            response2 = login_session.get(response1.url)
            response2.raise_for_status()
            compressed_data = response2.content
        else:
            compressed_data = response1.content
        
        # decompress and log daily data
        decompressed_data = unlzw(compressed_data)
        with open(final_destination_Path, 'wb') as file:
            file.write(decompressed_data)

@task
def runPipelineWithTEXBAT(cxt):
    global GLOBAL_ID 
    
    shutil.rmtree(DATA_PATH / 'train', ignore_errors = True)
    shutil.rmtree(DATA_PATH / 'test', ignore_errors = True)
    shutil.rmtree(OUTPUT_PATH, ignore_errors = True)

    # clear any previous results
    (Path.cwd() / 'TEXBAT' / 'TEXBAT_results').unlink(missing_ok = True)

    cxt.run(f'"{venv_Python_path}" -m invoke installTEXBAT')

    cxt.run(f'"{venv_Python_path}" TEXBAT/create_input_tensors.py --scenario ds2')
    cxt.run(f'"{venv_Python_path}" -m invoke runPipelineFromTensorsShortcut')
    for _ in range(10):
        # run pipeline on ds2 and evaluate 
        cxt.run(f'"{venv_Python_path}" MoreCode/semantic_assessment.py')
        cxt.run(f'"{venv_Python_path}" SourceCode/Concat.py')
        cxt.run(f'"{venv_Python_path}" TEXBAT/generate_results_TEXBAT.py --scenario ds2 --ID {GLOBAL_ID + 1}{(GLOBAL_ID + 1)**2}')
    GLOBAL_ID += 1

    # run pipeline on ds3 and evaluate
    shutil.rmtree(DATA_PATH / 'train', ignore_errors = True)
    shutil.rmtree(DATA_PATH / 'test', ignore_errors = True)
    shutil.rmtree(OUTPUT_PATH, ignore_errors = True)
    cxt.run(f'"{venv_Python_path}" TEXBAT/create_input_tensors.py --scenario ds3')
    cxt.run(f'"{venv_Python_path}" -m invoke runPipelineFromTensorsShortcut')
    for _ in range(10):
        cxt.run(f'"{venv_Python_path}" MoreCode/semantic_assessment.py')
        cxt.run(f'"{venv_Python_path}" SourceCode/Concat.py')
        cxt.run(f'"{venv_Python_path}" TEXBAT/generate_results_TEXBAT.py --scenario ds3 --ID {GLOBAL_ID + 1}{(GLOBAL_ID + 1)**2}')
    GLOBAL_ID += 1

    # run pipeline on ds7 and evaluate
    shutil.rmtree(DATA_PATH / 'train', ignore_errors = True)
    shutil.rmtree(DATA_PATH / 'test', ignore_errors = True)
    shutil.rmtree(OUTPUT_PATH, ignore_errors = True)
    cxt.run(f'"{venv_Python_path}" TEXBAT/create_input_tensors.py --scenario ds7')
    cxt.run(f'"{venv_Python_path}" -m invoke runPipelineFromTensorsShortcut')
    for _ in range(10):
        cxt.run(f'"{venv_Python_path}" MoreCode/semantic_assessment.py')
        cxt.run(f'"{venv_Python_path}" SourceCode/Concat.py')
        cxt.run(f'"{venv_Python_path}" TEXBAT/generate_results_TEXBAT.py --scenario ds7 --ID {GLOBAL_ID + 1}{(GLOBAL_ID + 1)**2}')
    GLOBAL_ID += 1

    # run pipeline on ds2 with alternative tensor creation
    shutil.rmtree(DATA_PATH / 'train', ignore_errors = True)
    shutil.rmtree(DATA_PATH / 'test', ignore_errors = True)
    shutil.rmtree(OUTPUT_PATH, ignore_errors = True)
    cxt.run(f'"{venv_Python_path}" TEXBAT/create_input_tensors_2.py --scenario ds2')
    cxt.run(f'"{venv_Python_path}" -m invoke runPipelineFromTensorsShortcut')
    for _ in range(10):
        cxt.run(f'"{venv_Python_path}" MoreCode/semantic_assessment.py')
        cxt.run(f'"{venv_Python_path}" SourceCode/Concat.py')
        cxt.run(f'"{venv_Python_path}" TEXBAT/generate_results_TEXBAT.py --scenario ds2 --ID {GLOBAL_ID + 1}{(GLOBAL_ID + 1)**2} --protocol-2')
    GLOBAL_ID += 1

    # run pipeline on ds3 with alternative tensor creation
    shutil.rmtree(DATA_PATH / 'train', ignore_errors = True)
    shutil.rmtree(DATA_PATH / 'test', ignore_errors = True)
    shutil.rmtree(OUTPUT_PATH, ignore_errors = True)
    cxt.run(f'"{venv_Python_path}" TEXBAT/create_input_tensors_2.py --scenario ds3')
    cxt.run(f'"{venv_Python_path}" -m invoke runPipelineFromTensorsShortcut')
    for _ in range(10):
        cxt.run(f'"{venv_Python_path}" MoreCode/semantic_assessment.py')
        cxt.run(f'"{venv_Python_path}" SourceCode/Concat.py')
        cxt.run(f'"{venv_Python_path}" TEXBAT/generate_results_TEXBAT.py --scenario ds3 --ID {GLOBAL_ID + 1}{(GLOBAL_ID + 1)**2} --protocol-2')
    GLOBAL_ID += 1

    # run pipeline on ds7 with alternative tensor creation
    shutil.rmtree(DATA_PATH / 'train', ignore_errors = True)
    shutil.rmtree(DATA_PATH / 'test', ignore_errors = True)
    shutil.rmtree(OUTPUT_PATH, ignore_errors = True)
    cxt.run(f'"{venv_Python_path}" TEXBAT/create_input_tensors_2.py --scenario ds7')
    cxt.run(f'"{venv_Python_path}" -m invoke runPipelineFromTensorsShortcut')
    for _ in range(10):
        cxt.run(f'"{venv_Python_path}" MoreCode/semantic_assessment.py')
        cxt.run(f'"{venv_Python_path}" SourceCode/Concat.py')
        cxt.run(f'"{venv_Python_path}" TEXBAT/generate_results_TEXBAT.py --scenario ds7 --ID {GLOBAL_ID + 1}{(GLOBAL_ID + 1)**2} --protocol-2')
    GLOBAL_ID += 1



@task
def runPipelineFromTensorsShortcut(cxt):
    cxt.run(f'"{venv_Python_path}" SourceCode/AE.py')
    cxt.run(f'"{venv_Python_path}" SourceCode/GMM.py')
    cxt.run(f'"{venv_Python_path}" SourceCode/kNN.py')
    cxt.run(f'"{venv_Python_path}" SourceCode/feature.py')
    cxt.run(f'"{venv_Python_path}" SourceCode/prompt.py')

