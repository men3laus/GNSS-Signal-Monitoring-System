# Vladimir Șontea (NetID: vs3006) Capstone Project

## Full Pipeline Implementation of a Label-Free GNSS Spoofing Framework

**About**
This section concerns the implementation of the pipeline originally conceived in [this](https://doi.org/10.1109/LCOMM.2026.3670467) paper.

**Preliminary Requirements**
1. **latest** *Python* installed with **latest** distribution of *pip*.
2. The '1221' folder found [here](https://data.mendeley.com/datasets/nxk9r22wd6/1). For ease of operations, suggested practice is extracting it to a new subfolder of this master folder (e.g., *./data/*).
3. A *config.ini* file following the structure of the example. **All fields are mandatory**.

**Execution Instructions**
1. Run *launch.py* **from repository root** using the existing *Python* distribution. The path to the virtual environment's Python installation will be written to the file *venvPython_path.txt*.
2. After *launch.py* finishes configuring the virtual environment, use <p align = 'center'>*```<venvPython_path> -m invoke runPipelineWithYUMCD```*</p> to run the entire pipeline, from input extraction to fusion/final decisions.

**Cleanup**

To delete the artifacts covered by the `clear` task, run the following commands in PowerShell **from the repository root**, using **system Python**. First stop Python processes using `.venv` and run `deactivate` if the environment is active.

These paths match `config.ini_example`. Adjust the data and output paths if your `config.ini` uses different locations.

```powershell
python -c "import shutil; shutil.rmtree('data/train', ignore_errors=True)"
python -c "import shutil; shutil.rmtree('data/test', ignore_errors=True)"
python -c "import shutil; shutil.rmtree('data/TBAT_processed', ignore_errors=True)"
python -c "import shutil; shutil.rmtree('data/CDDIS', ignore_errors=True)"
python -c "import shutil; shutil.rmtree('outputs', ignore_errors=True)"
python -c "import shutil; shutil.rmtree('.venv')"
python -c "from pathlib import Path; Path('venvPython_path.txt').unlink(missing_ok=True)"
```
