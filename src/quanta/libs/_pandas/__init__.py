import pandas as pd
import os
from pathlib import Path
import importlib

from ._options import options_api

import warnings
warnings.simplefilter(action='ignore')
# Third-party library imports. | 第三方库导入.
from pylab import mpl
mpl.rcParams['font.sans-serif'] = ['Microsoft YaHei']
import numpy as np
#np.set_printoptions(legacy='1.25')
MODULE_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
path = 'quanta.libs._pandas'
# Discover subpackages and import each main module. | 发现子包并导入各自的 main 模块.
folders = [x.name for x in MODULE_DIR.iterdir() if x.is_dir() and not x.name.startswith('__')]
for folder_name in folders:
    try:
        # Import by module name, without exec. | 按模块名导入, 不使用 exec.
        module_path = f"{path}.{folder_name}.main"
        module = importlib.import_module(module_path)
        # Expose the module as <folder>_main. | 将模块绑定为 <folder>_main.
        globals()[f"{folder_name}_main"] = module
        #print(f"Successfully imported {module_path}")
    except Exception as e:
        # Report one failed import and continue. | 打印单个导入失败并继续其余子包.
        print(f"Failed to import {folder_name}: {e}")
