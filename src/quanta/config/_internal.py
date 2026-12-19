# -*- coding: utf-8 -*-
"""
Created on Tue Feb 10 17:22:33 2026

@author: Porco Rosso
"""

import os
from pathlib import Path
from dotenv import load_dotenv, find_dotenv
from box import Box
import yaml
from typing import Optional, List

# Search for the '.env' file from the current working directory upwards.
# 从当前工作目录向上查找 '.env' 文件, 与下方的配置目录分开处理.
load_dotenv(find_dotenv(usecwd=True))

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))

def _find_project_root_containing_env_folder() -> Path:
    """Finds the project root containing the '.env' folder | 查找包含 '.env' 文件夹的项目根目录"""
    current_dir = Path(os.getcwd())
    while True:
        if (current_dir / '.env').is_dir():
            return current_dir

        # Stop at the filesystem root. | 到达文件系统根目录时停止查找.
        if current_dir == current_dir.parent:
            break

        current_dir = current_dir.parent

    # Fall back to the working directory. | 未找到配置目录时使用当前工作目录.
    return Path(os.getcwd())

PROJECT_ROOT = _find_project_root_containing_env_folder()

def _yaml_config(files: List[Path]) -> Box:
    """
    ===========================================================================
    Loads and merges YAML documents in file order.

    Parameters
    ----------
    files : List[Path]
        Paths to the YAML files. Later documents override earlier values
        for the same key.

    Returns
    -------
    Box
        The merged configuration object.
    ---------------------------------------------------------------------------
    按文件顺序加载并合并 YAML 文档.

    参数
    ----
    files : List[Path]
        YAML 文件路径列表. 同名配置项以后读取的值为准.

    返回
    ----
    Box
        合并后的配置对象.
    ---------------------------------------------------------------------------
    """
    config = Box(default_box=False, box_dots=True)
    for i in files:
        with open(str(i), 'r', encoding = 'utf-8') as f:
            x = yaml.safe_load_all(f)
            for j in x:
                if j:
                    config.merge_update(j)
    return config

__all__ = ['settings', 'login_info']

def settings(
    yaml_file: str,
    env_file: Optional[str] = None
) -> Box:
    """
    ===========================================================================
    Loads configuration from default and override YAML files.
    At least one of the two files must exist.

    Parameters
    ----------
    yaml_file : str
        The base configuration file name (with or without '.yaml').
    env_file : Optional[str]
        The override file name in the project's '.env' folder.
        If specified, the name is used as given. Default is None
        (use the base file name including '.yaml').

    Returns
    -------
    Box
        The merged configuration object.
    ---------------------------------------------------------------------------
    从默认和覆盖 YAML 文件加载配置. 两个文件中至少有一个须存在.

    参数
    ----
    yaml_file : str
        基础配置文件名 (可带或不带 '.yaml').
    env_file : Optional[str]
        项目 '.env' 文件夹中的覆盖文件名. 指定时按原名读取, 不补扩展名.
        默认为 None (使用带 '.yaml' 扩展名的基础配置文件名).

    返回
    ----
    Box
        合并后的配置对象.
    ---------------------------------------------------------------------------
    """
    if yaml_file[-5:].lower() != '.yaml':
        yaml_file = f"{yaml_file}.yaml"

    config_files = []

    # 1. Load package defaults first. | 先读取包内默认配置.
    default_config_path = Path(MODULE_DIR) / yaml_file
    if default_config_path.is_file():
        config_files.append(default_config_path)

    # 2. Apply project overrides. | 再合并项目配置, 覆盖同名配置项.
    override_filename = yaml_file if env_file is None else env_file
    override_config_path = PROJECT_ROOT / '.env' / override_filename
    if override_config_path.is_file():
        config_files.append(override_config_path)

    if not config_files:
        raise FileNotFoundError(f"No configuration files found for '{yaml_file}' in quanta or project's .env folder.")

    base = _yaml_config(config_files)
    return base

def login_info(
    env_file: str
) -> Box:
    """
    ===========================================================================
    Loads login credentials from the project's '.env' folder.

    Parameters
    ----------
    env_file : str
        The login info file name (with or without '.yaml').

    Returns
    -------
    Box
        The merged login credential configuration.
    ---------------------------------------------------------------------------
    从项目的 '.env' 文件夹加载登录凭据.

    参数
    ----
    env_file : str
        登录信息文件名 (可带或不带 '.yaml').

    返回
    ----
    Box
        合并后的登录凭据配置.
    ---------------------------------------------------------------------------
    """
    if env_file[-5:].lower() != '.yaml':
        env_file = f"{env_file}.yaml"

    config_files = []

    # Read credentials only from the project. | 登录凭据仅读取项目配置.
    override_config_path = PROJECT_ROOT / '.env' / env_file
    if override_config_path.is_file():
        config_files.append(override_config_path)

    if not config_files:
        raise FileNotFoundError(f"Login info file '{env_file}' not found in project's .env folder.")

    base = _yaml_config(config_files)
    return base
