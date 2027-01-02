# -*- coding: utf-8 -*-
"""
Created on Tue Feb 10 17:38:54 2026

@author: Porco Rosso
"""

from quanta.config import settings
from typing import Optional
config = settings('libs').db

__all__ = ['data_trans']

def data_trans(
    data_type: str,
    recommend_settings: Optional[str] = None
) -> str:
    """
    ===========================================================================
    Translates a data type string to the target engine standard.
    Uses target data_type mapping; unknown base types map to UNDIFINED.
    Size suffixes are kept only for mapped types listed under MPS.

    Parameters
    ----------
    data_type : str
        The source data type, possibly with a size argument (e.g., 'VARCHAR(10)').
    recommend_settings : Optional[str]
        The target engine name. Default is None (configured engine).

    Returns
    -------
    str
        The translated data type in the target standard.
    ---------------------------------------------------------------------------
    将数据类型字符串转换为目标引擎标准.
    使用目标引擎的 data_type 映射; 未知基础类型映射为 UNDIFINED.
    仅当映射后的类型列在 MPS 中时保留大小后缀.

    参数
    ----
    data_type : str
        源数据类型, 可能带大小参数 (例如 'VARCHAR(10)').
    recommend_settings : Optional[str]
        目标引擎名称. 默认为 None (配置的引擎).

    返回
    ----
    str
        目标标准下的数据类型.
    ---------------------------------------------------------------------------
    """
    parts = data_type.split('(')
    base_type = parts[0].upper()
    recommend_settings = config.recommend_settings if recommend_settings is None else recommend_settings
    dic = config[recommend_settings].data_type.to_dict()
    translated_type = dic.get(base_type, dic['UNDIFINED'])
    if len(parts) > 1 and (translated_type in dic['MPS']):
        return f"{translated_type}({parts[1]}"
    return translated_type
    
