# -*- coding: utf-8 -*-
"""
Created on Fri Feb 20 15:40:15 2026

@author: Porco Rosso
"""

import numpy as np
import pandas as pd
from quanta.libs._pandas.gen.portfolio import PortfolioResult as _PortfolioResult, _align

from functools import lru_cache, partial
from typing import Optional, Union, Dict, Any, Tuple
from quanta.libs._flow._main import __instance__
from quanta.libs.utils._decorator import defaults
from quanta.config import settings
from quanta.libs.utils import dict_to_dataclass

col_info = settings('data').public_keys.recommend_settings.key
portfolio_types = settings('data').public_keys.recommend_settings.portfolio_types
config = settings('flow')

@lru_cache(maxsize=4)
def industry(code: str) -> Dict[str, pd.DataFrame]:
    """
    ===========================================================================
    Retrieves industry classification boolean masks for all industry codes.

    Parameters
    ----------
    code : str
        The industry label column key (e.g., 'swl1_code').

    Returns
    -------
    Dict[str, pd.DataFrame]
        Boolean masks per industry, True indicating membership.
    ---------------------------------------------------------------------------
    获取所有行业分类的布尔掩码.

    参数
    ----
    code : str
        行业标签列键 (例如 'swl1_code').

    返回
    ----
    Dict[str, pd.DataFrame]
        每个行业的布尔掩码, True 表示属于该行业.
    ---------------------------------------------------------------------------
    """
    x = __instance__['astock'].multilize(code)
    stock_list = x.columns.get_level_values(__instance__['trade_keys'].astock_code).unique().sort_values()
    dic = {i: x[i].reindex(stock_list, axis=1).fillna(False) for i in x.columns.get_level_values(code).unique().sort_values()}
    return dic

# One binding shared by all consumers of the investable universe.
_filter_defaults = partial(
    defaults, 'flow.filtered',
    listing_limit='flow.listing.limit',
    drop_st='flow.not_st.value',
)


@defaults(listing_limit='flow.listing.limit')
@lru_cache(maxsize=8)
def listing(
    listing_limit: int = 126,
    portfolio_type: str = 'astock'
) -> pd.DataFrame:
    """
    ===========================================================================
    Checks if assets meet the minimum listing duration requirement.

    Parameters
    ----------
    listing_limit : int
        Minimum number of periods since listing. Default is 126.
    portfolio_type : str
        The type of portfolio (e.g., 'astock', 'afund'). Default is 'astock'.

    Returns
    -------
    pd.DataFrame
        Boolean DataFrame where True indicates meeting the requirement.
    ---------------------------------------------------------------------------
    检查资产是否满足最小上市时长要求.

    参数
    ----
    listing_limit : int
        自上市以来的最小周期数. 默认为 126.
    portfolio_type : str
        投资组合类型 (例如 'astock', 'afund'). 默认为 'astock'.

    返回
    ----
    pd.DataFrame
        布尔值 DataFrame, True 表示满足要求.
    ---------------------------------------------------------------------------
    """
    ins = __instance__.get(portfolio_type).listing(listing_limit)
    return ins

@defaults('flow.not_st')
@lru_cache(maxsize=8)
def not_st(
    value: Optional[int] = 1,
    portfolio_type: str = 'astock'
) -> pd.DataFrame:
    """
    ===========================================================================
    Filters out assets under Special Treatment (ST) status.

    Parameters
    ----------
    value : int, optional
        Default 1. None disables ST filtering.
    portfolio_type : str
        The type of portfolio. Default is 'astock'.

    Returns
    -------
    pd.DataFrame
        Boolean DataFrame where True indicates non-ST status.
    ---------------------------------------------------------------------------
    过滤掉处于特别处理 (ST) 状态的资产.

    参数
    ----
    value : int, optional
        ST 阈值默认为 1。None 不过滤。
    portfolio_type : str
        投资组合类型. 默认为 'astock'.

    返回
    ----
    pd.DataFrame
        布尔值 DataFrame, True 表示非 ST 状态.
    ---------------------------------------------------------------------------
    """
    ins = __instance__.get(portfolio_type).not_st(value)
    return ins

@defaults('flow.tradestatus')
@lru_cache(maxsize=8)
def enstatus(
    portfolio_type: str = 'astock',
    periods: Optional[int] = 126,
    min_periods: Optional[int] = None
) -> pd.DataFrame:
    """
    ===========================================================================
    Checks if assets are in a tradable status (e.g., not suspended).

    Parameters
    ----------
    portfolio_type : str
        The type of portfolio. Default is 'astock'.
    periods : Optional[int]
        Default 126 trading days. None checks only the current row.
    min_periods : Optional[int]
        The tradable count must exceed this value. Default is periods // 2.

    Returns
    -------
    pd.DataFrame
        Boolean mask. DataFrame.f.tradestatus() applies it to the input.
    ---------------------------------------------------------------------------
    检查资产是否处于可交易状态 (例如未停牌).

    参数
    ----
    portfolio_type : str
        投资组合类型. 默认为 'astock'.
    periods : Optional[int]
        默认窗口为 126 个交易日。显式传入 None 仅检查当日状态。
    min_periods : Optional[int]
        可交易天数须严格大于此值. 默认为 periods // 2.

    返回
    ----
    pd.DataFrame
        可交易掩码. DataFrame.f.tradestatus() 返回应用掩码后的原表数据.
    ---------------------------------------------------------------------------
    """
    ins = __instance__.get(portfolio_type)(config.status.tradestatus)
    ins = ~ins.astype(bool)
    if periods is not None:
        min_periods = periods // 2 if min_periods is None else min_periods
        ins = ins & (ins.rolling(periods, min_periods=1).sum() > min_periods)
    return ins

@_filter_defaults('flow.tradestatus')
@lru_cache(maxsize=8)
def filtered(
    listing_limit: int = 126,
    drop_st: Optional[int] = 1,
    tradestatus: bool = True,
    portfolio_type: str = 'astock',
    periods: Optional[int] = 126,
    min_periods: Optional[int] = None
) -> pd.DataFrame:
    """
    ===========================================================================
    Filter by listing age. Only A-shares also use ST and trading status.

    Parameters
    ----------
    listing_limit : int
        Minimum listing duration. Default is 126.
    drop_st : int
        ST status threshold to drop. Default is 1.
    tradestatus : bool
        Whether to filter by tradable status. Default is True.
    portfolio_type : str
        The type of portfolio. Default is 'astock'.
    periods : int, optional
        Default 126 trading days, shared with IC and automatic portfolio filtering.
        None checks only the current day.
    min_periods : int, optional
        Tradable days must exceed this threshold. Default is periods // 2.

    Returns
    -------
    pd.DataFrame
        Combined mask. DataFrame.f.filtered() returns the masked data.
    ---------------------------------------------------------------------------
    按上市时长过滤, 仅 A 股额外检查 ST 标记和交易状态.

    参数
    ----
    listing_limit : int
        最小上市时长. 默认为 126.
    drop_st : int
        要剔除的 ST 状态阈值. 默认为 1.
    tradestatus : bool
        是否按交易状态过滤. 默认为 True.
    portfolio_type : str
        投资组合类型. 默认为 'astock'.
    periods : int, optional
        默认 126 个交易日，与 IC 和组合自动过滤共用。显式传入 None 仅检查当日。
    min_periods : int, optional
        窗口内可交易天数须严格大于此值. 默认为 periods // 2.

    返回
    ----
    pd.DataFrame
        满足所有条件的布尔掩码. DataFrame.f.filtered() 返回过滤后的数据.
    ---------------------------------------------------------------------------
    """
    dic = {'listing': listing(listing_limit, portfolio_type)}
    if portfolio_type == 'astock':
        if drop_st is not None:
            dic['not_st'] = not_st(drop_st)
        if tradestatus:
            dic['statusable'] = enstatus(periods=periods, min_periods=min_periods)
    count = len(dic)
    dic = pd.concat(dic, axis=1)
    dic = dic.T.groupby(level=list(range(1, dic.columns.nlevels))).sum().T.astype(int)
    dic = dic >= count
    return dic

@lru_cache(maxsize=8)
def index_members(index_code: Optional[str] = None) -> pd.DataFrame:
    """
    ===========================================================================
    Retrieves a boolean mask of constituents for a given index.

    Parameters
    ----------
    index_code : Optional[str]
        The identifier for the index (e.g., 'star', 'hs300'). Default is None.

    Returns
    -------
    pd.DataFrame
        Boolean mask of index members over time.
    ---------------------------------------------------------------------------
    获取给定指数成份股的布尔掩码.

    参数
    ----
    index_code : Optional[str]
        指数标识符 (例如 'star', 'hs300'). 默认为 None.

    返回
    ----
    pd.DataFrame
        随时间变化的指数成份股布尔掩码.
    ---------------------------------------------------------------------------
    """
    if index_code == 'star':
        cols = getattr(__instance__.get('astock'), config.listing.astock_list.table)(config.listing.astock_list.column).index
        col = [col for col in cols if str(col)[:3] in config.star_code]
        x = pd.DataFrame(True, columns=col, index=__instance__.get('trade_days')).loc[config.start_date:]
    else:
        code = config.index_mapping.get(index_code, None)
        if code is None:
            raise ValueError(f'Undefined index_code: {index_code}')
        x = __instance__.get('aindex').multilize(col_info.astock_code)[code]
    return x

def label(
    code: Optional[str] = None,
    df: Optional[pd.DataFrame] = None,
    portfolio_type: Optional[str] = None
) -> pd.DataFrame:
    """
    ===========================================================================
    Generates labels or indicators for specific categories or asset sets.

    Parameters
    ----------
    code : Optional[str]
        The category/column name to pivot on.
    df : Optional[pd.DataFrame]
        Input data to be labeled. If None, uses multilize on internal data.
    portfolio_type : Optional[str]
        The type of portfolio if df is None.

    Returns
    -------
    pd.DataFrame
        Boolean indicator DataFrame.
    ---------------------------------------------------------------------------
    为特定类别或资产集生成标签或指示器.

    参数
    ----
    code : Optional[str]
        透视所依据的类别/列名.
    df : Optional[pd.DataFrame]
        要标记的输入数据. 如果为 None, 则对内部数据使用 multilize.
    portfolio_type : Optional[str]
        如果 df 为 None 时的投资组合类型.

    返回
    ----
    pd.DataFrame
        布尔指示器 DataFrame.
    ---------------------------------------------------------------------------
    """
    if df is None:
        x = __instance__.get(portfolio_type).multilize(code)
    else:
        x = df.stack().dropna().to_frame(code if code is not None else 'other_code')
        x['temp_value'] = 1
        x = x.set_index(x.columns[0], append=True)['temp_value'].unstack(x.index.names[0]).T
        if x.columns.names[0] in [col_info.astock_code, col_info.afund_code]:
            x.columns = x.columns.swaplevel(-1, 0)
        x = x.notnull()
    return x

def expand(
    df: pd.DataFrame,
    target_df: pd.DataFrame,
    level: Optional[Union[int, str]] = None
) -> pd.DataFrame:
    """
    ===========================================================================
    Expands a low-level attribute DataFrame to match the multi-level
    index structure of a target DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        The attribute data to expand.
    target_df : pd.DataFrame
        The target data with the desired structure.
    level : Optional[Union[int, str]]
        The level name or index to align on.

    Returns
    -------
    pd.DataFrame
        The expanded DataFrame.
    ---------------------------------------------------------------------------
    扩展低级属性 DataFrame 以匹配目标 DataFrame 的多级索引结构.

    参数
    ----
    df : pd.DataFrame
        要扩展的属性数据.
    target_df : pd.DataFrame
        具有所需结构的目标数据.
    level : Optional[Union[int, str]]
        对齐所依据的层级名称或索引.

    返回
    ----
    pd.DataFrame
        扩展后的 DataFrame.
    ---------------------------------------------------------------------------
    """
    level = list(set(df.columns.names) & set(target_df.columns.names))[0] if level is None else level
    x = df.reindex(target_df.columns.get_level_values(level), axis=1)
    x.columns = target_df.columns
    return x

def info(
    df_obj: pd.DataFrame,
    column: str,
    portfolio_type: Optional[str] = None
) -> pd.DataFrame:
    """
    ===========================================================================
    Fetches meta-information for each asset in a DataFrame.

    Parameters
    ----------
    df_obj : pd.DataFrame
        The input DataFrame indexed by date/asset.
    column : str
        The meta-info column to fetch (e.g., 'industry').
    portfolio_type : Optional[str]
        The portfolio type. Inferred from column names if None.

    Returns
    -------
    pd.DataFrame
        DataFrame of the same shape as df_obj containing meta-info.
    ---------------------------------------------------------------------------
    为 DataFrame 中的每个资产获取元信息.

    参数
    ----
    df_obj : pd.DataFrame
        按日期/资产索引的输入 DataFrame.
    column : str
        要获取的元信息列 (例如 'industry').
    portfolio_type : Optional[str]
        投资组合类型. 如果为 None, 则从列名推断.

    返回
    ----
    pd.DataFrame
        与 df_obj 形状相同且包含元信息的 DataFrame.
    ---------------------------------------------------------------------------
    """
    portfolio_type = df_obj.columns.name.split('_')[0] if portfolio_type is None else portfolio_type
    df = __instance__.get(portfolio_type)(column).reindex_like(df_obj)
    return df

def series_info(
    series_obj: pd.Series,
    column: str,
    portfolio_type: Optional[str] = None,
    **kwargs
) -> pd.Series:
    """
    ===========================================================================
    Fetches meta-information for assets in a single-period Series.

    Parameters
    ----------
    series_obj : pd.Series
        Series representing assets for a single period.
    column : str
        The meta-info column to fetch.
    portfolio_type : Optional[str]
        The portfolio type.

    Returns
    -------
    pd.Series
        Series containing meta-info.
    ---------------------------------------------------------------------------
    为单周期 Series 中的资产获取元信息.

    参数
    ----
    series_obj : pd.Series
        表示单周期资产的 Series.
    column : str
        要获取的元信息列.
    portfolio_type : Optional[str]
        投资组合类型.

    返回
    ----
    pd.Series
        包含元信息的 Series.
    ---------------------------------------------------------------------------
    """
    kwargs  = {'end': series_obj.name} | kwargs
    portfolio_type = series_obj.index.name.split('_')[0] if portfolio_type is None else portfolio_type
    try:
        df = __instance__.get(portfolio_type)(column).loc[series_obj.name].reindex(series_obj.index)
    except Exception:
        df = __instance__.get(portfolio_type)(column, **kwargs).reindex(series_obj.index, axis=1)
    return df

def day_shift(
    series_obj: pd.Series,
    n: int = 1,
    copy: bool = True
) -> pd.Series:
    """
    ===========================================================================
    Shifts the date name of a Series by a specific number of trading days.

    Parameters
    ----------
    series_obj : pd.Series
        The input Series named by date.
    n : int
        The number of trading days to shift. Default is 1.
    copy : bool
        Whether to return a copy. Default is True.

    Returns
    -------
    pd.Series
        The Series with the shifted date as its name.
    ---------------------------------------------------------------------------
    将 Series 的日期名称平移指定的交易日数.

    参数
    ----
    series_obj : pd.Series
        以日期命名的输入 Series.
    n : int
        平移的交易日数. 默认为 1.
    copy : bool
        是否返回副本. 默认为 True.

    返回
    ----
    pd.Series
        以平移后日期为名称的 Series.
    ---------------------------------------------------------------------------
    """
    if n != 0:
        days = __instance__.get('trade_days')
        day = days.index.get_loc(series_obj.name) + n
        day = days[day]
    else:
        day = series_obj.name
    if copy:
        x = series_obj.copy()
        x.name = day
        return x
    else:
        series_obj.name = day
        return series_obj

def parameter_standard(
    parameters: pd.DataFrame,
    sub: float = 0.95,
    **kwargs: Any
) -> pd.DataFrame:
    """
    ===========================================================================
    Standardizes regression parameters using a logistic-like transformation.

    Parameters
    ----------
    parameters : pd.DataFrame
        The input regression coefficients.
    sub : float
        The subtraction constant for adjustment. Default is 0.95.
    **kwargs : Any
        Additional keyword arguments.

    Returns
    -------
    pd.DataFrame
        The standardized parameters.
    ---------------------------------------------------------------------------
    使用类逻辑回归变换对回归参数进行标准化.

    参数
    ----
    parameters : pd.DataFrame
        输入的回归系数.
    sub : float
        用于调整的减法常数. 默认为 0.95.
    **kwargs : Any
        附加关键字参数.

    返回
    ----
    pd.DataFrame
        标准化后的参数.
    ---------------------------------------------------------------------------
    """
    x = (np.exp(parameters) - sub) / (1 + np.exp(parameters))
    return x

def merge(
    *factors: pd.DataFrame,
    standard: bool = True,
    zero_adj: bool = True,
    portfolio_type: Optional[str] = None,
    detail = False,
    **kwargs: Any
) -> pd.DataFrame:
    """
    ===========================================================================
    Regress returns on each lagged factor. Transform the coefficients and
    smooth them over five rows before averaging the scaled factors.

    Parameters
    ----------
    *factors : pd.DataFrame
        The factors to be merged.
    standard : bool
        Whether to standardize factors before merging. Default is True.
    zero_adj : bool
        Clip negative smoothed coefficients to zero. Default is True.
    portfolio_type : Optional[str]
        The type of portfolio.
    detail : bool
        Return the coefficients instead of the composite. Default is False.
    **kwargs : Any
        Arguments passed to parameter_standard().

    Returns
    -------
    pd.DataFrame or dict
        Composite factor, or coefficients keyed by input position.
    ---------------------------------------------------------------------------
    将收益率分别对滞后一期的因子回归. 系数变换后取五期均值,
    用所得系数缩放各因子, 再取算术平均.

    参数
    ----
    *factors : pd.DataFrame
        要合并的因子.
    standard : bool
        合并前是否对因子进行标准化. 默认为 True.
    zero_adj : bool
        是否将平滑后的负系数置零, 默认为 True.
    portfolio_type : Optional[str]
        投资组合类型.
    detail : bool
        是否仅返回系数, 默认为 False.
    **kwargs : Any
        传给 parameter_standard() 的参数.

    返回
    ----
    pd.DataFrame 或 dict
        综合因子, 或以因子输入位置为键的系数字典.
    ---------------------------------------------------------------------------
    """
    if portfolio_type is None:
        types = list(set([i.columns.name.split('_')[0] for i in factors]))
        if len(types) > 1:
            raise ValueError("factors' portfolio types are not unique...")
        else:
            portfolio_type = types[0]
    factors_dict = {i: (j.stats.standard() if standard else j) for i, j in enumerate(factors)}
    ins = __instance__[portfolio_type]
    for i, j in factors_dict.items():
        parameters = ins(config.trade_keys.returns).stats.neutral(fac=j.shift()).params.fac
        parameters = parameter_standard(parameters, **kwargs).rolling(5).mean()
        if zero_adj:
            parameters = parameters.clip(0)
        if detail:
           factors_dict[i] = parameters
        else:
            factors_dict[i] = factors_dict[i].mul(parameters, axis=0)
    if detail:
        return factors_dict
    else:
        factors_merged = pd.concat(factors_dict, axis=1).T.groupby(level=1).mean().T
        return factors_merged

@_filter_defaults('gen', 'returns')
def port(
    df_obj: pd.DataFrame,
    ret: Optional[pd.DataFrame] = None,
    listing_limit: int = 126,
    drop_st: Optional[int] = 1,
    tradestatus: bool = True,
    portfolio_type: Optional[str] = None,
    *,
    rule: int | list | dict = 10,
    order: bool = False,
    weight: str | pd.DataFrame | None = None,
    shift: int = 1,
    roll: int = 1,
    fillna: bool = True,
    weight_shift: int = 0,
    min_count: int = 1,
    return_stats: bool = False,
    start_date: str | pd.Timestamp | None = '2017',
) -> pd.DataFrame | _PortfolioResult:
    """
    ===========================================================================
    Compute group returns with flow filters and independent sorts by default.

    Parameters
    ----------
    df_obj : pd.DataFrame
        Dates by assets, or by (factor, asset) pairs. Selected factors share
        the intersection of their asset columns.
    ret : pd.DataFrame, optional
        None loads returns and applies the filters below. Supply a return panel
        to skip automatic filtering.
    listing_limit : int
        Minimum listing age for automatic filtering, default 126.
    drop_st : int, optional
        ST exclusion threshold for A shares, default 1. None skips this check.
    tradestatus : bool
        Apply the A-share trading status filter, default True.
    portfolio_type : str, optional
        Flow universe, e.g. astock. Inferred from the final column level name
        when loading data.
    rule : int, list, np.ndarray or dict
        Bin count, increasing edges from 0 to 1, or rules in factor order. A
        rank on an upper edge stays in that bin. The accessor defaults to ten
        bins.
    order : bool
        True ranks within each parent. False ranks each factor independently on
        its own non-missing values.
    weight : str or pd.DataFrame, optional
        None gives equal weights by default. A field name loads weights from
        flow. A DataFrame supplies them directly.
    shift : int
        Signal lag in rows, default 1. Applied after calendar expansion when
        fillna is True, otherwise before alignment.
    roll : int
        Forward arithmetic mean window including the current row, default 1.
        Incomplete windows have missing returns.
    fillna : bool
        Carry entire signal and weight rows to new dates, not missing cells
        within a row. Accessors default to True.
    weight_shift : int
        Nonnegative weight lag after alignment to the return calendar. Default
        0, independent of shift.
    min_count : int
        Minimum valid observations per group, default 1. Only returns are
        masked below this threshold.
    return_stats : bool
        Return membership statistics with returns if True. Default False.
    start_date : str or pd.Timestamp, optional
        Inclusive lower bound applied after aggregation, default '2017'. None
        keeps all dates.

    Returns
    -------
    pd.DataFrame or PortfolioResult
        Returns by date and group. With return_stats=True, also provide count,
        valid_count, weight_sum and coverage on the same axes.
    ---------------------------------------------------------------------------
    使用 flow 数据源和资产池过滤条件计算分组收益, 默认独立分组.

    参数
    --
    df_obj : pd.DataFrame
        行是日期, 列为资产或 (因子, 资产). 多因子取所选因子资产列的交集.
    ret : pd.DataFrame, optional
        默认 None, 自动获取收益并应用下列过滤条件. 传入收益表时跳过自动过滤.
    listing_limit : int
        自动过滤时的最少上市天数, 默认 126.
    drop_st : int, optional
        A 股 ST 剔除阈值, 默认 1. None 跳过此项.
    tradestatus : bool
        是否应用 A 股交易状态过滤, 默认 True.
    portfolio_type : str, optional
        数据源类型, 如 astock. 自动取数时默认从末级列名推断.
    rule : int, list, np.ndarray or dict
        等分组数, 从 0 到 1 严格递增的边界, 或按因子顺序给出的规则字典. 分位数恰好等于上界时归入本组. 访问器默认十组.
    order : bool
        True 在各父组内排名. False 对各因子的非缺失值分别做全截面排名.
    weight : str or pd.DataFrame, optional
        默认 None, 即等权. 字段名表示从 flow 读取权重, 也可直接传入权重表.
    shift : int
        分组信号滞后行数, 默认 1. fillna=True 时先扩展至收益日历再移位, 否则先按原始行移位.
    roll : int
        含当日的向前算术平均窗口, 默认 1. 窗口不完整时收益缺失.
    fillna : bool
        按整行延续分组信号及权重至新增日期, 不填补原有行内的缺失值. 访问器默认 True.
    weight_shift : int
        权重对齐收益日历后的滞后行数, 非负, 默认 0, 与 shift 独立.
    min_count : int
        每组最少有效样本数, 默认 1. 低于门槛时只将收益置为 NaN, 保留统计量.
    return_stats : bool
        是否同时返回组合成员统计, 默认 False.
    start_date : str or pd.Timestamp, optional
        聚合后截取结果的起始日期, 含当日, 默认 '2017'. None 保留全部日期.

    返回
    --
    pd.DataFrame or PortfolioResult
        行是日期, 列是组合. return_stats=True 时还返回同轴的成员数, 有效数, 权重和及覆盖率.
    ---------------------------------------------------------------------------
    """
    if weight is not None and not isinstance(weight, (str, pd.DataFrame)):
        raise TypeError('weight must be None, a flow field name or a DataFrame')
    if ret is None or isinstance(weight, str):
        if portfolio_type is None:
            name = df_obj.columns.names[-1]
            if isinstance(name, str):
                portfolio_type = name.split('_', 1)[0]
        if portfolio_type not in portfolio_types:
            raise ValueError('Specify a valid portfolio_type to load flow data')
        source = __instance__[portfolio_type]
        if ret is None:
            ret = source(config.trade_keys.returns)
            universe = filtered(listing_limit, drop_st, tradestatus, portfolio_type)
            # Apply one mask in asset order. | 各因子按资产顺序共用同一掩码.
            assets = df_obj.columns.get_level_values(-1)
            mask = universe.reindex(index=df_obj.index, columns=assets)
            df_obj = df_obj.where(mask.to_numpy(dtype=bool, na_value=False))
        if isinstance(weight, str):
            weight = source(weight)

    result = df_obj.gen.group_return(
        ret, rule=rule, order=order, weight=weight, shift=shift, roll=roll,
        fillna=fillna, weight_shift=weight_shift, min_count=min_count,
        return_stats=return_stats,
    )
    if start_date is None:
        return result

    def since(frame: pd.DataFrame) -> pd.DataFrame:
        """Slice the final table only | 仅截取最终结果表"""
        return frame.loc[start_date:] if len(frame.index) else frame

    if return_stats:
        return _PortfolioResult(since(result.returns), since(result.count),
                                since(result.valid_count), since(result.weight_sum))
    return since(result)


def trend(
    df_obj: pd.DataFrame,
    periods: int = 21,
    *, method: str = 'corr', normalize: Optional[str] = None,
    min_periods: Optional[int] = None, l2: float = 0.0, dtype=None
) -> pd.DataFrame:
    """
    ===========================================================================
    Compute a rolling time correlation or trend slope. normalize, l2 and
    dtype apply only to slopes.

    Parameters
    ----------
    df_obj : pd.DataFrame
        Time series by column. Slopes also accept financial windows
        indexed by date and report position.
    periods : int
        Window size, including missing positions.
    method : str
        'corr' computes time correlation. 'slope' fits an intercept and
        slope against positions 0 to periods - 1.
    normalize : str, optional
        Divide by 'mean' or 'abs_mean'. A zero divisor gives NaN.
    min_periods : int, optional
        Defaults to periods // 4 for correlation and 2 for slope.
    l2 : float
        Ridge penalty on both intercept and slope.
    dtype : dtype, optional
        Precision after normalization and for output. Default is float64.

    Returns
    -------
    pd.DataFrame
        Correlation or slope by column. For slopes, ordinary series start
        with the first full window. Financial windows are fitted per date.
    ---------------------------------------------------------------------------
    计算滚动时间相关系数或趋势斜率. normalize, l2 和 dtype 仅用于斜率模式.

    参数
    ----
    df_obj : pd.DataFrame
        每列一个时间序列. 斜率模式也接受以日期和报告期位置为索引的财报窗口.
    periods : int
        窗口长度, 缺失值也占位置.
    method : str
        'corr' 计算时间相关系数. 'slope' 对窗口位置 0 至 periods - 1
        拟合带截距的斜率.
    normalize : str, optional
        可按均值 'mean' 或均值绝对值 'abs_mean' 归一化. 分母为零时返回 NaN.
    min_periods : int, optional
        相关系数默认取 periods // 4, 斜率默认取 2.
    l2 : float
        同时作用于截距和斜率的岭惩罚系数.
    dtype : dtype, optional
        归一化后的计算和输出精度, 默认为 float64.

    返回
    ----
    pd.DataFrame
        各列的时间相关系数或斜率. 普通序列从首个完整窗口开始计算斜率,
        财报窗口按日期独立拟合.
    ---------------------------------------------------------------------------
    """
    if not isinstance(periods, (int, np.integer)) or periods < 1:
        raise ValueError('periods must be a positive integer')
    if method == 'slope':
        from quanta.libs._flow._extra_pandas._trend import slope
        return slope(df_obj, int(periods), normalize, min_periods, l2, dtype)
    if method != 'corr':
        raise ValueError("method must be 'corr' or 'slope'")
    if normalize is not None or l2 != 0 or dtype is not None:
        raise ValueError('normalize, l2 and dtype are only supported for slope')
    minimum = periods // 4 if min_periods is None else min_periods
    # Broadcast one clock across columns. | 所有列共用同一时间向量.
    clock = np.broadcast_to(np.arange(len(df_obj))[:, None], df_obj.shape)
    x = pd.DataFrame(clock, index=df_obj.index, columns=df_obj.columns, copy=False)
    return df_obj.rolling(periods, min_periods=minimum).corr(x)

@_filter_defaults('returns')
def ic(
    df_obj: pd.DataFrame,
    shift: int = 1,
    listing_limit: int = 126,
    drop_st: Optional[int] = 1,
    tradestatus: bool = True,
    portfolio_type: Optional[str] = None,
    *,
    fillna: bool = True,
) -> pd.Series:
    """
    ===========================================================================
    Calculates Information Coefficient (IC) for a factor.

    Parameters
    ----------
    df_obj : pd.DataFrame
        The factor values.
    shift : int
        Signal lag in rows, as in f.port(). Default is 1.
    fillna : bool
        True carries whole signal rows onto the return calendar before lagging,
        including after the last signal. False lags original observations first.
    listing_limit : int
        Minimum listing duration. Default is 126.
    drop_st : int
        ST status threshold. Default is 1.
    tradestatus : bool
        Whether to filter by tradable status. Default is True.
    portfolio_type : Optional[str]
        The portfolio type.

    Returns
    -------
    pd.Series
        The daily IC values.
    ---------------------------------------------------------------------------
    计算因子的信息系数 (IC).

    参数
    ----
    df_obj : pd.DataFrame
        因子值.
    shift : int
        信号滞后行数, 与 f.port() 一致. 默认为 1.
    fillna : bool
        默认先按收益日历延续整行信号再滞后, 最后一次信号也延续至收益表末日.
        False 时先按原始信号行滞后再对齐. 两种方式都不填补行内缺失值.
    listing_limit : int
        最小上市时长. 默认为 126.
    drop_st : int
        ST 状态阈值. 默认为 1.
    tradestatus : bool
        是否按交易状态过滤. 默认为 True.
    portfolio_type : Optional[str]
        投资组合类型.

    返回
    ----
    pd.Series
        每日 IC 值.
    ---------------------------------------------------------------------------
    """
    portfolio_type = df_obj.columns.name.split('_')[0] if portfolio_type is None else portfolio_type
    filter_df = filtered(listing_limit, drop_st, tradestatus, portfolio_type).reindex_like(df_obj).fillna(False)
    df_obj = df_obj[filter_df]
    ret = __instance__[portfolio_type](config.trade_keys.returns).sort_index()
    aligned = _align(df_obj, ret, shift, fillna, np.nan)
    return aligned.corrwith(ret, axis=1)

def ic_predict(
    Series: pd.Series,
    windows: Tuple[int, ...] = (5, 10, 15, 21, 42, 63),
    diff: Tuple[int, ...] = (1,),
    periods: int = 42
) -> pd.DataFrame:
    """
    ===========================================================================
    Predicts Information Coefficient (IC) using rolling regression on
    exponentially weighted moving averages and differences.

    Parameters
    ----------
    Series : pd.Series
        The input IC series.
    windows : Tuple[int, ...]
        Lookback windows for weighting. Default is (5, 10, 15, 21, 42, 63).
    diff : Tuple[int, ...]
        Difference orders for trend capture. Default is (1,).
    periods : int
        The rolling window size for the predictive regression. Default is 42.

    Returns
    -------
    pd.DataFrame
        DataFrame containing predicted IC ('p') and R-squared ('r').
    ---------------------------------------------------------------------------
    使用指数加权移动平均和差分的滚动回归来预测信息系数 (IC).

    参数
    ----
    Series : pd.Series
        输入的 IC 序列.
    windows : Tuple[int, ...]
        加权的回看窗口. 默认为 (5, 10, 15, 21, 42, 63).
    diff : Tuple[int, ...]
        用于捕获趋势的差分阶数. 默认为 (1,).
    periods : int
        预测回归的滚动窗口大小. 默认为 42.

    返回
    ----
    pd.DataFrame
        包含预测 IC ('p') 和 R 方值 ('r') 的 DataFrame.
    ---------------------------------------------------------------------------
    """
    val = {w:pd.tools.array_roll(Series.values.astype('float32')[:, np.newaxis], w) for w in windows}
    val = {i.__str__(): np.einsum('w, twk -> t', pd.tools.halflife(i, i//4), j) for i,j in val.items()}
    for d in diff:
        x = Series.diff(d)
        temp_val = {w:pd.tools.array_roll(x.values.astype('float32')[:, np.newaxis], w) for w in windows}
        temp_val = {f"{i}_{d}": np.einsum('w, twk -> t', pd.tools.halflife(int(i), int(i)//4), j) for i,j in temp_val.items()}
        val = val | temp_val
    val = np.array([np.pad(i, (Series.shape[0]-i.shape[0], 0), mode='constant', constant_values=np.nan) for i in val.values()]).T
    val = np.insert(val, 0, np.ones_like(Series.values), axis=1)
    val = np.insert(val, 0, Series.shift(-1).values.astype('float32'), axis=1)
    val = pd.tools.array_roll(val, periods)
    from quanta.libs._pandas.stats.core import _lstsq
    x = _lstsq(val)[0]
    resid = val[:, :, 0] - np.einsum('tk, twk -> tw', x, val[:, :, 1:])
    r = 1 - resid.var(axis=1) / val[:, :, 0].var(axis=1)
    y_pred =  (x[:-1, :] * val[1:, -1, 1:]).sum(axis=1)
    df = pd.DataFrame(np.array([y_pred, r[:-1]]), columns = Series.index[-y_pred.shape[0]:], index=['p', 'r']).T
    return df

@_filter_defaults('flow.ir')
def ir(
    df_obj: Union[pd.DataFrame, pd.Series],
    periods: int = 126,
    listing_limit: int = 126,
    drop_st: Optional[int] = 1,
    tradestatus: bool = True,
    portfolio_type: Optional[str] = None
) -> pd.Series:
    """
    ===========================================================================
    Calculates Information Ratio (IR) based on IC values.

    Parameters
    ----------
    df_obj : Union[pd.DataFrame, pd.Series]
        Either factor values (DataFrame) or pre-calculated IC (Series).
    periods : int
        The rolling window size. Default is 126.
    listing_limit : int
        Listing filter limit. Default is 126.
    drop_st : int
        ST filter threshold. Default is 1.
    tradestatus : bool
        Tradability filter indicator. Default is True.
    portfolio_type : Optional[str]
        The portfolio type.

    Returns
    -------
    pd.Series
        The rolling IR values.
    ---------------------------------------------------------------------------
    基于 IC 值计算信息比率 (IR).

    参数
    ----
    df_obj : Union[pd.DataFrame, pd.Series]
        因子值 (DataFrame) 或预先计算的 IC (Series).
    periods : int
        滚动窗口大小. 默认为 126.
    listing_limit : int
        上市过滤限制. 默认为 126.
    drop_st : int
        ST 过滤阈值. 默认为 1.
    tradestatus : bool
        可交易性过滤指示. 默认为 True.
    portfolio_type : Optional[str]
        投资组合类型.

    返回
    ----
    pd.Series
        滚动 IR 值.
    ---------------------------------------------------------------------------
    """
    if isinstance(df_obj, pd.DataFrame):
        df_obj = ic(df_obj, listing_limit=listing_limit, drop_st=drop_st,
                    tradestatus=tradestatus, portfolio_type=portfolio_type)
    x = df_obj.rolling(periods, min_periods=periods // 4)
    ir_val = x.mean() / x.std()
    return ir_val

def corr(
    df_obj: pd.DataFrame,
    other_obj: Optional[pd.DataFrame] = None
) -> pd.Series:
    """
    ===========================================================================
    Calculates cross-sectional correlation between factors or with a shift.

    Parameters
    ----------
    df_obj : pd.DataFrame
        The primary factor DataFrame.
    other_obj : Optional[pd.DataFrame]
        The factor to correlate with. If None, uses df_obj.shift().

    Returns
    -------
    pd.Series
        Descriptive statistics of the cross-sectional correlation.
    ---------------------------------------------------------------------------
    计算因子之间或带有平移的横截面相关性.

    参数
    ----
    df_obj : pd.DataFrame
        主因子 DataFrame.
    other_obj : Optional[pd.DataFrame]
        要与之关联的因子. 如果为 None, 则使用 df_obj.shift().

    返回
    ----
    pd.Series
        横截面相关性的描述性统计.
    ---------------------------------------------------------------------------
    """
    if other_obj is None:
        return df_obj.corrwith(df_obj.shift(), axis=1).describe()
    else:
        return df_obj.corrwith(other_obj, axis=1).describe()

class test:
    """
    ===========================================================================
    High-level backtesting engine for rapid strategy validation.

    This class provides a streamlined interface for calculating theoretical
    and real-world portfolio returns, considering trade constraints like
    price limits and costs. The shift, cost, and limit defaults are read from
    pd.f.options at construction, and explicit arguments take precedence.
    ---------------------------------------------------------------------------
    用于快速策略验证的高级回测引擎.

    此类提供了一个简化的接口, 用于计算理论和现实世界的投资组合收益率, 同时考虑
    价格限制和成本等交易约束. shift, cost 和 limit 的默认值在创建实例时从
    pd.f.options 读取, 显式传入的参数优先.
    ---------------------------------------------------------------------------
    """
    trade_price = config.trade_keys.avgprice_adj
    settle_price = config.trade_keys.close_adj
    compare_price = config.trade_keys.avgprice
    high = config.trade_keys.high_limit
    low = config.trade_keys.low_limit

    @defaults('flow.test')
    def __init__(
        self,
        df: pd.DataFrame,
        shift: int = 1,
        *,
        cost: float = 0.00075,
        limit: float = 0.01
    ) -> None:
        """Shift and normalize positive targets | 将目标权重移期, 仅保留正值并逐行归一化"""
        self.cost = cost
        self.limit = limit
        df = df.astype('float').shift(shift)
        df = df[df > 0].dropna(how='all', axis=1).dropna(how='all', axis=0)
        df = df.div(df.sum(axis=1), axis=0)
        self._internal_data = df.fillna(0)

    @lru_cache(maxsize=1)
    def _low_limit(self, limit: float) -> pd.DataFrame:
        """Checks for instruments hitting the low limit | 检查触及跌停板的标的"""
        x = 1 - self._internal_data.f.info(self.low) / self._internal_data.f.info(self.compare_price) < limit
        return x

    @property
    def low_limit(self) -> pd.DataFrame:
        """Returns low limit indicator DataFrame | 返回跌停指示 DataFrame"""
        return self._low_limit(self.limit)

    @lru_cache(maxsize=1)
    def _high_limit(self, limit: float) -> pd.DataFrame:
        """Checks for instruments hitting the high limit | 检查触及涨停板的标的"""
        x = self._internal_data.f.info(self.high) / self._internal_data.f.info(self.compare_price) - 1 < limit
        return x

    @property
    def high_limit(self) -> pd.DataFrame:
        """Returns high limit indicator DataFrame | 返回涨停指示 DataFrame"""
        return self._high_limit(self.limit)

    @property
    @lru_cache(maxsize=1)
    def entrade(self) -> pd.DataFrame:
        """
        =======================================================================
        Keep the previous actual weight for blocked buys or sales. Only
        spare cash is redistributed. Blocked sales can leave cash negative.

        Returns
        -------
        pd.DataFrame
            The actual tradable position weights.
        -----------------------------------------------------------------------
        涨停无法增持或跌停无法减持时沿用上期实际权重. 仅分配闲置现金,
        跌停未能卖出时允许现金为负.

        返回
        ----
        pd.DataFrame
            实际可交易的持仓权重.
        -----------------------------------------------------------------------
        """
        return self._entrade(rebalance=True)

    def _entrade(self, rebalance: bool) -> pd.DataFrame:
        """Carry actual weights forward | 按上期实际权重处理单边涨跌停限制."""
        df = self._internal_data
        high = self.high_limit.values
        low = self.low_limit.values
        weights = df.to_numpy(copy=True)
        prev = np.zeros(df.shape[1])
        for i, row in enumerate(weights):
            locked = (high[i] & (row > prev)) | (low[i] & (row < prev))
            row[locked] = prev[locked]
            # Redistribute only surplus cash and recheck upper limits.
            # 跌停卖不出时允许负现金, 不按比例缩减已有持仓和其他目标.
            # 只分配闲置资金; 放大后若再次触及涨停买入上限, 锁定后重算.
            if rebalance and row.sum() < 1 - 1e-13:
                free = (row > 0) & ~locked
                while free.any():
                    scale = (1 - row[~free].sum()) / row[free].sum()
                    capped = free & high[i] & (row * scale > prev)
                    if not capped.any():
                        row[free] *= scale
                        break
                    row[capped] = prev[capped]
                    free[capped] = False
            prev = row
        return pd.DataFrame(weights, index=df.index, columns=df.columns)

    @property
    @lru_cache(maxsize=1)
    def trade_difference(self) -> pd.DataFrame:
        """Target weights minus actual weights | 目标权重减实际权重, 仅保留非零差额"""
        x = self._internal_data - self.entrade
        x = x[x != 0].dropna(how='all', axis=1).dropna(how='all', axis=0)
        return x

    @property
    @lru_cache(maxsize=1)
    def unbuy(self) -> pd.DataFrame:
        """Returns assets that couldn't be bought due to limits | 返回因限制而无法买入的资产"""
        x = self.trade_difference
        x = x[x > 0].dropna(how='all', axis=1).dropna(how='all', axis=0)
        return x

    @property
    @lru_cache(maxsize=1)
    def unsell(self) -> pd.DataFrame:
        """Returns assets that couldn't be sold due to limits | 返回因限制而无法卖出的资产"""
        x = self.trade_difference
        x = x[x < 0].dropna(how='all', axis=1).dropna(how='all', axis=0)
        return x

    def action_returns(self, df: pd.DataFrame) -> Any:
        """Calculates returns specifically for buy and sell actions | 专门计算买入和卖出行为的收益率"""
        prev = df.shift(1, fill_value=0.0)
        buy_actions = (prev == 0) & (df > 0)
        sell_actions = (prev > 0) & (df == 0)
        settle = df.f.info(self.settle_price)
        trade = df.f.info(self.trade_price)
        buy_ret = (settle / trade - 1).where(buy_actions)
        sell_ret = (trade / settle.shift() - 1).where(sell_actions)
        return type('returns', (), {'buy':buy_ret, 'sell':sell_ret})

    def real_returns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculates actual returns for a given position DataFrame | 计算给定持仓 DataFrame 的实际收益率"""
        action_returns = self.action_returns(df)
        real_returns = action_returns.buy.fillna(df.f.info(config.trade_keys.returns))
        real_returns = real_returns[df > 0].fillna(action_returns.sell)
        return real_returns

    def summary(self, rebalance: bool = True) -> Any:
        """
        =======================================================================
        Generates a comprehensive summary of backtest performance.

        Parameters
        ----------
        rebalance : bool
            Redistribute surplus cash without changing locked positions. Default is True.

        Returns
        -------
        Any
            A structured object containing returns, turnover, and order details.
        -----------------------------------------------------------------------
        生成回测绩效的综合摘要.

        参数
        ----
        rebalance : bool
            是否将剩余现金分配给可增持的目标, 不缩减跌停未卖出的持仓. 默认为 True.

        返回
        ----
        Any
            包含收益率, 换手率和订单详情的结构化对象.
        -----------------------------------------------------------------------
        """
        thoery_returns = (self._internal_data * self._internal_data.f.info(config.trade_keys.returns)).sum(axis=1)
        thoery_turnover = self._internal_data.diff().fillna(self._internal_data).abs().sum(axis=1)
        thoery_cost = thoery_turnover * self.cost

        entrade = self.entrade if rebalance else self._entrade(rebalance=False)
        difference = self._internal_data - entrade
        difference = difference[difference != 0].dropna(how='all', axis=1).dropna(how='all', axis=0)
        # Weight full exits by the previous holding. | 清仓日按上期权重计入前收到成交均价的收益.
        prev = entrade.shift(1).fillna(0.0)
        exited = (entrade <= 0) & (prev > 0)
        real_matrix = self.real_returns(entrade)
        real_detail = (entrade * real_matrix).fillna(0.0)
        real_detail = real_detail.where(~exited, (prev * real_matrix).fillna(0.0))
        real_returns = real_detail.sum(axis=1)
        real_turnover = entrade.diff().fillna(entrade).abs().sum(axis=1)
        real_cost = real_turnover * self.cost

        dic = {
            'returns':{
                'thoery': {
                    'pure': thoery_returns,
                    'cost':thoery_cost,
                    'final': thoery_returns - thoery_cost
                },
                'real': {
                    'pure': real_returns,
                    'cost': real_cost,
                    'final': real_returns - real_cost,
                    'detail': real_matrix
                },
                'action': self.action_returns(entrade)
            },
            'turnover':{
                'thoery': thoery_turnover,
                'real': real_turnover
            },
            'order':{
                'thoery': self._internal_data,
                'real': entrade,
                'difference': difference,
                'unbuy': difference[difference > 0].dropna(how='all', axis=1).dropna(how='all', axis=0),
                'unsell': difference[difference < 0].dropna(how='all', axis=1).dropna(how='all', axis=0)
            }
        }
        return dict_to_dataclass(dic)

def concept(
    df_obj: pd.DataFrame,
    label: str,
    label_df: Optional[pd.DataFrame] = None,
    expand: bool = True,
    how: str = 'sum',
    w: Optional[pd.DataFrame] = None,
    portfolio_type: Optional[str] = None
) -> pd.DataFrame:
    """
    ===========================================================================
    Aggregates factor values by industry or concept labels, optionally
    weighted, and expands back to the original stock universe.

    Parameters
    ----------
    df_obj : pd.DataFrame
        The input factor DataFrame.
    label : str
        The industry or concept label column key.
    label_df : Optional[pd.DataFrame]
        Pre-computed label DataFrame. If None, fetched internally.
    expand : bool
        Whether to expand aggregated values back to stock level.
        Default is True.
    how : str
        Aggregation method (e.g., 'sum', 'mean'). Default is 'sum'.
    w : Optional[pd.DataFrame]
        Optional weights for weighted aggregation.
    portfolio_type : Optional[str]
        The portfolio type. Default is 'astock'.

    Returns
    -------
    pd.DataFrame
        Aggregated factor values by label.
    ---------------------------------------------------------------------------
    按行业或概念标签聚合因子值, 可选择加权, 并可展开回原始股票域.

    参数
    ----
    df_obj : pd.DataFrame
        输入的因子 DataFrame.
    label : str
        行业或概念标签列键.
    label_df : Optional[pd.DataFrame]
        预计算的标签 DataFrame. 如果为 None, 则内部获取.
    expand : bool
        是否将聚合值展开回股票层面. 默认为 True.
    how : str
        聚合方法 (例如 'sum', 'mean'). 默认为 'sum'.
    w : Optional[pd.DataFrame]
        可选权重, 用于加权聚合.
    portfolio_type : Optional[str]
        投资组合类型. 默认为 'astock'.

    返回
    ----
    pd.DataFrame
        按标签聚合后的因子值.
    ---------------------------------------------------------------------------
    """
    x = df_obj.f.label(label, label_df, portfolio_type)
    if w is not None:
        w = w.f.label(label, label_df, portfolio_type)
        numerator = (x * w).T.groupby(level=0).agg(how)
        x = (numerator / w.T.groupby(level=0).agg(how)).T
    else:
        x = x.T.groupby(level=0).agg(how).T
    if expand:
        x = x.f.expand()
        x = x.T.groupby(level=1).mean().T
    return x

def expose(
    df_obj: pd.DataFrame,
    standard: bool = True,
    **kwargs: pd.DataFrame
) -> Any:
    """
    ===========================================================================
    Estimate a factor's exposure to supplied risk factors using cross-
    sectional neutralization, or Barra factors when none are supplied.

    Parameters
    ----------
    df_obj : pd.DataFrame
        Factor values whose exposures are to be estimated.
    standard : bool
        Whether to standardize the input and risk factors by row. Default
        is True.
    **kwargs : pd.DataFrame
        Named risk factor matrices; if omitted, use default Barra factors.

    Returns
    -------
    Any
        Neutralization result containing exposure coefficients in params.
    ---------------------------------------------------------------------------
    通过截面中性化估计因子对指定风险因子的暴露; 未指定时使用默认 Barra 因子.

    参数
    ----
    df_obj : pd.DataFrame
        待估计暴露的因子值.
    standard : bool
        是否按行标准化输入及风险因子. 默认为 True.
    **kwargs : pd.DataFrame
        命名的风险因子矩阵; 未提供时使用默认 Barra 因子.

    返回
    ----
    Any
        中性化结果, 其中 params 包含暴露系数.
    ---------------------------------------------------------------------------
    """
    if len(kwargs) == 0:
        from quanta.faclib import barra
        kwargs = {
        "size": barra.us4.size(),
        "bm": barra.us4.bm(),
        "non": barra.cn6.non_size(),
        "beta": barra.us4.beta(),
        "volatility": barra.us4.resid_volatility(),
        "momentum": barra.us4.momentum(),
        "liquidity": barra.us4.liquidity(),
        "earnings": barra.us4.earnings(),
        "growth": barra.us4.growth(),
        "leverage": barra.us4.leverage()
        }
    if standard:
        kwargs = {i:j.stats.standard(axis=1) for i,j in kwargs.items()}
        df_obj = df_obj.stats.standard(axis=1)
    x = df_obj.stats.neutral(**kwargs)
    return x

def at(
    df_obj: pd.DataFrame,
    start: Optional[int] = None,
    end: Optional[int] = None,
    head: int = 1
) -> pd.DataFrame:
    """
    ===========================================================================
    Selects rows by position within each date group, optionally splitting the
    day into morning and afternoon sessions.

    Parameters
    ----------
    df_obj : pd.DataFrame
        The input DataFrame indexed by datetime.
    start : int, optional
        The start position (inclusive) within each group. Default is None.
    end : int, optional
        The end position (exclusive) within each group. Default is None.
    head : int
        If 1, groups by calendar date only; otherwise groups by date and
        trading session (AM/PM). Default is 1.

    Returns
    -------
    pd.DataFrame
        The selected rows from each group.
    ---------------------------------------------------------------------------
    按位置在每个日期分组内选取行, 可选按上午/下午时段进行日内分组.

    参数
    ----
    df_obj : pd.DataFrame
        以日期时间为索引的输入 DataFrame.
    start : int, optional
        每个分组内的起始位置 (含). 默认为 None.
    end : int, optional
        每个分组内的结束位置 (不含). 默认为 None.
    head : int
        如果为 1, 仅按自然日分组; 否则按日期和交易时段 (上午/下午) 分组.
        默认为 1.

    返回
    ----
    pd.DataFrame
        从每个分组中选取的行.
    ---------------------------------------------------------------------------
    """
    if head == 1:
        x = df_obj.groupby(df_obj.index.date).nth(slice(start, end))
    else:
        x = df_obj.groupby([df_obj.index.date, np.where(df_obj.index.hour <= 12, 'AM', 'PM')]).nth(slice(start, end))
    return x
