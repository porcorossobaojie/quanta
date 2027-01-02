# -*- coding: utf-8 -*-
"""
Created on Mon Mar 16 17:23:15 2026

@author: Porco Rosso
"""

from functools import lru_cache
from typing import Optional, Union, List
import pandas as pd

from quanta.libs.utils._decorator import doc_inherit

from quanta.faclib.barra._base import main as meta
from quanta import flow

class main():
    """Implementation of the Barra USA4 factor model | Barra USA4 因子模型实现"""
    _model_name = 'us4'
    _base = meta
    finance = _base.finance
    trade = _base.trade

    @classmethod
    @doc_inherit(meta.bench)
    def bench(cls, code: str, weight: Optional[Union[str, pd.DataFrame]] = None) -> pd.Series:
        return cls._base.bench(code, weight)

    @classmethod
    @doc_inherit(meta.size)
    def size(cls) -> pd.DataFrame:
        return cls._base.size()

    @classmethod
    @doc_inherit(meta.non_size)
    def non_size(cls) -> pd.DataFrame:
        return cls._base.non_size()

    @classmethod
    @doc_inherit(meta.bm)
    def bm(cls) -> pd.DataFrame:
        return cls._base.bm()

    @classmethod
    @doc_inherit(meta.beta)
    def beta(
        cls,
        periods: int = 252,
        halflife: int = None,
        bench: str = 'full',
        portfolio_type: str = 'astock'
    ) -> pd.DataFrame:
        return cls._base.beta(periods=periods, halflife=halflife, bench=bench, portfolio_type=portfolio_type)

    @classmethod
    @lru_cache(maxsize=4)
    def momentum(
        cls,
        long_periods: int = 504,
        short_periods: int = 21,
        halflife: int = 126,
        bench: str = 'full',
        portfolio_type: str = 'astock'
    ) -> pd.DataFrame:
        """
        =======================================================================
        Calculate the lagged difference between weighted stock and
        benchmark log returns.

        Parameters
        ----------
        long_periods : int
            The long-term lookback period.
        short_periods : int
            The short-term gap period.
        halflife : int
            The halflife for exponential weighting.
        bench : str
            The benchmark for relative return calculation.
        portfolio_type : str
            The portfolio type.

        Returns
        -------
        pd.DataFrame
            The calculated momentum factor.
        -----------------------------------------------------------------------
        计算个股与基准加权对数收益率之差, 再按短期空窗期滞后.

        参数
        ----
        long_periods : int
            长期回看窗口.
        short_periods : int
            短期空窗期.
        halflife : int
            指数加权的半衰期.
        bench : str
            计算超额收益使用的基准.
        portfolio_type : str
            组合类型.

        返回
        ----
        pd.DataFrame
            计算得到的动量因子.
        -----------------------------------------------------------------------
        """
        ret = getattr(flow, portfolio_type)(cls.trade.returns).f.tradestatus().tools.log(abs_adj=False).astype('float32')
        bench = cls.bench(bench).tools.log().astype('float32')
        bench = pd.DataFrame(bench.values.repeat(ret.shape[1]).reshape(-1, ret.shape[1]), index=ret.index, columns=ret.columns).f.tradestatus()
        w = pd.tools.halflife(long_periods+short_periods, halflife)[short_periods:]

        ret_mom = ret.gen.roll_weight(w)
        bench_mom = bench.gen.roll_weight(w)
        x = (ret_mom - bench_mom).shift(short_periods)
        x = x.f.tradestatus(long_periods, halflife)
        return x

    @classmethod
    @lru_cache(maxsize=4)
    def resid_volatility(
        cls,
        periods: int = 252,
        portfolio_type: str = 'astock',
        **kwargs
    ) -> pd.DataFrame:
        """
        =======================================================================
        Combine three residual volatility descriptors.

        Parameters
        ----------
        periods : int
            Lookback in trading days. Default is 252.
        portfolio_type : str
            Asset type. Default is 'astock'.
        **kwargs : Any
            Additional arguments passed only to hsigma().

        Returns
        -------
        pd.DataFrame
            0.74 * DASTD + 0.16 * CMRA + 0.10 * HSIGMA.
        -----------------------------------------------------------------------
        合成残差波动率因子.

        参数
        ----
        periods : int
            回看交易日数, 默认为 252.
        portfolio_type : str
            资产类型, 默认为 'astock'.
        **kwargs : Any
            仅传给 hsigma() 的附加参数.

        返回
        ----
        pd.DataFrame
            按 0.74, 0.16, 0.10 加权合成 DASTD, CMRA 和 HSIGMA.
        -----------------------------------------------------------------------
        """
        x = (
            0.74 * cls._base.dastd(periods=periods, portfolio_type=portfolio_type) +
            0.16 * cls._base.cmra(periods=periods, portfolio_type=portfolio_type) +
            0.10 * cls._base.hsigma(periods=periods, portfolio_type=portfolio_type, **kwargs)
        )
        return x

    @classmethod
    @lru_cache(maxsize=4)
    def liquidity(cls) -> pd.DataFrame:
        """Average monthly, quarterly and annual turnover factors | 取月度, 季度和年度换手因子的均值"""
        x = pd.concat([cls._base.month_turnover(), cls._base.quarter_turnover(), cls._base.annual_turnover()], axis=1)
        x = x.T.groupby(level=0).mean().T
        return x

    @classmethod
    @lru_cache(maxsize=4)
    def earnings(cls) -> pd.DataFrame:
        """Combine CP, EP and expected EP | 加权合成市现率倒数, 市盈率倒数和预期盈利收益率"""
        cp = cls._base.cp()
        ep = cls._base.ep()
        exep = cls._base.ex_ep()
        x = cp * 0.21 + ep * 0.11 + exep * 0.68
        return x

    @classmethod
    @lru_cache(maxsize=4)
    def growth(cls, periods: int = 20) -> pd.DataFrame:
        """
        =======================================================================
        Combine normalized quarterly profit and revenue trends.

        Parameters
        ----------
        periods : int
            Calendar quarters to retain. Default is 20.

        Returns
        -------
        pd.DataFrame
            0.24 times the profit slope plus 0.47 times the revenue slope.
            The weights are not rescaled to sum to one.
        -----------------------------------------------------------------------
        合成单季净利润和营业收入的归一化趋势.

        参数
        ----
        periods : int
            保留的自然季度数, 默认为 20.

        返回
        ----
        pd.DataFrame
            净利润斜率乘以 0.24 加营业收入斜率乘以 0.47, 权重不再归一化.
        -----------------------------------------------------------------------
        """
        slope = cls._base._growth_slope
        net_profit = slope(cls.finance.net_profit, periods, quarter_adj=3, absolute_mean=True)
        oper_rev = slope(cls.finance.oper_rev, periods, quarter_adj=3, absolute_mean=True)
        return net_profit * 0.24 + oper_rev * 0.47

    @classmethod
    @lru_cache(maxsize=4)
    def leverage(cls) -> pd.DataFrame:
        """Calculate leverage factor | 计算杠杆因子"""
        mlev = cls._base.market_leverage()
        dtoa = cls._base.debt_to_asset_ratio()
        blev = cls._base.book_leverage()
        x = (
            mlev * 0.38 +
            dtoa * 0.35 +
            blev * 0.27
        )
        return x

    @classmethod
    def neutral(
        cls,
        df: pd.DataFrame,
        factors_name: List[str] = ['size', 'non_size', 'beta', 'bm', 'earnings', 'momentum']
    ) -> pd.DataFrame:
        """
        =======================================================================
        Neutralize a factor against the selected Barra exposures.

        Parameters
        ----------
        df : pd.DataFrame
            Factor values indexed by date, with one column per security.
        factors_name : List[str]
            Factor methods to call. Defaults to:
            size, non_size, beta, bm, earnings, momentum.

        Returns
        -------
        pd.DataFrame
            Cross-sectional regression residuals with l2=1e-7.
        -----------------------------------------------------------------------
        按指定的 Barra 风险因子对输入因子进行中性化.

        参数
        ----
        df : pd.DataFrame
            以日期为行, 证券代码为列的因子值.
        factors_name : List[str]
            参与回归的因子方法名, 默认为:
            size, non_size, beta, bm, earnings, momentum.

        返回
        ----
        pd.DataFrame
            截面回归残差, l2=1e-7.
        -----------------------------------------------------------------------
        """
        factors = {i:getattr(cls,i)() for i in factors_name}
        x = df.stats.neutral(**factors, l2=1e-7).resid
        return x
