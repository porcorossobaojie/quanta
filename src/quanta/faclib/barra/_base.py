# -*- coding: utf-8 -*-
"""
Created on Fri Mar 13 13:31:33 2026

@author: Porco Rosso
"""
from functools import lru_cache
import numpy as np
import pandas as pd

from quanta.libs import _flow as flow
from quanta.faclib._base.main import main as meta

class main(meta):
    """Base class for Barra factor calculations. | Barra因子计算基类."""

    @classmethod
    def size(cls) -> pd.DataFrame:
        """Calculate the size factor (log market cap). | 计算市值因子 (对数市值)."""
        x = (flow.astock(cls.finance.val_mv) * 1e8).tools.log()
        return x

    @classmethod
    @lru_cache(maxsize=1)
    def bm(cls) -> pd.DataFrame:
        """Calculate the book-to-market factor, neutralized against size | 计算账面市值比因子, 并针对市值进行中性化处理"""
        x = flow.astock(cls.finance.pb) ** -1
        x = x.stats.neutral(fac=cls.size()).resid
        return x

    @classmethod
    @lru_cache(maxsize=1)
    def non_size(cls) -> pd.DataFrame:
        """Calculate the non-linear size factor (size^3 residual against size) | 计算非线性市值因子 (市值三次方对市值的残差)"""
        size = cls.size()
        residual = (size ** 3).stats.neutral(me=size, w=np.sqrt(size)).resid
        return residual.tools.log().stats.standard()

    @classmethod
    @lru_cache(maxsize=8)
    def _beta(
        cls,
        periods: int = 252,
        halflife: int = None,
        bench: str = 'full',
        portfolio_type: str = 'astock'
    ) -> pd.DataFrame:
        """
        =======================================================================
        Estimate rolling alpha, beta and unweighted residual RMS using a shared benchmark.

        Parameters
        ----------
        periods : int
            The lookback period.
        halflife : int, optional
            The halflife for decay.
        bench : str
            The benchmark name.
        portfolio_type : str
            The portfolio type.

        Returns
        -------
        pd.DataFrame
            A MultiIndex DataFrame containing alpha, beta, and resid.
        -----------------------------------------------------------------------
        共享基准收益率, 滚动计算 alpha, beta 和未加权残差均方根.

        参数
        ----
        periods : int
            回看窗口.
        halflife : int, 可选
            半衰期.
        bench : str
            基准名称.
        portfolio_type : str
            组合类型.

        返回
        ----
        pd.DataFrame
            包含 alpha, beta 和 resid 的多重索引数据框.
        -----------------------------------------------------------------------
        """
        halflife = periods // 4 if halflife is None else halflife
        ret = getattr(flow, portfolio_type)(cls.trade.returns).astype('float32').f.tradestatus()
        market = cls.bench(bench)
        w = pd.tools.halflife(periods, halflife).astype('float32')
        fit = ret.stats.neutral(beta=market, neu_axis=0, w=w, periods=periods)
        # Share the benchmark and reduce residuals without expanding the 3-D panel.
        # 市场收益率按日期共享, 直接统计窗口残差, 不展开三维矩阵.
        errors = fit.resid
        factors = {
            'alpha': fit.params.const,
            'beta': fit.params.beta,
            'resid': pd.DataFrame(errors.std(), index=errors.index, columns=errors.columns),
        }
        return pd.concat({
            name: values.f.tradestatus(periods=periods, min_periods=halflife)
            for name, values in factors.items()
        }, axis=1)

    @classmethod
    def beta(
        cls,
        periods: int = 252,
        halflife: int = None,
        bench: str = 'full',
        portfolio_type: str = 'astock'
    ) -> pd.DataFrame:
        """
        =======================================================================
        Extract the beta factor from beta-related metrics.

        Parameters
        ----------
        periods : int
            The lookback period.
        halflife : int, optional
            The halflife for decay.
        bench : str
            The benchmark name.
        portfolio_type : str
            The portfolio type.

        Returns
        -------
        pd.DataFrame
            The calculated beta factor.
        -----------------------------------------------------------------------
        从贝塔相关指标中提取贝塔因子.

        参数
        ----
        periods : int
            回看窗口.
        halflife : int, 可选
            半衰期.
        bench : str
            基准名称.
        portfolio_type : str
            组合类型.

        返回
        ----
        pd.DataFrame
            计算得到的贝塔因子.
        -----------------------------------------------------------------------
        """
        return cls._beta(periods=periods, halflife=halflife, bench=bench, portfolio_type=portfolio_type).beta

    @classmethod
    @lru_cache(maxsize=4)
    def hsigma(
        cls,
        periods: int = 252,
        halflife: int = None,
        bench: str = 'full',
        portfolio_type: str = 'astock'
    ) -> pd.DataFrame:
        """
        =======================================================================
        Calculate historical residual volatility (HSIGMA).

        Parameters
        ----------
        periods : int
            Lookback in trading days. Default is 252.
        halflife : int, optional
            Regression half-life. Defaults to periods // 4.
        bench : str
            Benchmark code. Default is 'full'.
        portfolio_type : str
            Asset type. Default is 'astock'.

        Returns
        -------
        pd.DataFrame
            Residual RMS neutralized against size and the default beta.
        -----------------------------------------------------------------------
        计算历史残差波动率 (HSIGMA).

        参数
        ----
        periods : int
            回看交易日数, 默认为 252.
        halflife : int, optional
            回归权重半衰期, 默认为 periods // 4.
        bench : str
            基准代码, 默认为 'full'.
        portfolio_type : str
            资产类型, 默认为 'astock'.

        返回
        ----
        pd.DataFrame
            对残差均方根剔除市值和默认参数下的 Beta 暴露后的结果.
        -----------------------------------------------------------------------
        """
        x = cls._beta(periods=periods, halflife=halflife, bench=bench, portfolio_type=portfolio_type).resid
        x = x.stats.neutral(me=cls.size(), beta=cls.beta()).resid
        return x

    @classmethod
    @lru_cache(maxsize=4)
    def dastd(
        cls,
        periods: int = 252,
        halflife: int = None,
        portfolio_type: str = 'astock'
    ) -> pd.DataFrame:
        """
        =======================================================================
        Calculate the rolling weighted mean of squared daily return
        deviations (DASTD). No square root is taken.

        Parameters
        ----------
        periods : int
            The lookback period.
        halflife : int, optional
            The half-life for both weighted means. Defaults to periods // 6.
        portfolio_type : str
            The portfolio type.

        Returns
        -------
        pd.DataFrame
            The calculated DASTD.
        -----------------------------------------------------------------------
        计算日收益率相对滚动加权均值的偏差平方, 再取滚动加权均值 (DASTD).
        结果未开平方.

        参数
        ----
        periods : int
            回看窗口.
        halflife : int, 可选
            两次加权平均的半衰期, 默认为 periods // 6.
        portfolio_type : str
            组合类型.

        返回
        ----
        pd.DataFrame
            计算得到的 DASTD.
        -----------------------------------------------------------------------
        """
        halflife = periods // 6 if halflife is None else halflife
        ret = getattr(flow, portfolio_type)(cls.trade.returns).f.tradestatus()
        w = pd.tools.halflife(periods, halflife)
        x = (ret - ret.gen.roll_weight(w)) ** 2
        x = x.gen.roll_weight(w)
        x = x[ret.notnull()]
        return x

    @classmethod
    @lru_cache(maxsize=4)
    def cmra(cls, periods: int = 252, portfolio_type: str = 'astock') -> pd.DataFrame:
        """Calculate Cumulative Range of Adjusted Returns (CMRA). | 计算累积相对收益范围."""
        ret = getattr(flow, portfolio_type)(cls.trade.returns).fillna(0)
        location = -(np.arange(0, periods, 21) + 1)
        x = ret.rolling(periods).sum().tools.log()
        df = x.rolling(periods).apply(lambda x: np.max(x[location], axis=0) - np.min(x[location], axis=0), raw=True)
        df = df.tools.log().f.tradestatus(periods=periods)
        return df

    @classmethod
    @lru_cache(maxsize=4)
    def _turnover(cls, periods: int, n: int = 1, portfolio_type: str = 'astock') -> pd.DataFrame:
        """
        =======================================================================
        Calculate turnover. This is an internal helper method.

        Parameters
        ----------
        periods : int
            The lookback period.
        n : int, optional
            A divisor for the sum of turnover. Defaults to 1.
        portfolio_type : str
            The portfolio type.

        Returns
        -------
        pd.DataFrame
            The calculated turnover.
        -----------------------------------------------------------------------
        计算换手率. 这是一个内部辅助方法.

        参数
        ----
        periods : int
            回看周期.
        n : int, 可选
            换手率总和的除数. 默认为 1.
        portfolio_type : str
            组合类型.

        返回
        ----
        pd.DataFrame
            计算得到的换手率.
        -----------------------------------------------------------------------
        """
        x = getattr(flow, portfolio_type)(cls.finance.turnover) / 100
        x = x.rolling(periods, min_periods=periods // 4).sum() / n
        x = x.tools.log()
        return x

    @classmethod
    def month_turnover(cls, periods: int = 21, portfolio_type: str = 'astock') -> pd.DataFrame:
        """Calculate monthly turnover. | 计算月度换手率."""
        x = cls._turnover(periods=periods, portfolio_type=portfolio_type)
        return x

    @classmethod
    def quarter_turnover(cls, periods: int = 63, portfolio_type: str = 'astock') -> pd.DataFrame:
        """Calculate quarterly turnover. | 计算季度换手率."""
        x = cls._turnover(periods=periods, n=3, portfolio_type=portfolio_type)
        return x

    @classmethod
    def annual_turnover(cls, periods: int = 252, portfolio_type: str = 'astock') -> pd.DataFrame:
        """Calculate annual turnover. | 计算年度换手率."""
        x = cls._turnover(periods=periods, n=12, portfolio_type=portfolio_type)
        return x

    @classmethod
    @lru_cache(maxsize=4)
    def annual_weight_turnover(cls, periods: int = 252, portfolio_type: str = 'astock') -> pd.DataFrame:
        """Calculate annual weighted turnover. | 计算年度加权换手率."""
        df = getattr(flow, portfolio_type)(cls.finance.turnover).f.tradestatus() / 100
        w = pd.tools.halflife(periods, halflife=periods // 4)
        x = df.gen.roll_weight(w)
        x = x[df.notnull()]
        return x

    @classmethod
    @lru_cache(maxsize=4)
    def short_term_reversal(cls, periods: int = 21, portfolio_type: str = 'astock') -> pd.DataFrame:
        """Calculate short-term reversal. | 计算短期反转."""
        w = pd.tools.halflife(periods, periods // 4)
        ret = getattr(flow, portfolio_type)(cls.trade.returns).f.tradestatus().tools.log(abs_adj=False)
        x = ret.gen.roll_weight(w)
        return x

    @classmethod
    @lru_cache(maxsize=4)
    def seasonal(
        cls,
        periods: int = 5,
        window: int = 252,
        future: int = 21,
        portfolio_type: str = 'astock'
    ) -> pd.DataFrame:
        """
        =======================================================================
        Calculate seasonal factor.

        Parameters
        ----------
        periods : int, optional
            Number of seasonal periods. Defaults to 5.
        window : int, optional
            Trading days between seasonal observations. Default is 252.
        future : int, optional
            Length of each historical return window. Default is 21.
        portfolio_type : str
            The portfolio type.

        Returns
        -------
        pd.DataFrame
            The calculated seasonal factor.
        -----------------------------------------------------------------------
        计算季节性因子.

        参数
        ----
        periods : int, 可选
            季节性周期数. 默认为 5.
        window : int, 可选
            相邻季节性观测之间的交易日数, 默认为 252.
        future : int, 可选
            每个历史同期收益窗口的长度, 默认为 21.
        portfolio_type : str
            组合类型.

        返回
        ----
        pd.DataFrame
            计算得到的季节性因子.
        -----------------------------------------------------------------------
        """
        ret = getattr(flow, portfolio_type)(cls.trade.returns).f.tradestatus()
        ret = ret.rolling(future).mean().shift(window - future + 1)
        df = {i: ret.shift(i * window) for i in range(periods)}
        df = pd.concat(df, axis=1).T.groupby(level=1).mean().T.reindex_like(ret).f.tradestatus()
        return df

    @classmethod
    @lru_cache(maxsize=4)
    def industry_momentum(
        cls,
        periods: int = 126,
        industry_code: str = 'swl1_name',
        mv_rebalance: bool = True
    ) -> pd.DataFrame:
        """
        =======================================================================
        Calculate industry momentum factor.

        Parameters
        ----------
        periods : int, optional
            The lookback period. Defaults to 126.
        industry_code : str, optional
            The industry classification code. Defaults to 'swl1_name'.
        mv_rebalance : bool, optional
            Divide by the industry sum of square-root float caps.
            The denominator includes the stock itself. Default is True.

        Returns
        -------
        pd.DataFrame
            The calculated industry momentum factor.
        -----------------------------------------------------------------------
        计算行业动量因子.

        参数
        ----
        periods : int, 可选
            回看周期. 默认为 126.
        industry_code : str, 可选
            行业分类代码. 默认为 'swl1_name'.
        mv_rebalance : bool, 可选
            是否除以行业内各股流通市值平方根之和. 分母包含个股自身, 默认为 True.

        返回
        ----
        pd.DataFrame
            计算得到的行业动量因子.
        -----------------------------------------------------------------------
        """
        w = pd.tools.halflife(periods, periods // 6)
        mv = flow.astock(cls.finance.cur_mv) ** 0.5 * 1e4
        ret = flow.astock(cls.trade.returns).f.tradestatus()
        x = ret.gen.roll_weight(w)
        x = x * mv
        mv = mv.f.label(industry_code).T.groupby(level=industry_code).sum(min_count=1).T.f.expand()
        mv = mv.T.groupby(level=cls.trade.astock_code).sum(min_count=1).T
        i_mom = x.f.label(industry_code)
        i_mom = i_mom.T.groupby(level=industry_code).sum(min_count=1).T.f.expand()
        i_mom = i_mom.T.groupby(level=cls.trade.astock_code).sum(min_count=1).T
        mom = (i_mom - x)
        if mv_rebalance:
            mom = mom / mv
        return mom

    @classmethod
    @lru_cache(maxsize=4)
    def relative_strength(cls, periods: int = 252, shift: int = 11) -> pd.DataFrame:
        """
        =======================================================================
        Calculate relative strength.

        Parameters
        ----------
        periods : int
            Weighted lookback in trading days. Default is 252.
        shift : int
            Moving average length. Default is 11.

        Returns
        -------
        pd.DataFrame
            Smoothed values lagged by shift rows.
        -----------------------------------------------------------------------
        计算相对强度.

        参数
        ----
        periods : int
            加权回看交易日数, 默认为 252.
        shift : int
            移动平均窗口长度, 默认为 11.

        返回
        ----
        pd.DataFrame
            平滑后滞后 shift 行的因子值.
        -----------------------------------------------------------------------
        """
        w = pd.tools.halflife(periods, periods // 2)
        ret = flow.astock(cls.trade.returns).f.tradestatus()
        x = ret.gen.roll_weight(w)
        x = x.rolling(shift).mean().shift(shift)
        return x

    @classmethod
    def historical_alpha(
        cls,
        periods: int = 252,
        halflife: int = None,
        bench: str = 'full',
        portfolio_type: str = 'astock'
    ) -> pd.DataFrame:
        """
        =======================================================================
        Extract the alpha factor from beta-related metrics.

        Parameters
        ----------
        periods : int
            The lookback period.
        halflife : int, optional
            The halflife for decay.
        bench : str
            The benchmark name.
        portfolio_type : str
            The portfolio type.

        Returns
        -------
        pd.DataFrame
            The calculated alpha factor.
        -----------------------------------------------------------------------
        从贝塔相关指标中提取阿尔法因子.

        参数
        ----
        periods : int
            回看窗口.
        halflife : int, 可选
            半衰期.
        bench : str
            基准名称.
        portfolio_type : str
            组合类型.

        返回
        ----
        pd.DataFrame
            计算得到的阿尔法因子.
        -----------------------------------------------------------------------
        """
        return cls._beta(periods=periods, halflife=halflife, bench=bench, portfolio_type=portfolio_type).alpha

    @classmethod
    @lru_cache(maxsize=1)
    def market_leverage(cls) -> pd.DataFrame:
        """Calculate (market cap + long-term liabilities) / long-term liabilities | 计算 (总市值 + 非流动负债) / 非流动负债"""
        mv = flow.astock(cls.finance.val_mv) * 1e8
        long_liab = flow.astock.finance(cls.finance.long_liab, shift=4, periods=1).lag(0)
        x = (mv + long_liab) / long_liab
        return x

    @classmethod
    @lru_cache(maxsize=1)
    def book_leverage(cls) -> pd.DataFrame:
        """Calculate book leverage using val_mv and long-term liabilities | 用 val_mv 和非流动负债计算账面杠杆"""
        mv = flow.astock(cls.finance.val_mv) * 1e8
        long_liab = flow.astock.finance(cls.finance.long_liab, shift=4, periods=1).lag(0)
        pb = flow.astock(cls.finance.val_mv)
        x = pb ** -1 + (long_liab / mv)
        return x

    @classmethod
    @lru_cache(maxsize=1)
    def debt_to_asset_ratio(cls) -> pd.DataFrame:
        """Calculate debt to asset ratio. | 计算资产负债率."""
        liab = flow.astock.finance(cls.finance.total_liab, periods=1, shift=4).lag(0)
        asset = flow.astock.finance(cls.finance.total_assets, periods=1, shift=4).lag(0)
        x = liab / asset
        return x

    @classmethod
    @lru_cache(maxsize=4)
    def _variation(
        cls,
        key: str,
        periods: int,
        quarter_adj: int = None
    ) -> pd.DataFrame:
        """
        =======================================================================
        Calculate the variation of a given financial key. This is an internal
        helper method.

        Parameters
        ----------
        key : str
            The financial key to calculate variation for.
        periods : int
            The lookback period.
        quarter_adj : int or None
            Quarter adjustment.

        Returns
        -------
        pd.DataFrame
            The calculated variation.
        -----------------------------------------------------------------------
        计算给定财务指标的变异. 这是一个内部辅助方法.

        参数
        ----
        key : str
            要计算变异的财务指标.
        periods : int
            回看周期.
        quarter_adj : int 或 None
            季度调整.

        返回
        ----
        pd.DataFrame
            计算得到的变异.
        -----------------------------------------------------------------------
        """
        # Normalize before computing the sample deviation. Preserve zero-mean handling.
        # 先按当日窗口均值归一化, 再计算样本标准差. 沿用均值为零时置空的口径.
        window = flow.astock.finance(key, shift=4, periods=periods, quarter_adj=quarter_adj)
        return window.variation(periods)

    @classmethod
    def variation_in_sales(cls, periods: int = 20) -> pd.DataFrame:
        """Calculate variation in sales. | 计算销售额变异."""
        df = cls._variation(cls.finance.oper_rev, periods, 3)
        return df

    @classmethod
    def variation_in_earnings(cls, periods: int = 20) -> pd.DataFrame:
        """Calculate variation to earnings. | 计算收益变异."""
        df = cls._variation(cls.finance.net_profit, periods, 3)
        return df

    @classmethod
    def variation_in_cashflow(cls, periods: int = 20) -> pd.DataFrame:
        """Calculate variation to cash flow. | 计算现金流变异."""
        df = cls._variation(cls.finance.net_cashflow, periods, 3)
        return df

    @classmethod
    @lru_cache(maxsize=1)
    def accr_balancesheet(cls) -> pd.DataFrame:
        """Calculate accruals from balance sheet. | 计算资产负债表应计项目."""
        da = pd.concat(
            {i: flow.astock.finance(i, periods=1, shift=8).lag(0) for i in
             [cls.finance.deprec, cls.finance.inv_depre, cls.finance.inta_amort, cls.finance.long_amort]
             },
            axis=1
        )
        da = da.T.groupby(level=cls.trade.astock_code).sum(min_count=1).T.fillna(0).f.tradestatus()
        ta = flow.astock.finance(cls.finance.total_assets, periods=2, shift=4)
        tc = flow.astock.finance(cls.finance.cash_and_equity, periods=2, shift=4)
        # Compare exact adjacent quarters, not adjacent trading days.
        # 在财务窗口上取相邻自然季度之差, 中间缺季不向前寻找非空值.
        x = ta.diff(1) - tc.diff(1)
        x = (x - da) / ta.lag(0)
        return x

    @classmethod
    @lru_cache(maxsize=1)
    def accr_cashflow(cls) -> pd.DataFrame:
        """Calculate accruals from cash flow | 计算现金流量表应计项目"""
        da = pd.concat(
            {i: flow.astock.finance(i, periods=1, shift=8).lag(0) for i in
                 [cls.finance.deprec, cls.finance.inv_depre, cls.finance.inta_amort, cls.finance.long_amort]
            },
            axis=1
        )
        da = da.T.groupby(level=cls.trade.astock_code).sum(min_count=1).T.fillna(0).f.tradestatus()
        ni = flow.astock.finance(cls.finance.net_profit, shift=4, periods=1, quarter_adj=3).lag(0)
        cfo = flow.astock.finance(cls.finance.oper_cash, shift=4, periods=1, quarter_adj=3).lag(0)
        cfi = flow.astock.finance(cls.finance.inv_cash, shift=4, periods=1, quarter_adj=3).lag(0)
        ta = flow.astock.finance(cls.finance.total_assets, periods=1, shift=4).lag(0)
        x = ni - (cfo + cfi) + da
        x = x / ta
        return x

    @classmethod
    def _ttm_sum(cls, key: str) -> pd.DataFrame:
        """
        =======================================================================
        Sum the last four calendar quarters.

        Parameters
        ----------
        key : str
            Financial field converted to quarterly values.

        Returns
        -------
        pd.DataFrame
            Missing sums are set to zero only in this factor helper.
        -----------------------------------------------------------------------
        汇总最近四个自然季度的数据.

        参数
        ----
        key : str
            需转换为单季值的财务字段名.

        返回
        ----
        pd.DataFrame
            仅在本因子方法中将缺失的求和结果填为零.
        -----------------------------------------------------------------------
        """
        window = flow.astock.finance(key, shift=4, periods=4, quarter_adj=3)
        return window.sum(4).fillna(0.0)

    @classmethod
    @lru_cache(maxsize=1)
    def asset_turnover(cls) -> pd.DataFrame:
        """Calculate asset turnover. | 计算总资产周转率."""
        sales = cls._ttm_sum(cls.finance.oper_rev)
        assets = flow.astock.finance(cls.finance.total_assets, shift=4, periods=1).lag(0)
        df = sales / assets
        return df

    @classmethod
    @lru_cache(maxsize=1)
    def gross_profit(cls) -> pd.DataFrame:
        """Scale trailing revenue less total operating cost by total assets | 近四季营业收入减营业总成本后除以总资产"""
        sales = cls._ttm_sum(cls.finance.oper_rev)
        cost = cls._ttm_sum(cls.finance.oper_cost)
        assets = flow.astock.finance(cls.finance.total_assets, shift=4, periods=1).lag(0)
        df = (sales - cost) / assets
        return df

    @classmethod
    def gross_profit_margin(cls) -> pd.DataFrame:
        """Calculate gross profit margin. | 计算毛利率."""
        df = flow.astock(cls.finance.gross_profit)
        return df

    @classmethod
    def roa(cls) -> pd.DataFrame:
        """Calculate ROA. | 计算总资产收益率."""
        df = flow.astock(cls.finance.roa)
        return df

    @classmethod
    def _growth_slope(cls, key: str, periods: int, *, quarter_adj=False, absolute_mean=False) -> pd.DataFrame:
        """
        =======================================================================
        Fit a normalized slope once per financial snapshot or expiry interval.

        Parameters
        ----------
        key : str
            Financial field name.
        periods : int
            Number of calendar quarters, including gaps.
        quarter_adj : bool or int
            False keeps levels. Use 3 for quarterly flows.
        absolute_mean : bool
            Divide by the absolute mean instead of the signed mean.

        Returns
        -------
        pd.DataFrame
            Slopes retaining quarter gaps. At least five values are needed.
            The fit uses float32 after normalization and an L2 penalty of
            1e-7 on both the intercept and slope.
        -----------------------------------------------------------------------
        按财报快照及过期区间拟合归一化趋势斜率.

        参数
        ----
        key : str
            财务字段名.
        periods : int
            自然季度数, 缺季保留位置.
        quarter_adj : bool or int
            False 保留原值, 3 将年内累计值转为单季流量.
        absolute_mean : bool
            是否改用均值的绝对值作分母.

        返回
        ----
        pd.DataFrame
            保留缺季位置的斜率, 至少需要五个有效值. 归一化后转为 float32,
            截距与斜率均使用 1e-7 的 L2 惩罚.
        -----------------------------------------------------------------------
        """
        window = flow.astock.finance(key, shift=4, periods=periods, quarter_adj=quarter_adj)
        return window.slope(
            periods, normalize='abs_mean' if absolute_mean else 'mean',
            min_periods=5, l2=1e-7, dtype='float32',
        )

    @classmethod
    @lru_cache(maxsize=1)
    def asset_growth(cls, periods: int = 20) -> pd.DataFrame:
        """Calculate asset growth. | 计算总资产增长率."""
        return cls._growth_slope(cls.finance.total_assets, periods)

    @classmethod
    @lru_cache(maxsize=1)
    def invest_growth(cls, periods: int = 20) -> pd.DataFrame:
        """Calculate investment growth. | 计算投资增长率."""
        return cls._growth_slope(cls.finance.inv_cost, periods)

    @classmethod
    def ep(cls) -> pd.DataFrame:
        """Calculate EP. | 计算市盈率倒数."""
        df = flow.astock(cls.finance.pe) ** -1
        return df

    @classmethod
    def cp(cls) -> pd.DataFrame:
        """Calculate CP. | 计算市现率倒数."""
        df = flow.astock(cls.finance.pocf) ** -1
        return df

    @classmethod
    def ex_ep(cls) -> pd.DataFrame:
        """Scale expected profit by market capitalization | 计算预期利润与总市值之比"""
        df = flow.astock.finance(cls.finance.expert_profit, shift=2).lag(0).fillna(0).f.tradestatus()
        mv = flow.astock(cls.finance.val_mv) * 1e8
        df = df / mv
        return df

    @classmethod
    @lru_cache(maxsize=1)
    def enterprise(cls) -> pd.DataFrame:
        """Compute EBIT relative to enterprise value. | 计算息税前利润与企业价值之比."""
        profit = cls._ttm_sum(cls.finance.net_profit)
        finance_cost = cls._ttm_sum(cls.finance.interest_cost)
        tax = cls._ttm_sum(cls.finance.income_tax)
        ebit = profit + finance_cost + tax
        mv = flow.astock(cls.finance.val_mv)
        tc = flow.astock.finance(cls.finance.cash_and_equity, shift=4, periods=1).lag(0)
        tl = flow.astock.finance(cls.finance.total_liab, shift=4, periods=1).lag(0)
        ev = mv + tl - tc
        df = (ebit / ev).f.tradestatus()
        return df

    @classmethod
    @lru_cache(maxsize=1)
    def long_relative_strength(cls, periods: int = 252 * 4, shift: int = 11) -> pd.DataFrame:
        """
        =======================================================================
        Calculate long-term relative strength.

        Parameters
        ----------
        periods : int
            Weighted lookback in trading days. Default is 1008.
        shift : int
            Moving average length. Default is 11.

        Returns
        -------
        pd.DataFrame
            Smoothed values lagged by periods // 4 rows.
        -----------------------------------------------------------------------
        计算长期相对强度.

        参数
        ----
        periods : int
            加权回看交易日数, 默认为 1008.
        shift : int
            移动平均窗口长度, 默认为 11.

        返回
        ----
        pd.DataFrame
            平滑后滞后 periods // 4 行的因子值.
        -----------------------------------------------------------------------
        """
        w = pd.tools.halflife(periods, periods // 4)
        ret = flow.astock(cls.trade.returns).f.tradestatus()
        x = ret.gen.roll_weight(w)
        x = x.rolling(shift).mean().shift(periods // 4)
        return x

    @classmethod
    @lru_cache(maxsize=1)
    def long_historical_alpha(cls, periods: int = 252 * 4, shift: int = 11) -> pd.DataFrame:
        """
        =======================================================================
        Calculate long-term historical alpha.

        Parameters
        ----------
        periods : int
            Weighted lookback in trading days. Default is 1008.
        shift : int
            Moving average length. Default is 11.

        Returns
        -------
        pd.DataFrame
            Smoothed values lagged by periods // 4 rows.
        -----------------------------------------------------------------------
        计算长期历史 Alpha.

        参数
        ----
        periods : int
            加权回看交易日数, 默认为 1008.
        shift : int
            移动平均窗口长度, 默认为 11.

        返回
        ----
        pd.DataFrame
            平滑后滞后 periods // 4 行的因子值.
        -----------------------------------------------------------------------
        """
        df = cls.historical_alpha()
        w = pd.tools.halflife(periods, periods // 4)
        x = df.gen.roll_weight(w)
        x = x.rolling(shift).mean().shift(periods // 4)
        return x

    @classmethod
    @lru_cache(maxsize=1)
    def ep_growth(cls, periods: int = 252 * 4) -> pd.DataFrame:
        """
        =======================================================================
        Estimate the rolling time slope of profit_growth scaled by market cap.

        Parameters
        ----------
        periods : int
            Regression window in trading days. Default is 1008.

        Returns
        -------
        pd.DataFrame
            Slope after dividing the input by the 252-day mean market cap
            with at least 63 observations.
        -----------------------------------------------------------------------
        计算市值调整后的净利润增长指标的滚动时间斜率.

        参数
        ----
        periods : int
            回归窗口的交易日数, 默认为 1008.

        返回
        ----
        pd.DataFrame
            先除以 252 日平均市值 (至少 63 个观测), 再对时间回归得到的斜率.
        -----------------------------------------------------------------------
        """
        growth = flow.astock(cls.finance.profit_growth)
        mv = flow.astock(cls.finance.val_mv)
        mv = mv.rolling(252, min_periods=63).mean()
        df = growth / mv
        trend = pd.DataFrame(np.arange(df.shape[0]).repeat(df.shape[1]).reshape(df.shape[0], -1), index=df.index, columns=df.columns)
        params = df.stats.neutral(fac=trend, periods=periods, neu_axis=0, resid=False).params.fac
        return params

    @classmethod
    @lru_cache(maxsize=1)
    def op_growth(cls, periods: int = 252 * 4) -> pd.DataFrame:
        """
        =======================================================================
        Estimate the rolling time slope of oper_growth scaled by market cap.

        Parameters
        ----------
        periods : int
            Regression window in trading days. Default is 1008.

        Returns
        -------
        pd.DataFrame
            Slope after dividing the input by the 252-day mean market cap
            with at least 63 observations.
        -----------------------------------------------------------------------
        计算市值调整后的营业收入增长指标的滚动时间斜率.

        参数
        ----
        periods : int
            回归窗口的交易日数, 默认为 1008.

        返回
        ----
        pd.DataFrame
            先除以 252 日平均市值 (至少 63 个观测), 再对时间回归得到的斜率.
        -----------------------------------------------------------------------
        """
        growth = flow.astock(cls.finance.oper_growth)
        mv = flow.astock(cls.finance.val_mv)
        mv = mv.rolling(252, min_periods=252 // 4).mean()
        df = growth / mv
        trend = pd.DataFrame(np.arange(df.shape[0]).repeat(df.shape[1]).reshape(df.shape[0], -1), index=df.index, columns=df.columns)
        params = df.stats.neutral(fac=trend, periods=periods, neu_axis=0, resid=False).params.fac
        return params

    @classmethod
    def dp(cls) -> pd.DataFrame:
        """Read the trailing dividend yield | 读取近十二个月股息率"""
        df = flow.astock(cls.finance.dividend)
        return df
