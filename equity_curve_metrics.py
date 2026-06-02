import numpy as np
import pandas as pd
import polars as pl
import datetime
import math

def analyse_daily_pnl_data(df_original, pnl_col, date_col, trade_count_col='trade_count', confidence_level=0.95, latest_date=None):
    default_stats = {
            "average_trades_per_day": np.nan,
            "total_trading_days": np.nan,
            "total_trading_days_3_months": np.nan,
            "max_drawdown": np.nan,
            "max_drawdown_duration": np.nan,
            "max_daily_loss": np.nan,
            "max_daily_profit": np.nan,
            "profit_factor": np.nan,
            "average_pnl_per_trade_day": np.nan,
            "average_daily_pnl": np.nan,
            "annualised_pnl": np.nan,
            "std_daily_pnl": np.nan,
            "annualised_std": np.nan,
            "coefficient_of_variation": np.nan,
            "calmar_ratio": np.nan,
            "sharpe_dollar": np.nan,
            "total_pnl": np.nan,
            "total_abs_pnl": np.nan,
            "recovery_factor": np.nan,
            "average_win": np.nan,
            "average_loss": np.nan,
            "risk_reward_ratio": np.nan,
            "win_rate": np.nan,
            "breakeven_win_rate": np.nan,
            "pnl_skew": np.nan,
            "pnl_kurtosis": np.nan,
            "r_squared": np.nan,
            "gradient_normalized": np.nan,
            "auto_corr_lag_1": np.nan,
            "sortino_dollar": np.nan,
            "var": np.nan,
            "cvar": np.nan,
            "max_win_streak": np.nan,
            "max_loss_streak": np.nan,
            "average_win_streak": np.nan,
            "average_loss_streak": np.nan,
            "streak_z_score": np.nan
    }
    if len(df_original) == 0:
        return default_stats

    # Total PnL
    total_pnl = df_original[pnl_col].sum()
    default_stats['total_pnl'] = total_pnl

    # Total Abs PnL
    total_abs_pnl = abs(df_original[pnl_col]).sum()
    default_stats['total_abs_pnl'] = total_abs_pnl

    # Expected value
    average_pnl_per_trade_day = df_original[pnl_col].mean()
    default_stats['average_pnl_per_trade_day'] = average_pnl_per_trade_day

    # Trade days
    total_trading_days = len(df_original)
    default_stats['total_trading_days'] = total_trading_days
    three_months_ago = df_original[date_col].max() - pd.DateOffset(months=3)
    if latest_date:
        three_months_ago = pd.to_datetime(latest_date) - pd.DateOffset(months=3)
    default_stats['total_trading_days_3_months'] = len(df_original[df_original[date_col] >= three_months_ago])

    # Average number of trades per day
    try:
        default_stats['average_trades_per_day'] = df_original[trade_count_col].mean()
    except:
        pass
    
    # ***** Resample to get all business days *****
    df_analyse = df_original.set_index(date_col)[[pnl_col]].resample('B').sum()
    df_analyse[pnl_col] = df_analyse[pnl_col].fillna(0)

    all_positive_pnl = df_analyse[df_analyse[pnl_col] > 0]
    all_negative_pnl = df_analyse[df_analyse[pnl_col] < 0]

    # Average daily pnl
    average_daily_pnl = df_analyse[pnl_col].mean()
    default_stats['average_daily_pnl'] = average_daily_pnl

    # Drawdown
    pnl_cumsum = df_analyse[pnl_col].cumsum()
    pnl_peak = pnl_cumsum.cummax()
    drawdown = pnl_cumsum - pnl_peak
    max_drawdown = abs(drawdown.min())
    default_stats['max_drawdown'] = max_drawdown

    if not all_negative_pnl.empty:
        max_daily_loss = all_negative_pnl[pnl_col].min()
    else:
        max_daily_loss = 0
    default_stats['max_daily_loss'] = max_daily_loss

    if not all_positive_pnl.empty:
        max_daily_profit = all_positive_pnl[pnl_col].max()
    else:
        max_daily_profit = 0
    default_stats['max_daily_profit'] = max_daily_profit

    # Max Drawdown Duration (in days)
    if not drawdown.empty:
        # Create a boolean series where True means we are in a drawdown
        is_drawdown = drawdown < 0
        
        # Group consecutive True values and find the longest streak
        drawdown_streaks = is_drawdown * (is_drawdown.groupby((is_drawdown != is_drawdown.shift()).cumsum()).cumcount() + 1)
        max_drawdown_duration = drawdown_streaks.max()
        default_stats['max_drawdown_duration'] = max_drawdown_duration

    # # Profit factor
    # if abs(all_negative_pnl[pnl_col].sum()) != 0:
    #     profit_factor = all_positive_pnl[pnl_col].sum()/abs(all_negative_pnl[pnl_col].sum())
    #     default_stats['profit_factor'] = profit_factor

    # Profit factor
    total_negative_pnl = abs(all_negative_pnl[pnl_col].sum())
    total_positive_pnl = all_positive_pnl[pnl_col].sum()
    
    if total_negative_pnl != 0:
        profit_factor = total_positive_pnl / total_negative_pnl
    else:
        # If they have wins but zero losses, profit factor is effectively their total win amount
        profit_factor = total_positive_pnl if total_positive_pnl > 0 else 0
        
    default_stats['profit_factor'] = profit_factor

    # Annualised PnL
    annualised_pnl = average_daily_pnl * 252
    default_stats['annualised_pnl'] = annualised_pnl

    # Standard deviation
    std_daily_pnl = df_analyse[pnl_col].std()
    default_stats['std_daily_pnl'] = std_daily_pnl

    # Annualised Standard deviation
    default_stats['annualised_std'] = std_daily_pnl * math.sqrt(252)

    # Coefficient of Variation (CV)
    if average_daily_pnl != 0 and std_daily_pnl > 0:
        # Using absolute average PnL to prevent negative CV
        cv = std_daily_pnl / abs(average_daily_pnl)
        default_stats['coefficient_of_variation'] = cv

    # Calmar ratio
    if max_drawdown != 0:
        calmar_ratio = annualised_pnl/abs(max_drawdown)
        default_stats['calmar_ratio'] = calmar_ratio

    # Sharpe dollar
    if std_daily_pnl != 0:
        sharpe_dollar = average_daily_pnl/std_daily_pnl * math.sqrt(252)
        default_stats['sharpe_dollar'] = sharpe_dollar

    # Recovery factor
    if max_drawdown != 0: 
        recovery_factor = total_pnl/abs(max_drawdown)
        default_stats['recovery_factor'] = recovery_factor

    # Risk rewward ratio
    average_win = all_positive_pnl[pnl_col].mean()
    average_loss = abs(all_negative_pnl[pnl_col].mean())
    if (not pd.isna(average_loss)) and average_loss != 0:
        default_stats['average_win'] = average_win
        default_stats['average_loss'] = average_loss
        risk_reward_ratio = average_win/average_loss
        default_stats['risk_reward_ratio'] = risk_reward_ratio
        breakeven_win_rate = 1/(risk_reward_ratio + 1)
        default_stats['breakeven_win_rate'] = breakeven_win_rate

    # Win rate
    if total_trading_days != 0:
        win_rate = len(all_positive_pnl)/total_trading_days
        default_stats['win_rate'] = win_rate

    # # Breakeven win rate
    # if (risk_reward_ratio + 1) != 0:
    #     breakeven_win_rate = 1/(risk_reward_ratio + 1)
    #     default_stats['breakeven_win_rate'] = breakeven_win_rate

    # Skewness
    pnl_skew = df_analyse[pnl_col].skew()
    default_stats['pnl_skew'] = pnl_skew

    # Kurtosis
    pnl_kurtosis = df_analyse[pnl_col].kurtosis()
    default_stats['pnl_kurtosis'] = pnl_kurtosis

    # # R Squared
    # if len(df_analyse) > 1:
    #     days = np.arange(len(df_analyse))
    #     equity_values = pnl_cumsum.values
        
    #     # Check if the equity curve actually fluctuates to prevent divide-by-zero
    #     if np.std(equity_values) > 0:
    #         # R^2 is just the square of the Pearson correlation coefficient
    #         correlation_matrix = np.corrcoef(days, equity_values)
    #         r_squared = correlation_matrix[0, 1] ** 2
    #         default_stats['r_squared'] = r_squared

    # R Squared and Normalized Gradient
    if len(df_analyse) > 1:
        days = np.arange(len(df_analyse))
        equity_values = pnl_cumsum.values
        
        equity_std = np.std(equity_values)
        
        if equity_std > 0:
            # 1. Calculate raw slope and intercept
            slope, intercept = np.polyfit(days, equity_values, 1)
            
            # 2. R^2 calculation (remains scale-independent naturally)
            correlation_matrix = np.corrcoef(days, equity_values)
            r_squared = correlation_matrix[0, 1] ** 2
            
            # 3. Normalize the gradient
            # Dividing by std dev makes it comparable across account sizes
            normalized_gradient = slope / equity_std
            
            default_stats['r_squared'] = r_squared
            # default_stats['gradient_raw'] = slope
            default_stats['gradient_normalized'] = normalized_gradient

    # Autocorrelation
    if len(df_analyse) > 2:
        # Prevent divide-by-zero if daily PnL is a flat line
        if std_daily_pnl > 0:
            auto_corr_lag_1 = df_analyse[pnl_col].autocorr(lag=1)
            default_stats['auto_corr_lag_1'] = auto_corr_lag_1

    # Sortino dollar
    downside_variance = (all_negative_pnl[pnl_col] ** 2).sum() / len(df_analyse)
    downside_deviation = np.sqrt(downside_variance)

    if downside_deviation > 0:
        sortino_dollar = average_daily_pnl / downside_deviation * math.sqrt(252)
        default_stats['sortino_dollar'] = sortino_dollar

    # VaR
    percentile_threshold = (1-confidence_level)
    var = df_analyse[df_analyse[pnl_col] != 0][pnl_col].quantile(percentile_threshold)
    default_stats['var'] = var

    # CVaR
    cvar = df_analyse[(df_analyse[pnl_col] != 0) & (df_analyse[pnl_col] <= var)][pnl_col].mean()
    default_stats['cvar'] = cvar

    # Win/loss streak
    df_filtered_analyse = df_analyse[df_analyse[pnl_col] != 0].copy()
    df_filtered_analyse['sign'] = np.sign(df_filtered_analyse[pnl_col])
    df_filtered_analyse['streak_id'] = (df_filtered_analyse['sign'] != df_filtered_analyse['sign'].shift()).cumsum()
    streak_lengths = df_filtered_analyse.groupby(['sign', 'streak_id']).size().reset_index(name='length')
    max_streak_length_dict = streak_lengths.groupby('sign')['length'].max().to_dict()
    average_streak_length_dict = streak_lengths.groupby('sign')['length'].mean().to_dict()

    default_stats['max_win_streak'] = max_streak_length_dict.get(1, 0)
    default_stats['max_loss_streak'] = max_streak_length_dict.get(-1, 0)
    default_stats['average_win_streak'] = average_streak_length_dict.get(1, 0)
    default_stats['average_loss_streak'] = average_streak_length_dict.get(-1, 0)

    wins = len(all_positive_pnl)
    losses = len(all_negative_pnl)
    runs = len(streak_lengths)
    if wins > 0 and losses > 0:
        expected_runs = ((2 * wins * losses) / (wins + losses)) + 1
        variance_runs = (2 * wins * losses * (2 * wins * losses - wins - losses)) / (((wins + losses) ** 2) * (wins + losses - 1))
        if variance_runs != 0:  
            default_stats['streak_z_score'] = (runs - expected_runs) / math.sqrt(variance_runs)


    return default_stats

def polar_analyse_daily_trading_stats(
    pl_df,
    pnl_col,
    trade_date_col,
    group_by_cols,
    trade_count_col,
    anualise_days=252,
    eval_date=datetime.datetime.now(),
):
    pnl_sum = pl.col(pnl_col).sum()
    pnl_abs_sum = pl.col(pnl_col).abs().sum()
    pnl_cumsum = pl.col(pnl_col).cum_sum()
    pnl_avg = pl.col(pnl_col).mean()
    pnl_std = pl.col(pnl_col).std()
    pnl_min = pl.col(pnl_col).min()
    pnl_max = pl.col(pnl_col).max()
    total_trade_days = pl.col(trade_date_col).n_unique()
    average_trades_per_day = pl.col(trade_count_col).mean()
    average_win = pl.col(pnl_col).filter(pl.col(pnl_col) > 0).mean()
    average_loss = pl.col(pnl_col).filter(pl.col(pnl_col) < 0).mean()
    profit_factor = (
        pl.col(pnl_col).filter(pl.col(pnl_col) > 0).sum()
        / pl.col(pnl_col).filter(pl.col(pnl_col) < 0).sum().abs()
    )
    risk_reward_ratio = average_win / average_loss.abs()
    win_rate = (
        pl.col(pnl_col).filter(pl.col(pnl_col) > 0).count() / pl.col(pnl_col).count()
    )
    breakeven_win_rate = 1 / (risk_reward_ratio + 1)
    pnl_var = (
        pl.col(pnl_col)
        .filter(pl.col(pnl_col) != 0)
        .quantile(0.05, interpolation="lower")
    )
    pnl_cvar = (
        pl.col(pnl_col)
        .filter((pl.col(pnl_col) != 0) & (pl.col(pnl_col) <= pnl_var))
        .mean()
    )
    pnl_skew = pl.col(pnl_col).skew()
    pnl_kurtosis = pl.col(pnl_col).kurtosis()
    pnl_max_drawdown = (pnl_cumsum - pnl_cumsum.cum_max()).min().abs()
    pnl_max_drawdown_duration = pl.col("_streak_duration").max()
    downside_variance = (
        pl.col(pnl_col).filter(pl.col(pnl_col) < 0).pow(2).sum() / pl.len()
    )
    sortino_dollar = pnl_avg / downside_variance.sqrt() * (anualise_days**0.5)
    x_seq = pl.int_range(0, pl.len()).cast(pl.Float64)
    slope = pl.cov(x_seq, pnl_cumsum) / x_seq.var()
    r_squared = pl.corr(x_seq, pnl_cumsum).pow(2)
    equity_std = pnl_cumsum.std(ddof=0)
    gradient_normalized = (
        pl.when((pl.len() > 1) & (equity_std > 0))
        .then(slope / equity_std)
        .otherwise(0.0)
    )
    autocorr_lag1 = (
        pl.when(pl.col(pnl_col).len() > 1)
        .then(pl.corr(pl.col(pnl_col), pl.col(pnl_col).shift(1)))
        .otherwise(0.0)
    )

    filtered = (
        pl_df
        # 1. Sort by account and date (Mandatory for rolling calculations)
        .sort(group_by_cols + [trade_date_col])
        # 2. Calculate Cumulative Sum per account
        .with_columns(_cumsum=pl.col(pnl_col).cum_sum().over(group_by_cols))
        # 3. Create Streak IDs per account (Groups the peak and all subsequent losing days)
        .with_columns(
            _streak_id=(
                pl.col("_cumsum") >= pl.col("_cumsum").cum_max().over(group_by_cols)
            )
            .cum_sum()
            .over(group_by_cols)
        )
        # 4. Calculate the duration in days for each streak
        .with_columns(
            _streak_duration=(
                pl.col(trade_date_col).max().over(group_by_cols + ["_streak_id"])
                - pl.col(trade_date_col).min().over(group_by_cols + ["_streak_id"])
            ).dt.total_days()
        )
    )

    temp_raw_pl = filtered.group_by(group_by_cols).agg(
        total_pnl=pnl_sum,
        total_abs_pnl=pnl_abs_sum,
        average_pnl_per_trade_day=pnl_avg,
        total_trading_days=total_trade_days,
        total_trading_days_3_months=pl.col(trade_date_col)
        .filter(pl.col(trade_date_col) >= (eval_date - pd.DateOffset(weeks=12)).date())
        .n_unique(),
        profit_factor=profit_factor,
        max_drawdown=pnl_max_drawdown,
        max_drawdown_duration=pnl_max_drawdown_duration,
        max_daily_loss=pnl_min,
        max_daily_profit=pnl_max,
        average_win=average_win,
        average_loss=average_loss.abs(),
        risk_reward_ratio=risk_reward_ratio,
        win_rate=win_rate,
        breakeven_win_rate=breakeven_win_rate,
        var=pnl_var,
        cvar=pnl_cvar,
        pnl_skew=pnl_skew,
        pnl_kurtosis=pnl_kurtosis,
        autocorr_lag1=autocorr_lag1,
    )

    temp_resampled_pl = (
        filtered
        # 1. Upsample requires the dataframe to be sorted by date first
        .sort(trade_date_col)
        # 2. Upsample to daily intervals, keeping each account separated
        .upsample(time_column=trade_date_col, every="1d", group_by=group_by_cols)
        # 3. The new missing days will have 'null' values. Fill them with 0.
        .with_columns(
            pl.col(pnl_col).fill_null(0.0),
            pl.col(trade_count_col).fill_null(0),  # Also fill trade count with 0
        )
        # 4. Filter to Business Days
        # Use <= 5 for standard Equities (Monday to Friday)
        # Use != 6 for Forex (Sunday to Friday, filtering out Saturday)
        .filter(pl.col(trade_date_col).dt.weekday() <= 5)
    )

    temp_resampled_pl = temp_resampled_pl.group_by(group_by_cols).agg(
        average_trades_per_day=average_trades_per_day,
        average_daily_pnl=pnl_avg,
        std_daily_pnl=pnl_std,
        annualised_pnl=pnl_avg * anualise_days,
        annualised_std=pnl_std * np.sqrt(anualise_days),
        coefficient_of_variation=pnl_std / pnl_avg.abs(),
        sharpe_dollar=pnl_avg / pnl_std * np.sqrt(anualise_days),
        sortino_dollar=sortino_dollar,
        r_squared=r_squared,
        gradient_normalized=gradient_normalized,
    )

    wins = pl.col("wins")
    losses = pl.col("losses")
    runs = pl.col("runs")
    total_trades = wins + losses

    expected_runs = ((2 * wins * losses) / total_trades) + 1

    # pl.max_horizontal prevents division by zero warnings if an account only has 1 trade
    variance_runs = (2 * wins * losses * (2 * wins * losses - wins - losses)) / (
        total_trades.pow(2) * pl.max_horizontal(1, total_trades - 1)
    )

    temp_streaks_pl = (
        filtered.filter(pl.col(pnl_col) != 0)
        .sort(group_by_cols + [trade_date_col])
        .with_columns(sign=pl.col(pnl_col).sign())
        .with_columns(
            streak_id=(pl.col("sign") != pl.col("sign").shift(1).over(group_by_cols))
            .fill_null(True)
            .cum_sum()
            .over(group_by_cols)
        )
        # Group by account, sign, and the specific streak to count the length
        .group_by(group_by_cols + ["sign", "streak_id"])
        .agg(pl.len().alias("streak_length"))
        # Aggregate back up to the account level for the final stats
        .group_by(group_by_cols)
        .agg(
            max_win_streak=pl.col("streak_length")
            .filter(pl.col("sign") == 1)
            .max()
            .fill_null(0)
            .cast(pl.Int64),
            max_loss_streak=pl.col("streak_length")
            .filter(pl.col("sign") == -1)
            .max()
            .fill_null(0)
            .cast(pl.Int64),
            average_win_streak=pl.col("streak_length")
            .filter(pl.col("sign") == 1)
            .mean()
            .fill_null(0.0),
            average_loss_streak=pl.col("streak_length")
            .filter(pl.col("sign") == -1)
            .mean()
            .fill_null(0.0),
            # RUNS TEST INPUTS:
            # Total runs is just the number of distinct streaks we grouped
            runs=pl.len(),
            wins=pl.col("streak_length").filter(pl.col("sign") == 1).sum().fill_null(0),
            losses=pl.col("streak_length")
            .filter(pl.col("sign") == -1)
            .sum()
            .fill_null(0),
        )
        # Apply the Z-Score math
        .with_columns(
            streak_z_score=pl.when(
                (wins > 0) & (losses > 0) & (total_trades > 1) & (variance_runs > 0)
            )
            .then((runs - expected_runs) / variance_runs.sqrt())
            .otherwise(0.0)
        )
        # Drop the intermediate input columns so they don't clutter your final joined dataframe
        .drop(["runs", "wins", "losses"])
    )

    temp_pl = temp_raw_pl.join(temp_resampled_pl, on=group_by_cols, how="left").join(
        temp_streaks_pl, on=group_by_cols, how="left"
    )

    temp_pl = (
        temp_pl
        .with_columns(
            # Safe casting for Databricks/Arrow compatibility
            pl.col(pl.UInt32).cast(pl.Int64),
            pl.col(pl.UInt64).cast(pl.Int64),
            # Fills any nulls with 0 in case an account had 0 trades in this window
            pl.col(["max_win_streak", "max_loss_streak"]).fill_null(0),
            pl.col(
                ["average_win_streak", "average_loss_streak", "streak_z_score"]
            ).fill_null(0.0),
        )
        .with_columns(
            calmar_ratio=pl.when(pl.col("max_drawdown") != 0)
            .then(pl.col("annualised_pnl") / pl.col("max_drawdown").abs())
            .otherwise(0.0),
            
            recovery_factor=pl.when(pl.col("max_drawdown") != 0)
            .then(pl.col("total_pnl") / pl.col("max_drawdown").abs())
            .otherwise(0.0),
        )
    )

    return temp_pl
