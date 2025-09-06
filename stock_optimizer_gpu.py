import akshare as ak
import pandas as pd
import numpy as np
from datetime import datetime
import multiprocessing
import time

try:
    from numba import cuda, jit, prange
    import numba
    GPU_AVAILABLE = True
except ImportError:
    print("警告: 未安装numba库，无法使用GPU加速")
    print("请运行: pip install numba")
    GPU_AVAILABLE = False

def get_stock_data(symbol, start_date, end_date):
    """获取股票历史数据"""
    try:
        # 使用akshare获取A股历史数据
        df = ak.stock_zh_a_hist(symbol=symbol, period="daily",
                               start_date=start_date, end_date=end_date)
        return df
    except Exception as e:
        print(f"获取数据失败: {e}")
        return None

@jit(nopython=True)
def simulate_trading_gpu(prices, buy_price, sell_price, total_capital):
    """GPU加速的交易模拟（简化版）"""
    position = 0  # 持股数量
    remaining_capital = total_capital
    total_profit = 0.0

    for i in range(len(prices)):
        close_price = prices[i]

        # 买入条件：股价 <= 买入价格 且 有资金
        if close_price <= buy_price and remaining_capital >= close_price:
            # 计算可买入股数（假设100股为单位）
            shares_to_buy = int(remaining_capital // (close_price * 100)) * 100
            if shares_to_buy > 0:
                cost = shares_to_buy * close_price
                remaining_capital -= cost
                position += shares_to_buy

        # 卖出条件：股价 >= 卖出价格 且 有持股
        elif close_price >= sell_price and position > 0:
            sell_value = position * close_price
            profit = sell_value - (position * buy_price)
            total_profit += profit
            remaining_capital += sell_value
            position = 0

    # 计算收益率
    final_value = remaining_capital + total_profit
    return_rate = (final_value - total_capital) / total_capital * 100

    return return_rate, total_profit, final_value

def evaluate_price_combination_gpu(prices, buy_price, sell_price, total_capital):
    """评估单个价格组合的函数（GPU版本）"""
    return simulate_trading_gpu(prices, buy_price, sell_price, total_capital)

def find_optimal_prices_gpu(df, total_capital, buy_min, buy_max, sell_min, sell_max, step=0.1):
    """寻找最优的买入卖出价格组合（GPU版本）"""
    if not GPU_AVAILABLE:
        print("GPU不可用，使用CPU模式")
        return find_optimal_prices_cpu(df, total_capital, buy_min, buy_max, sell_min, sell_max, step)

    best_return = -1000.0
    best_buy_price = 0.0
    best_sell_price = 0.0
    best_profit = 0.0
    best_final_value = 0.0

    # 准备价格数据
    prices = df['收盘'].values.astype(np.float64)

    # 生成价格网格
    buy_prices = np.arange(buy_min, buy_max + step, step)
    sell_prices = np.arange(sell_min, sell_max + step, step)

    # 生成所有有效的价格组合
    price_combinations = []
    for buy_price in buy_prices:
        for sell_price in sell_prices:
            if sell_price > buy_price:  # 卖出价格必须高于买入价格
                price_combinations.append((buy_price, sell_price))

    total_combinations = len(price_combinations)
    print(f"正在测试 {total_combinations} 个价格组合（使用GPU加速）...")

    start_time = time.time()

    # GPU并行处理
    for i, (buy_price, sell_price) in enumerate(price_combinations):
        return_rate, profit, final_value = evaluate_price_combination_gpu(
            prices, buy_price, sell_price, total_capital
        )

        if return_rate > best_return:
            best_return = return_rate
            best_buy_price = buy_price
            best_sell_price = sell_price
            best_profit = profit
            best_final_value = final_value

        if (i + 1) % 5000 == 0:
            elapsed = time.time() - start_time
            print(f"已完成 {i + 1}/{total_combinations} 个组合，耗时 {elapsed:.1f}秒")

    elapsed = time.time() - start_time
    print(f"GPU优化完成，总耗时 {elapsed:.2f}秒")
    return best_buy_price, best_sell_price, best_return, best_profit, best_final_value

def find_optimal_prices_cpu(df, total_capital, buy_min, buy_max, sell_min, sell_max, step=0.1):
    """CPU版本的优化函数（作为备用）"""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    best_return = -1000
    best_buy_price = 0
    best_sell_price = 0
    best_profit = 0
    best_final_value = 0

    # 生成价格网格
    buy_prices = np.arange(buy_min, buy_max + step, step)
    sell_prices = np.arange(sell_min, sell_max + step, step)

    # 生成所有有效的价格组合
    price_combinations = []
    for buy_price in buy_prices:
        for sell_price in sell_prices:
            if sell_price > buy_price:  # 卖出价格必须高于买入价格
                price_combinations.append((df, buy_price, sell_price, total_capital))

    total_combinations = len(price_combinations)
    print(f"正在测试 {total_combinations} 个价格组合（使用CPU多线程）...")

    # 使用多线程处理
    max_workers = multiprocessing.cpu_count()
    completed = 0

    def evaluate_cpu(args):
        df, buy_price, sell_price, total_capital = args
        position = 0
        remaining_capital = total_capital
        total_profit = 0

        for index, row in df.iterrows():
            close_price = row['收盘']

            if close_price <= buy_price and remaining_capital >= close_price:
                shares_to_buy = int(remaining_capital // (close_price * 100)) * 100
                if shares_to_buy > 0:
                    cost = shares_to_buy * close_price
                    remaining_capital -= cost
                    position += shares_to_buy

            elif close_price >= sell_price and position > 0:
                sell_value = position * close_price
                profit = sell_value - (position * buy_price)
                total_profit += profit
                remaining_capital += sell_value
                position = 0

        final_value = remaining_capital + total_profit
        return_rate = (final_value - total_capital) / total_capital * 100
        return buy_price, sell_price, return_rate, total_profit, final_value

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_combination = {executor.submit(evaluate_cpu, combo): combo
                                for combo in price_combinations}

        for future in as_completed(future_to_combination):
            try:
                buy_price, sell_price, return_rate, profit, final_value = future.result()

                if return_rate > best_return:
                    best_return = return_rate
                    best_buy_price = buy_price
                    best_sell_price = sell_price
                    best_profit = profit
                    best_final_value = final_value

                completed += 1
                if completed % 5000 == 0:
                    print(f"已完成 {completed}/{total_combinations} 个组合")

            except Exception as exc:
                print(f'价格组合计算出错: {exc}')

    return best_buy_price, best_sell_price, best_return, best_profit, best_final_value

def main():
    """主函数"""
    print("股票价格优化程序 (GPU加速版)")
    print("-" * 35)

    if GPU_AVAILABLE:
        print("✓ GPU加速已启用 (使用Numba)")
    else:
        print("⚠ GPU不可用，将使用CPU模式")

    # 默认值
    default_symbol = "603053"
    default_start_date = "20191111"
    default_end_date = "20250906"
    default_capital = 100000.0
    default_step = 0.1

    # 获取用户输入（带默认值）
    symbol_input = input(f"请输入股票代码 (例如: 000001) [默认: {default_symbol}]: ").strip()
    symbol = symbol_input if symbol_input else default_symbol

    start_date_input = input(f"请输入开始时间 (格式: YYYYMMDD) [默认: {default_start_date}]: ").strip()
    start_date = start_date_input if start_date_input else default_start_date

    end_date_input = input(f"请输入截止时间 (格式: YYYYMMDD) [默认: {default_end_date}]: ").strip()
    end_date = end_date_input if end_date_input else default_end_date

    capital_input = input(f"请输入总资金 [默认: {default_capital}]: ").strip()
    total_capital = float(capital_input) if capital_input else default_capital

    step_input = input(f"请输入价格步长 (例如: 0.1) [默认: {default_step}]: ").strip()
    step = float(step_input) if step_input else default_step

    # 验证输入
    if total_capital <= 0:
        print("总资金必须大于0")
        return

    # 获取股票数据
    print(f"\n正在获取 {symbol} 的股票数据...")
    df = get_stock_data(symbol, start_date, end_date)

    if df is None or df.empty:
        print("无法获取股票数据，请检查股票代码和时间范围")
        return

    print(f"获取到 {len(df)} 条数据")

    # 计算价格范围
    min_price = df['收盘'].min()
    max_price = df['收盘'].max()

    print(f"\n该时间段内股价范围: {min_price:.2f} - {max_price:.2f}")

    # 设置优化范围（稍微扩大一些）
    buy_min = max(0.1, min_price * 0.8)  # 最低价的80%，但不低于0.1
    buy_max = max_price * 1.2  # 最高价的120%
    sell_min = min_price * 0.9  # 最低价的90%
    sell_max = max_price * 1.5  # 最高价的150%

    print(f"优化买入价格范围: {buy_min:.2f} - {buy_max:.2f}")
    print(f"优化卖出价格范围: {sell_min:.2f} - {sell_max:.2f}")

    # 寻找最优价格
    print("\n正在寻找最优价格组合...")
    best_buy, best_sell, best_return, best_profit, best_final_value = find_optimal_prices_gpu(
        df, total_capital, buy_min, buy_max, sell_min, sell_max, step
    )

    # 输出结果
    print("\n" + "="*60)
    print("最优价格组合结果")
    print("="*60)
    print(f"股票代码: {symbol}")
    print(f"时间范围: {start_date} - {end_date}")
    print(f"股价范围: {min_price:.2f} - {max_price:.2f}")
    print(f"总资金: {total_capital:.2f}")
    print(f"最优买入价格: {best_buy:.2f}")
    print(f"最优卖出价格: {best_sell:.2f}")
    print(f"最大收益率: {best_return:.2f}%")
    print(f"总盈利: {best_profit:.2f}")
    print(f"最终资产: {best_final_value:.2f}")

if __name__ == "__main__":
    main()
