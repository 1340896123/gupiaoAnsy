import akshare as ak
import pandas as pd
import numpy as np
from numba import cuda, jit, prange
from datetime import datetime
import multiprocessing
import time
import os

#CUDA环境变量
os.environ['CUDA_HOME'] = r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6'
os.environ['PATH'] = os.environ['CUDA_HOME'] + r'\bin;' + os.environ['PATH']

#使用GPU
GPU_AVAILABLE=True

def get_stock_data(symbol, start_date, end_date, max_retries=3):
    """获取股票历史数据，带重试机制"""
    for attempt in range(max_retries):
        try:
            # 使用akshare获取A股历史数据，增加超时设置
            df = ak.stock_zh_a_hist(symbol=symbol, period="daily",
                                   start_date=start_date, end_date=end_date,
                                   timeout=30)  # 30秒超时
            if df is not None and not df.empty:
                return df
            else:
                print(f"股票 {symbol} 数据为空，重试中...")
        except KeyboardInterrupt:
            print(f"\n用户中断获取股票 {symbol} 数据")
            return None
        except Exception as e:
            print(f"获取股票 {symbol} 数据失败 (尝试 {attempt + 1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt  # 指数退避
                print(f"等待 {wait_time} 秒后重试...")
                time.sleep(wait_time)
            else:
                print(f"股票 {symbol} 数据获取失败，已达到最大重试次数")
                return None
    return None

@cuda.jit
def simulate_trading_cuda_kernel(prices, buy_prices, sell_prices, total_capital, results):
    """CUDA核函数：并行计算多个价格组合的交易结果"""
    # 获取线程索引
    idx = cuda.grid(1)

    if idx < buy_prices.shape[0]:
        buy_price = buy_prices[idx]
        sell_price = sell_prices[idx]

        position = 0  # 当前持股数量
        remaining_capital = total_capital
        total_profit = 0.0

        # 遍历所有价格点
        for i in range(prices.shape[0]):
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

        # 存储结果
        results[idx, 0] = return_rate
        results[idx, 1] = total_profit
        results[idx, 2] = final_value



def find_optimal_prices_gpu(df, total_capital, buy_min, buy_max, sell_min, sell_max, step=0.1):
    """寻找最优的买入卖出价格组合（真正的CUDA GPU并行版本）"""
    if not GPU_AVAILABLE:
        print("GPU不可用，使用CPU模式")
        return find_optimal_prices_cpu(df, total_capital, buy_min, buy_max, sell_min, sell_max, step)

    # 准备价格数据
    prices = df['收盘'].values.astype(np.float64)

    # 生成价格网格
    buy_prices_np = np.arange(buy_min, buy_max + step, step)
    sell_prices_np = np.arange(sell_min, sell_max + step, step)

    # 生成所有有效的价格组合
    valid_buy_prices = []
    valid_sell_prices = []

    for buy_price in buy_prices_np:
        for sell_price in sell_prices_np:
            if sell_price > buy_price:  # 卖出价格必须高于买入价格
                valid_buy_prices.append(buy_price)
                valid_sell_prices.append(sell_price)

    # 转换为NumPy数组
    buy_prices_array = np.array(valid_buy_prices, dtype=np.float64)
    sell_prices_array = np.array(valid_sell_prices, dtype=np.float64)

    total_combinations = len(buy_prices_array)
    print(f"正在测试 {total_combinations} 个价格组合（使用CUDA GPU并行加速）...")

    start_time = time.time()

    # 分配GPU内存
    prices_device = cuda.to_device(prices)
    buy_prices_device = cuda.to_device(buy_prices_array)
    sell_prices_device = cuda.to_device(sell_prices_array)

    # 结果数组：每行存储 [return_rate, total_profit, final_value]
    results_host = np.zeros((total_combinations, 3), dtype=np.float64)
    results_device = cuda.to_device(results_host)

    # 计算线程块和网格大小
    threads_per_block = 256
    blocks_per_grid = (total_combinations + threads_per_block - 1) // threads_per_block

    # 启动CUDA核函数
    simulate_trading_cuda_kernel[blocks_per_grid, threads_per_block](
        prices_device, buy_prices_device, sell_prices_device, total_capital, results_device
    )

    # 同步GPU操作
    cuda.synchronize()

    # 将结果从GPU复制回CPU
    results_device.copy_to_host(results_host)

    # 找到最优结果
    best_idx = np.argmax(results_host[:, 0])  # 收益率最大
    best_return = results_host[best_idx, 0]
    best_profit = results_host[best_idx, 1]
    best_final_value = results_host[best_idx, 2]
    best_buy_price = buy_prices_array[best_idx]
    best_sell_price = sell_prices_array[best_idx]

    elapsed = time.time() - start_time
    print(f"CUDA GPU优化完成，总耗时 {elapsed:.2f}秒")
    print(f"GPU并行效率: {total_combinations / elapsed:.0f} 组合/秒")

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

def process_single_stock(stock_info, start_date, end_date, total_capital, step):
    """处理单个股票的优化"""
    symbol = stock_info.代码
    name = stock_info.名称

    print(f"正在处理股票: {symbol} ({name})")

    # 获取股票数据
    df = get_stock_data(symbol, start_date, end_date)

    if df is None or df.empty:
        print(f"无法获取 {symbol} 的数据，跳过")
        return None

    # 检查数据是否覆盖指定的开始日期
    min_date = df['日期'].min()
    if hasattr(min_date, 'date'):
        min_date = min_date.date()
    if min_date > pd.to_datetime(start_date).date():
        print(f"股票 {symbol} 在 {start_date} 还未上市，跳过")
        return None

    # 计算价格范围
    min_price = df['收盘'].min()
    max_price = df['收盘'].max()

    # 确保价格范围有效
    if max_price <= min_price:
        print(f"股票 {symbol} 价格数据异常，跳过")
        return None

    # 自动计算价格步长：(最高价格-最低价格)/1000
    price_range = max_price - min_price
    auto_step = price_range / 1000

    # 确保步长不为0且不小于0.01（增加最小步长）
    auto_step = max(auto_step, 0.01)

    # 使用自动计算的步长或用户指定的步长，取较小值
    final_step = min(step, auto_step) if step > 0 else auto_step

    # 设置优化范围，限制价格范围避免数组过大
    buy_min = max(0.1, min_price * 0.9)  # 缩小范围
    buy_max = min(max_price * 1.1, min_price + 20)  # 进一步限制最大范围
    sell_min = max(min_price * 0.95, buy_min)
    sell_max = min(max_price * 1.3, max_price + 20)  # 进一步限制最大范围

    # 寻找最优价格
    best_buy, best_sell, best_return, best_profit, best_final_value = find_optimal_prices_gpu(
        df, total_capital, buy_min, buy_max, sell_min, sell_max, final_step
    )

    return {
        '股票代码': symbol,
        '股票名称': name,
        '数据条数': len(df),
        '股价最低': min_price,
        '股价最高': max_price,
        '最优买入价格': best_buy,
        '最优卖出价格': best_sell,
        '最大收益率': best_return,
        '总盈利': best_profit,
        '最终资产': best_final_value
    }

def main():
    """主函数"""
    print("股票价格优化程序 - 计算所有股票")
    print("-" * 40)

    if GPU_AVAILABLE:
        print("✓ CUDA GPU加速已启用 (使用Numba CUDA)")
    else:
        print("⚠ CUDA GPU不可用，将使用CPU模式")

    # 默认参数
    default_start_date = "20191111"
    default_end_date = "20250906"
    default_capital = 100000.0
    default_step = 0.1
    max_stocks = 100  # 限制处理股票数量，避免运行时间过长

    # 获取用户输入
    start_date_input = input(f"请输入开始时间 (格式: YYYYMMDD) [默认: {default_start_date}]: ").strip()
    start_date = start_date_input if start_date_input else default_start_date

    end_date_input = input(f"请输入截止时间 (格式: YYYYMMDD) [默认: {default_end_date}]: ").strip()
    end_date = end_date_input if end_date_input else default_end_date

    capital_input = input(f"请输入总资金 [默认: {default_capital}]: ").strip()
    total_capital = float(capital_input) if capital_input else default_capital

    step_input = input(f"请输入价格步长 (例如: 0.1) [默认: {default_step}]: ").strip()
    step = float(step_input) if step_input else default_step

    max_stocks_input = input(f"请输入最大处理股票数量 [默认: {max_stocks}]: ").strip()
    max_stocks = int(max_stocks_input) if max_stocks_input else max_stocks

    # 验证输入
    if total_capital <= 0:
        print("总资金必须大于0")
        return

    # 获取所有A股股票列表
    print("\n正在获取A股股票列表...")
    stock_list = None
    max_retries = 1
    for attempt in range(max_retries):
        try:
            stock_list = ak.stock_zh_a_spot_em()
            print(f"获取到 {len(stock_list)} 只股票")
            break
        except Exception as e:
            print(f"获取股票列表失败 (尝试 {attempt + 1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                print("等待5秒后重试...")
                time.sleep(5)
            else:
                print("所有重试都失败了，尝试使用备用方法...")

    if stock_list is None:
        # 使用备用方法获取股票列表
        try:
            print("正在使用备用方法获取股票列表...")
            # 使用akshare的其他接口
            stock_list = ak.stock_info_a_code_name()
            print(f"备用方法获取到 {len(stock_list)} 只股票")

            # 备用方法返回的数据格式可能不同，需要转换
            if 'code' in stock_list.columns and 'name' in stock_list.columns:
                # 如果列名是英文的，转换为中文列名以保持一致性
                stock_list = stock_list.rename(columns={'code': '代码', 'name': '名称'})
            elif len(stock_list.columns) >= 2:
                # 如果列名不同，尝试使用位置索引
                stock_list.columns = ['代码', '名称'] + list(stock_list.columns[2:])

        except Exception as e:
            print(f"备用方法也失败了: {e}")
            return

    # 限制股票数量
    if len(stock_list) > max_stocks:
        stock_list = stock_list.head(max_stocks)
        print(f"限制处理前 {max_stocks} 只股票")

    # 处理所有股票
    results = []
    total_stocks = len(stock_list)
    print(f"\n开始处理 {total_stocks} 只股票...")

    try:
        for i, stock_info in enumerate(stock_list.itertuples(index=False)):
            print(f"\n进度: {i+1}/{total_stocks}")
            result = process_single_stock(stock_info, start_date, end_date, total_capital, step)
            if result:
                results.append(result)

    except KeyboardInterrupt:
        print(f"\n\n程序被用户中断，已处理 {len(results)} 只股票")
        return

    # 生成Excel文件名
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    excel_filename = f"{timestamp}.xlsx"

    # 保存结果到Excel
    if results:
        df_results = pd.DataFrame(results)
        try:
            df_results.to_excel(excel_filename, index=False)
            print(f"\n结果已保存到 {excel_filename}")
            print(f"共处理 {len(results)} 只股票")
        except ImportError:
            print("错误: 需要安装 openpyxl 或 xlswriter 来保存 Excel 文件")
            print("请运行: pip install openpyxl")
            # 保存为 CSV 作为替代
            csv_filename = f"{timestamp}.csv"
            df_results.to_csv(csv_filename, index=False, encoding='utf-8-sig')
            print(f"已保存为 CSV 文件: {csv_filename}")
    else:
        print("没有成功处理任何股票")

if __name__ == "__main__":
    main()
