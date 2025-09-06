import akshare as ak
import pandas as pd
from datetime import datetime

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

def simulate_trading(df, buy_price, sell_price, total_capital):
    """模拟交易"""
    trades = []
    position = 0  # 持股数量
    remaining_capital = total_capital
    total_profit = 0

    for index, row in df.iterrows():
        date = row['日期']
        close_price = row['收盘']

        # 买入条件：股价 <= 买入价格 且 有资金
        if close_price <= buy_price and remaining_capital >= close_price:
            # 计算可买入股数（假设100股为单位）
            shares_to_buy = int(remaining_capital // (close_price * 100)) * 100
            if shares_to_buy > 0:
                cost = shares_to_buy * close_price
                remaining_capital -= cost
                position += shares_to_buy
                trades.append({
                    '日期': date,
                    '操作': '买入',
                    '价格': close_price,
                    '股数': shares_to_buy,
                    '盈利': 0
                })

        # 卖出条件：股价 >= 卖出价格 且 有持股
        elif close_price >= sell_price and position > 0:
            sell_value = position * close_price
            profit = sell_value - (position * buy_price)
            total_profit += profit
            trades.append({
                '日期': date,
                '操作': '卖出',
                '价格': close_price,
                '股数': position,
                '盈利': profit
            })
            remaining_capital += sell_value
            position = 0

    return trades, total_profit, remaining_capital

def print_report(trades, total_profit, remaining_capital, total_capital):
    """打印交易报表"""
    print("\n" + "="*60)
    print("股票交易分析报表")
    print("="*60)

    if trades:
        print(f"{'日期':<12} {'操作':<6} {'价格':<8} {'股数':<8} {'盈利':<10}")
        print("-" * 50)
        for trade in trades:
            # 确保日期格式正确
            date_str = str(trade['日期'])
            if len(date_str) > 10:
                date_str = date_str[:10]  # 截取前10个字符
            print(f"{date_str:<12} {trade['操作']:<6} {trade['价格']:<8.2f} {trade['股数']:<8} {trade['盈利']:<10.2f}")
    else:
        print("在此期间内没有符合条件的交易")

    print("-" * 50)
    print(f"总盈利: {total_profit:.2f}")
    print(f"剩余资金: {remaining_capital:.2f}")
    print(f"总资产: {remaining_capital + total_profit:.2f}")
    print(f"收益率: {(total_profit / total_capital * 100):.2f}%")

def main():
    """主函数"""
    print("股票分析程序")
    print("-" * 30)

    # 默认值
    default_symbol = "603053"
    default_start_date = "20191111"
    default_end_date = "20250906"
    default_buy_price = 8.6
    default_sell_price = 9.6
    default_capital = 100000.0

    # 获取用户输入（带默认值）
    symbol_input = input(f"请输入股票代码 (例如: 000001) [默认: {default_symbol}]: ").strip()
    symbol = symbol_input if symbol_input else default_symbol

    start_date_input = input(f"请输入开始时间 (格式: YYYYMMDD) [默认: {default_start_date}]: ").strip()
    start_date = start_date_input if start_date_input else default_start_date

    end_date_input = input(f"请输入截止时间 (格式: YYYYMMDD) [默认: {default_end_date}]: ").strip()
    end_date = end_date_input if end_date_input else default_end_date

    buy_price_input = input(f"请输入买入价格 [默认: {default_buy_price}]: ").strip()
    buy_price = float(buy_price_input) if buy_price_input else default_buy_price

    sell_price_input = input(f"请输入卖出价格 [默认: {default_sell_price}]: ").strip()
    sell_price = float(sell_price_input) if sell_price_input else default_sell_price

    capital_input = input(f"请输入总资金 [默认: {default_capital}]: ").strip()
    total_capital = float(capital_input) if capital_input else default_capital

    # 验证输入
    if buy_price >= sell_price:
        print("买入价格不能大于或等于卖出价格")
        return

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

    # 模拟交易
    print("正在模拟交易...")
    trades, total_profit, remaining_capital = simulate_trading(
        df, buy_price, sell_price, total_capital
    )

    # 打印报表
    print_report(trades, total_profit, remaining_capital, total_capital)

if __name__ == "__main__":
    main()
