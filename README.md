# 股票价格优化分析系统

一个基于Python的股票交易策略优化工具，支持GPU加速计算，能够自动寻找最优的买入卖出价格组合。

## 🚀 功能特性

### 核心功能
- **股票数据获取**: 自动从akshare获取A股历史数据
- **交易模拟**: 基于历史数据模拟买入卖出交易
- **价格优化**: 自动寻找最优的买入卖出价格组合
- **GPU加速**: 支持CUDA GPU并行计算，大幅提升计算速度
- **批量处理**: 支持批量分析多只股票

### 技术特性
- **多线程CPU处理**: 当GPU不可用时自动降级到CPU多线程
- **智能价格范围**: 自动根据历史价格计算优化范围
- **错误重试机制**: 网络请求失败时自动重试
- **内存优化**: 大数据量处理时优化内存使用
- **结果导出**: 支持Excel和CSV格式导出

## 📁 项目文件

- `stock_analyzer.py` - 基础股票分析程序（单只股票）
- `stock_optimizer_gpu.py` - GPU加速的价格优化程序
- `stock_calculator_all.py` - 批量处理所有股票的优化程序
- `README.md` - 项目说明文档

## 🛠️ 环境要求

- Python 3.7+
- Windows/Linux/macOS
- NVIDIA GPU (可选，用于CUDA加速)

## 📦 安装依赖

### 1. 创建虚拟环境（推荐）
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate
```

### 2. 安装Python依赖
```bash
pip install akshare pandas numpy numba openpyxl
```

### 3. GPU加速支持（可选）
如果需要GPU加速，请安装CUDA版本的Numba：
```bash
pip install numba[cuda]
```

## 💡 使用方法

### 基础股票分析
```bash
python stock_analyzer.py
```
按提示输入股票代码、时间范围、买入卖出价格等参数。

### 单股票价格优化
```bash
python stock_optimizer_gpu.py
```
程序会自动测试大量价格组合，寻找最优的买入卖出策略。

### 批量股票优化
```bash
python stock_calculator_all.py
```
分析所有A股股票，生成优化结果表格。

## ⚙️ 配置说明

### 默认参数
- 默认股票: 603053 (成都燃气)
- 默认时间范围: 2019-11-11 至 2025-09-06
- 默认资金: 100,000元
- 默认价格步长: 0.1元

### 性能优化
- **GPU模式**: 推荐NVIDIA GTX 1060及以上显卡
- **CPU模式**: 自动使用多线程，核心数越多速度越快
- **内存要求**: 至少4GB可用内存

## 📊 输出结果

### 优化结果包含
- 最优买入价格
- 最优卖出价格
- 预期收益率
- 总盈利金额
- 最终资产价值

### 导出格式
- Excel文件 (.xlsx)
- CSV文件 (.csv) - 当Excel不可用时

## 🔧 故障排除

### 常见问题

1. **无法获取股票数据**
   - 检查网络连接
   - 确认股票代码正确
   - 等待一段时间后重试

2. **GPU加速不可用**
   - 安装CUDA工具包
   - 更新显卡驱动
   - 运行 `pip install numba[cuda]`

3. **内存不足**
   - 减少处理股票数量
   - 增加价格步长
   - 使用CPU模式

## 📈 算法说明

### 交易策略
- **买入条件**: 股价 ≤ 买入价格 且 资金充足
- **卖出条件**: 股价 ≥ 卖出价格 且 持有股票
- **交易单位**: 100股为单位
- **无杠杆**: 仅使用自有资金

### 优化算法
- **网格搜索**: 在价格范围内按步长测试所有组合
- **并行计算**: GPU/CPU并行处理提高效率
- **目标函数**: 最大化收益率

## 🤝 贡献指南

欢迎提交Issue和Pull Request来改进这个项目！

### 开发环境设置
```bash
git clone <repository-url>
cd gupiaoAnsy
pip install -r requirements.txt
```

## 📄 许可证

本项目仅供学习和研究使用，请遵守相关法律法规。

## ⚠️ 免责声明

- 本程序仅用于学习和研究目的
- 投资有风险，入市需谨慎
- 历史表现不代表未来收益
- 请勿用于实际投资决策

---

**最后更新**: 2025年9月7日
