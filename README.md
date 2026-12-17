# PortAgent

PortAgent is a continuous target-weight portfolio allocation agent. It uses a pretrained large language model to generate daily portfolio weights and evaluates the resulting portfolio under a unified next-open execution environment.

## Project contents

```text
PortAgent/
├── portfolio_course.py             # Experiments 1–3 and portfolio backtest
├── llm_target_weight_policy.py     # LLM allocation policy and JSON validation
├── plot_course_portfolio.py        # Tables and figures from saved backtests
├── Stock_price/modelscope/
│   └── stock_prices.parquet        # Market data used by the experiments
└── results/                        # Saved outputs
```

The local market file contains daily OHLCV data used to construct the eight technical indicators. The code does not use financial news or FNSPID data.

## Market data setup

`stock_prices.parquet` is not included in this GitHub repository because it exceeds GitHub's 100 MB per-file limit. Download it from the [AI-ModelScope/yahoo-finance-data](https://modelscope.cn/datasets/AI-ModelScope/yahoo-finance-data) dataset, which contains historical stock prices sourced from Yahoo Finance.

Run the following commands from the `PortAgent` project root:

```bash
mkdir -p Stock_price/modelscope

curl -L --fail --retry 3 \
  "https://modelscope.cn/datasets/AI-ModelScope/yahoo-finance-data/resolve/master/data/stock_prices.parquet" \
  -o "Stock_price/modelscope/stock_prices.parquet"
```

The file must have exactly this name and location:

```text
PortAgent/
└── Stock_price/
    └── modelscope/
        └── stock_prices.parquet
```

`portfolio_course.py` reads this path directly, so no archive extraction, renaming, or code changes are needed after the download. The upstream dataset may be updated over time; use the same data snapshot when reproducing results exactly.

## Experiments

Experiment 1 compares PortAgent with PPO, DDPG, TD3, Equal Weight, Minimum Variance, and the DJIA benchmark on the 30-stock universe. Its default output directory is `results/experiment1`.

Experiment 2 compares DeepSeek, Kimi, and Qwen under the same DJIA portfolio task. The default output directories are `results/experiment2_kimi` and `results/experiment2_qwen`; DeepSeek uses the Experiment 1 directory.

Experiment 3 evaluates PortAgent, PPO, Equal Weight, and Buy and Hold on the six-asset universe. Its default output directory is `results/experiment3`.

All experiments use daily decisions, next-trading-day opening execution, long-only weights, no leverage, no short selling, and a 0.1% transaction fee. The default RL training budget is 100,000 steps with seed 42.

## Running the experiments

Run commands from this directory after activating the `fintech` environment.

```bash
# Experiment 1: RL and traditional baselines
python portfolio_course.py djia ppo ddpg td3 equal minvar index \
  --steps 100000 --seed 42

# Experiment 1: DeepSeek PortAgent
python portfolio_course.py djia llm --model deepseek-flash

# Experiment 2: LLM comparison
python portfolio_course.py djia llm --model kimi-k2.6
python portfolio_course.py djia llm --model qwen-plus

# Experiment 3: six-asset robustness
python portfolio_course.py six llm ppo equal hold \
  --model deepseek-flash --steps 100000 --seed 42

# Combine saved metrics and generate figures
python plot_course_portfolio.py
```

Existing completed runs are skipped when the corresponding `metrics.csv` file is present. Use a separate `--output` directory if a new run uses different data, model settings, or random seeds.

## API configuration

The LLM policy uses OpenAI-compatible APIs. For DeepSeek:

```bash
export LLM_MODEL=deepseek-flash
export LLM_BASE_URL=https://api.deepseek.com
export LLM_API_KEY=your_key
```

For Qwen, set `LLM_BASE_URL` to the compatible-mode endpoint and use the corresponding API key. For Kimi, set:

```bash
export MOONSHOT_API_KEY=your_key
```

Do not commit API keys or include them in result files.

## Output layout

Each method writes `equity.csv`, `decisions.csv`, and `metrics.csv` under its experiment directory. LLM runs also save `responses.jsonl`, which records the model response, token usage, and latency. The plotting script writes summary CSV files and figures to `results/figures`.

The DJIA index benchmark is retrieved from FRED when no local `--index-csv` file is supplied, so the index experiment requires network access unless a local CSV is provided.
