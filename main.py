import yaml
import matplotlib.pyplot as plt
from src.data_processor import DataProcessor
from src.hmm_model import RegimeHMM
from src.backtester import Backtester

def load_config(path="config.yaml"):
    with open(path, "r") as file:
        return yaml.safe_load(file)

def main():
    print("Loading configuration...")
    config = load_config()

    print("Fetching and processing data...")
    processor = DataProcessor(config)
    train_df, test_df = processor.fetch_and_engineer()

    print(f"Training HMM on {len(train_df)} days of in-sample data...")
    hmm = RegimeHMM(config)
    hmm.fit(train_df)

    print("Decoding Hidden States for Out-of-Sample data...")
    test_df['regime'] = hmm.predict(test_df)

    print("Running Backtest...")
    backtester = Backtester()
    results_df = backtester.run(test_df)
    metrics = backtester.calculate_metrics(results_df)

    print(f"Out-of-Sample Performance: {metrics}")

    # Quick Plot
    results_df[['cum_strategy', 'cum_bnh']].plot(title="HMM Strategy vs Buy & Hold (Out of Sample)")
    plt.show()

if __name__ == "__main__":
    main()