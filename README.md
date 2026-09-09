# StockMarketRegimeDetection: Unsupervised Regime Switching via Hidden Markov Models

A production-grade quantitative pipeline that uses statistical learning to dynamically identify market regimes (e.g., Bull/Low-Vol vs. Bear/High-Vol) without relying on lagging, arbitrary moving averages.

## 🧠 Quantitative Rationale

Traditional retail strategies rely on static thresholds or moving average crossovers, which suffer from severe lag and fail to capture the underlying state of the market. This project treats the stock market as a stochastic process governed by unobservable (latent) states. By identifying these states using a Hidden Markov Model (HMM), the strategy dynamically scales risk exposure, moving to cash during mathematically inferred crash regimes.

## 📐 Mathematical Framework

The system models the market using a discrete-time, continuous-observation Gaussian Hidden Markov Model.

**1. Latent States:** 
Let $S_t \in \{1, 2, \dots, K\}$ be the unobservable market regime at time $t$. The sequence of states follows a Markov chain dictated by a transition probability matrix:
$$\mathbf{P}_{ij} = P(S_t = j \mid S_{t-1} = i)$$

**2. Observations (Emissions):** 
At each time $t$, we observe a feature vector $X_t$ (comprising Log Returns and Realized Volatility). We assume these observations are drawn from a multivariate Gaussian distribution dependent on the current state:
$$X_t \mid S_t=k \sim \mathcal{N}(\mu_k, \Sigma_k)$$

**3. Optimization (Expectation-Maximization):** 
The model parameters (transition probabilities, means, and covariances) are estimated using the **Baum-Welch algorithm** to maximize the likelihood of the observed data. 

**4. Inference:** 
Out-of-sample regimes are decoded using the model's posterior probabilities to assign the most likely state to each trading day.

## 🛡️ Engineering Rigor: Solving Quant Pitfalls

This repository explicitly addresses common pitfalls that ruin amateur backtests:
*   **Look-Ahead Bias Elimination:** Features are engineered using strictly historical rolling windows. In the backtester, the predicted regime at time $t$ is applied to the returns at time $t+1$.
*   **Stationarity:** Models are trained strictly on stationary features (log returns and rolling standard deviation), never on absolute price levels.
*   **Label Switching Problem:** HMMs are initialized randomly, meaning "State 0" might be a bull market in one run and a bear market in the next. This codebase mathematically anchors the states by sorting the learned covariance matrices post-training, guaranteeing State 0 is always the lowest-variance regime.
*   **Strict Out-of-Sample Testing:** The system enforces a rigid temporal train/test split. The model never sees the test data during the Baum-Welch optimization phase.

## 🚀 Quick Start (Plug and Play)

**1. Clone and Install**
```bash
git clone [https://github.com/YourUsername/StockMarketRegimeDetection.git](https://github.com/YourUsername/StockMarketRegimeDetection.git)
cd StockMarketRegimeDetection
pip install -r requirements.txt