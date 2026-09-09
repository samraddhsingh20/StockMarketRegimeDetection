import numpy as np
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

class RegimeHMM:
    def __init__(self, config):
        self.n_states = config['model']['n_states']
        self.model = GaussianHMM(
            n_components=self.n_states, 
            covariance_type=config['model']['covariance_type'], 
            n_iter=config['model']['n_iterations'],
            random_state=config['model']['random_state']
        )
        self.scaler = StandardScaler()
        self.feature_cols = ['log_return', 'volatility']

    def _extract_features(self, df):
        return df[self.feature_cols].values

    def fit(self, train_df):
        X_train = self._extract_features(train_df)
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        self.model.fit(X_train_scaled)
        
        # FIX LABEL SWITCHING: Sort states by variance (volatility)
        # Assuming volatility is the second feature (index 1)
        variances = np.array([np.diag(self.model.covars_[i])[1] for i in range(self.n_states)])
        sorted_indices = np.argsort(variances)
        
        # Reorder model parameters so State 0 is ALWAYS low-volatility
        self.model.means_ = self.model.means_[sorted_indices]
        self.model.covars_ = self.model.covars_[sorted_indices]
        self.model.transmat_ = self.model.transmat_[sorted_indices][:, sorted_indices]
        self.model.startprob_ = self.model.startprob_[sorted_indices]

    def predict(self, df):
        X = self._extract_features(df)
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)