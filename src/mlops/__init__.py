"""End-to-end ML/MLOps pipeline demonstration.

Data validation, feature engineering, candidate training with local
experiment tracking, gated model promotion (champion/challenger), a
FastAPI prediction service with structured request logging, drift
monitoring (PSI/KS), and a local latency benchmark.

Primary data is the public UCI "Default of Credit Card Clients"
dataset; the only synthetic element is a clearly labeled simulated
covariate shift used to exercise drift monitoring. This is an
independent demonstration: no production deployment, client adoption,
or employer/partner data is claimed or used.
"""

__version__ = "1.0.0"
