"""Model modules for stock market prediction.

Import models directly from their submodules:
    from models.deep_cnn import build_deep_cnn, train_deep_cnn
    from models.metrics import compute_metrics
"""

# Lazy imports — heavy dependencies (tensorflow, sklearn) are loaded
# only when a specific model module is imported directly.
# This keeps the GUI responsive at startup.
