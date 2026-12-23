try:
    from models.deep_models import CNN1D, CNN1D_LSTM_ATT, get_deep_model, DEEP_ARCHITECTURES
except ImportError:
    CNN1D, CNN1D_LSTM_ATT, get_deep_model, DEEP_ARCHITECTURES = None, None, None, {}

try:
    from models.shallow_models import get_shallow_models
except ImportError:
    get_shallow_models = None

from models.tri_modal_kan_mamba import (
    RefactoredTriModalModel,
    TriModalKANMambaModel,
    StreamlinedTriModalModel,
    CompactTriModalKANMamba,
    GeoMoETriModalModel,
    CompactGeoMoEModel,
    CompactGeoMoESoftTreeModel,
    MinimalGeoMoEModel,
    CommodityLoss,
    MultiTaskCommodityLoss,
    compose_hierarchical_probabilities
)

__all__ = [
    "RefactoredTriModalModel",
    "TriModalKANMambaModel",
    "StreamlinedTriModalModel",
    "CompactTriModalKANMamba",
    "GeoMoETriModalModel",
    "CompactGeoMoEModel",
    "CompactGeoMoESoftTreeModel",
    "MinimalGeoMoEModel",
    "CommodityLoss",
    "MultiTaskCommodityLoss",
    "compose_hierarchical_probabilities",
    "CNN1D",
    "CNN1D_LSTM_ATT",
    "get_deep_model",
    "DEEP_ARCHITECTURES",
    "get_shallow_models"
]
