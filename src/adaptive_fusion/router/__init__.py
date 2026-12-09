"""GMM-based fusion router (bukan ``FusionModule``): memilih model fusion terlatih per sampel."""

from adaptive_fusion.router import gmm as gmm  # noqa: F401  (mendaftarkan featurizer "gmm")
from adaptive_fusion.router import mlp as mlp  # noqa: F401  (mendaftarkan head "mlp")
from adaptive_fusion.router.labels import FUSION_METHODS, router_labels, true_class_confidence

__all__ = ["FUSION_METHODS", "router_labels", "true_class_confidence"]
