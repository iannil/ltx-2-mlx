"""Gemma text encoders — language models, feature extractor, and embeddings connector.

Carries the Gemma 3 tower used by the 2.3 packs (``GemmaLanguageModel``, loaded
through ``mlx-lm``) and the Gemma 4 tower the 2.5 packs ship themselves
(``gemma4.py`` / ``gemma4_config.py`` / ``encoders/gemma4_encoder.py``).
``select_text_encoder()`` picks the right one for a checkpoint.
"""

from ltx_core_mlx.text_encoders.gemma.embeddings_connector import Embeddings1DConnector
from ltx_core_mlx.text_encoders.gemma.encoders.base_encoder import GemmaLanguageModel
from ltx_core_mlx.text_encoders.gemma.feature_extractor import GemmaFeaturesExtractorV2

__all__ = [
    "Embeddings1DConnector",
    "GemmaFeaturesExtractorV2",
    "GemmaLanguageModel",
]
