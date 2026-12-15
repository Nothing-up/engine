"""Self-contained Hugging Face Transformers implementation for Nothing Up Option C (4:1 GDN + NoPE) models."""

from .configuration_nothingup_gdn import NothingUpGDNConfig
from .modeling_nothingup_gdn import NothingUpGDNCache, NothingUpGDNForCausalLM

__all__ = ["NothingUpGDNConfig", "NothingUpGDNCache", "NothingUpGDNForCausalLM"]
