"""python -m aegis.models  -> print engine status"""
import json

from . import registry

print(json.dumps(registry.status(), indent=1))
