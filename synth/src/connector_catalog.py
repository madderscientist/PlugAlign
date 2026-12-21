"""Single source of dimensions for the Blender builders and the offline sampler."""
from connector_spec import Spec
import power_connectors
import data_connectors
import industrial_connectors
import audio_connectors
import optical
import pin_key

# No pin polarity on a two-flat-blade plug. 180 degrees is equivalent even
# though the extra Type I slots below it break the symmetry of the strip.
SPECS = {
    'GB2099_CN': Spec('GB2099_CN', 16, 19, 44, 'cn_strip wall', thickness=19, symmetry=2),
}

# Modules are imported without bpy, so recipe enumeration works in stock Python.
BUILDERS = {}


def register(module):
    for name, spec in module.SPECS.items():
        if name in SPECS:
            raise ValueError(f'Duplicate connector {name}')
        SPECS[name] = spec
        BUILDERS[name] = module.build


for module in (power_connectors, data_connectors, industrial_connectors, audio_connectors, optical, pin_key):
    register(module)
