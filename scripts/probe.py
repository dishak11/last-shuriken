import bpy, sys
print("VER", bpy.app.version_string)
p=bpy.context.preferences.addons['cycles'].preferences
for t in ('METAL','NONE'):
    try:
        p.compute_device_type=t; p.get_devices(); print("devtype",t,[ (d.name,d.type) for d in p.devices]); break
    except Exception as e: print(e)
import addon_utils
print([m.__name__ for m in addon_utils.modules() if 'sapling' in m.__name__.lower() or 'tree' in m.__name__.lower()])
