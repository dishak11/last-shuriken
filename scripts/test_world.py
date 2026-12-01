import sys, time; sys.path.insert(0, './scripts')
import importlib, lib, world
from lib import *
sc = reset(); setup_render(sc, samples=32, pct=50)
d = world.build(sc)
world.set_sun(d['sun'], 4.0)
d['sun'].data.energy = 3.0
w=d['world'].node_tree.nodes['WARM'].outputs[0].default_value = float(sys.argv[-1]) if sys.argv[-1].replace('.','').isdigit() else 0.0
cam = bpy.data.objects.new('Cam', bpy.data.cameras.new('Cam')); sc.collection.objects.link(cam); sc.camera = cam
cam.location = (1.2, -4.5, 1.3); cam.data.lens = 28
from mathutils import Vector
cam.rotation_euler = (Vector((0, 5, 0.8)) - cam.location).to_track_quat('-Z','Y').to_euler()
bpy.ops.wm.save_as_mainfile(filepath='./blend/world_test.blend')
t=time.time(); sc.render.filepath='./out/world_test.png'; bpy.ops.render.render(write_still=True); print('RENDER', time.time()-t)
