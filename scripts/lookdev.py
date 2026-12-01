import sys, time, math
sys.path.insert(0, './scripts')
from lib import *
import importlib
which = sys.argv[sys.argv.index('--')+1]
sc = reset(); setup_render(sc, samples=48, res=(900, 900))
sc.cycles.use_adaptive_sampling = True
mod = importlib.import_module(which)
rig, M = mod.build()
# simple lookdev: grey ground, sky gradient, key/fill/rim
bpy.ops.mesh.primitive_plane_add(size=20); g = bpy.context.active_object
gm, n = new_mat('LDground'); n.out(principled(n, **{'Base Color': hexc('#7a7f86'), 'Roughness': 0.8})); g.data.materials.append(gm)
w = bpy.data.worlds.new('W'); sc.world = w; w.use_nodes = True
w.node_tree.nodes['Background'].inputs[0].default_value = hexc('#a9b8cc', 1); w.node_tree.nodes['Background'].inputs[1].default_value = 0.6
def area(name, loc, energy, size, col):
    l = bpy.data.lights.new(name, 'AREA'); l.energy = energy; l.size = size; l.color = col
    o = bpy.data.objects.new(name, l); sc.collection.objects.link(o); o.location = loc
    o.rotation_euler = (Vector((0, 0, 0.45)) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
area('Key', (-1.4, -1.8, 1.6), 120, 1.0, hexc('#ffe2c4'))
area('Fill', (1.8, -1.2, 0.8), 30, 2.0, hexc('#c4d4ff'))
area('Rim', (0.8, 1.6, 1.4), 160, 0.6, hexc('#ffffff'))
cam = bpy.data.objects.new('Cam', bpy.data.cameras.new('Cam')); sc.collection.objects.link(cam); sc.camera = cam
cam.data.lens = 85
tgt_full = Vector((0, 0, 0.38 if which=='master' else 0.42)); tgt_face = Vector((0, -0.05, 0.57 if which=='master' else 0.64))
views = [('front', 0, 3.2, tgt_full), ('q34', 35, 3.2, tgt_full), ('side', 90, 3.2, tgt_full), ('back', 160, 3.2, tgt_full), ('face', 18, 1.25, tgt_face)]
bpy.ops.wm.save_as_mainfile(filepath=f'./blend/lookdev_{which}.blend')
for name, az, dist, tgt in views:
    a = math.radians(az)
    cam.location = tgt + Vector((math.sin(a) * dist, -math.cos(a) * dist, 0.12 * dist))
    cam.rotation_euler = (tgt - cam.location).to_track_quat('-Z', 'Y').to_euler()
    sc.render.filepath = f'./out/ld_{which}_{name}.png'
    t = time.time(); bpy.ops.render.render(write_still=True); print('RENDER', name, round(time.time() - t, 1))
