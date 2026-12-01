"""Topology view for the README: cage quads (subdivision off) drawn with a wireframe shader."""
import bpy, sys, math
from mathutils import Vector
which = sys.argv[sys.argv.index('--') + 1]
sc = bpy.context.scene
sc.cycles.samples = 24
sc.render.resolution_x, sc.render.resolution_y = 900, 900
for ob in bpy.data.objects:
    for m in ob.modifiers:
        if m.type == 'SUBSURF':
            m.render_levels = 1
def flat(name, col, rough=0.6):
    m = bpy.data.materials.new(name); m.use_nodes = True
    p = [n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'][0]
    p.inputs['Base Color'].default_value = col; p.inputs['Roughness'].default_value = rough
    return m
base, line = flat('Clay', (0.78, 0.8, 0.83, 1)), flat('Edge', (0.03, 0.06, 0.14, 1), 0.4)
for ob in [o for o in bpy.data.objects if o.type == 'MESH' and o.name != 'Plane']:
    ob.data.materials.clear(); ob.data.materials.append(base)
    w = ob.copy(); w.data = ob.data.copy(); bpy.context.scene.collection.objects.link(w)
    w.data.materials.clear(); w.data.materials.append(line)
    for m in list(w.modifiers):
        if m.type == 'SUBSURF':
            w.modifiers.remove(m)
    wf = w.modifiers.new('Wire', 'WIREFRAME'); wf.thickness = 0.0011; wf.use_even_offset = True; wf.offset = 1.0
    if 'Armature' in w.modifiers:
        w.modifiers.move(len(w.modifiers) - 1, 0) if False else None
cam = sc.camera
tgt = Vector((0, 0, 0.42 if which == 'kiko' else 0.4))
cam.location = tgt + Vector((math.sin(0.5) * 2.6, -math.cos(0.5) * 2.6, 0.35))
cam.rotation_euler = (tgt - cam.location).to_track_quat('-Z', 'Y').to_euler()
sc.render.filepath = f'./out/wire_{which}.png'
bpy.ops.render.render(write_still=True)
