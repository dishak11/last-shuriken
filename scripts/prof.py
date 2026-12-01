import bpy, time, sys
sc = bpy.context.scene
f = int(sys.argv[sys.argv.index('--')+1]); variant = sys.argv[sys.argv.index('--')+2]
sc.cycles.samples = 24
sc.frame_set(f)
if variant == 'novol': bpy.data.objects['Atmos'].hide_render = True
if variant == 'nohair':
    for o in bpy.data.objects:
        if o.type == 'CURVES': o.hide_render = True
if variant == 'nograss': bpy.data.objects['Terrain'].modifiers['Grass'].show_render = False
if variant == 'nomb': sc.render.use_motion_blur = False
if variant == 'nosss':
    for m in bpy.data.materials:
        for n in (m.node_tree.nodes if m.node_tree else []):
            if n.type == 'BSDF_PRINCIPLED': n.inputs['Subsurface Weight'].default_value = 0
sc.render.filepath = '/tmp/x.png'
bpy.ops.render.render(write_still=False)   # warm
t = time.time(); bpy.ops.render.render(write_still=False); print('TIME', variant, f, round(time.time()-t, 1))
