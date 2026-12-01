import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = 'CYCLES'; sc.cycles.samples = 64; sc.cycles.device = 'CPU'
sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
sc.render.film_transparent = True
sc.view_settings.view_transform = 'Standard'
f = bpy.data.fonts.load('/System/Library/Fonts/Supplemental/Didot.ttc')
cu = bpy.data.curves.new('T', 'FONT'); cu.body = 'The Last Shuriken'; cu.font = f; cu.align_x = 'CENTER'; cu.align_y = 'CENTER'; cu.size = 1.0
ob = bpy.data.objects.new('T', cu); sc.collection.objects.link(ob); ob.location = (0, 2.6, 0)
m = bpy.data.materials.new('E'); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
em = nt.nodes.new('ShaderNodeEmission'); em.inputs[0].default_value = (1.0, 0.95, 0.88, 1); em.inputs[1].default_value = 1.0
o = nt.nodes.new('ShaderNodeOutputMaterial'); nt.links.new(em.outputs[0], o.inputs[0]); cu.materials.append(m)
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()
ev = ob.evaluated_get(dg)
xs = [v[0] for v in ev.bound_box]
ob.location.x -= (min(xs) + max(xs)) / 2
cam = bpy.data.objects.new('C', bpy.data.cameras.new('C')); sc.collection.objects.link(cam); sc.camera = cam
cam.data.type = 'ORTHO'; cam.data.ortho_scale = 16; cam.location = (0, 0, 10)
sc.render.filepath = './out/title.png'
sc.render.image_settings.file_format = 'PNG'; sc.render.image_settings.color_mode = 'RGBA'
bpy.ops.render.render(write_still=True)
