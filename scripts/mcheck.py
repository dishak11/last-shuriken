import bpy, math
from mathutils import Vector
sc = bpy.context.scene
sc.render.resolution_percentage = 50; sc.cycles.samples = 16
sc.render.image_settings.file_format = 'JPEG'
cam = bpy.data.objects.new('Chk', bpy.data.cameras.new('Chk')); sc.collection.objects.link(cam)
cam.data.lens = 50
rig = bpy.data.objects['MasterRig']
for f in (160, 466):
    sc.frame_set(f)
    for m in sc.timeline_markers: m.camera = cam
    sc.camera = cam
    h = rig.matrix_world @ Vector((0, -0.3, 0.45))
    fwd = rig.matrix_world.to_3x3() @ Vector((0, -1, 0))
    cam.location = h + fwd * 1.8 + Vector((0, 0, 0.2))
    cam.rotation_euler = (h - cam.location).to_track_quat('-Z', 'Y').to_euler()
    sc.render.filepath = f'./out/mchk_{f}.jpg'
    bpy.ops.render.render(write_still=True)
