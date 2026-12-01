import bpy, sys
from mathutils import Vector
sc = bpy.context.scene
sc.render.resolution_percentage = 30; sc.cycles.samples = 8; sc.render.use_motion_blur = False
sc.render.image_settings.file_format = 'JPEG'
cam = bpy.data.objects.new('Chk', bpy.data.cameras.new('Chk')); sc.collection.objects.link(cam); cam.data.lens = 35
cam.data.dof.use_dof = False
frames = [int(x) for x in sys.argv[sys.argv.index('--')+1].split(',')]
for f in frames:
    sc.frame_set(f)
    for m in sc.timeline_markers: m.camera = cam
    sc.camera = cam
    cam.location = Vector((1.4, 0.4, 0.6)); tgt = Vector((0, 0.3, 0.45))
    cam.rotation_euler = (tgt - cam.location).to_track_quat('-Z', 'Y').to_euler()
    sc.render.filepath = f'./out/kchk/{f}.jpg'
    bpy.ops.render.render(write_still=True)
    print('HAND', f, [round(x,3) for x in bpy.data.objects['K_IK_hand.R'].matrix_world.translation], [round(x,3) for x in (bpy.data.objects['KikoRig'].matrix_world @ bpy.data.objects['KikoRig'].pose.bones['hand.R'].head)])
