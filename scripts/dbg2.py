import bpy
from mathutils import Vector
sc = bpy.context.scene
for f in (430, 470):
    sc.frame_set(f)
    M = bpy.data.objects['MasterRig']; K = bpy.data.objects['KikoRig']; C = bpy.data.objects['S10']
    mf = M.matrix_world.to_3x3() @ Vector((0,-1,0)); kf = K.matrix_world.to_3x3() @ Vector((0,-1,0))
    kh = K.matrix_world @ K.pose.bones['head'].matrix @ Vector((0,0.15,0))
    mh = M.matrix_world @ M.pose.bones['head'].matrix @ Vector((0,0.14,0))
    khf = (K.matrix_world @ K.pose.bones['head'].matrix).to_3x3() @ Vector((0,0,1))
    print(f, 'Mpos', M.location[:], 'Mfwd', tuple(round(x,2) for x in mf), 'Kpos', tuple(round(x,2) for x in K.location), 'Kfwd', tuple(round(x,2) for x in kf), 'KheadFace', tuple(round(x,2) for x in khf), 'kh', tuple(round(x,2) for x in kh), 'mh', tuple(round(x,2) for x in mh), 'cam', tuple(round(x,2) for x in C.location))
