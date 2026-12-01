import bpy, math
fixed = 0
for name in [m.name for m in bpy.context.scene.timeline_markers]:
    cam = bpy.data.objects[name]
    act = cam.animation_data.action
    try:
        fcs = list(act.fcurves)
    except AttributeError:
        fcs = [fc for l in act.layers for s in l.strips for cb in s.channelbags for fc in cb.fcurves]
    for fc in fcs:
        if fc.data_path != 'rotation_euler':
            continue
        kps = sorted(fc.keyframe_points, key=lambda k: k.co[0])
        prev = None
        for kp in kps:
            v = kp.co[1]
            if prev is not None:
                while v - prev > math.pi: v -= 2 * math.pi; fixed += 1
                while v - prev < -math.pi: v += 2 * math.pi; fixed += 1
            kp.co[1] = v; kp.handle_left[1] = v; kp.handle_right[1] = v
            prev = v
        fc.update()
print('UNWRAPPED', fixed)
bpy.ops.wm.save_mainfile()
