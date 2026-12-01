"""Final render settings tuned for the 3-hour budget; resumable (skips frames already on disk)."""
import bpy
sc = bpy.context.scene
c = sc.cycles
c.samples = 16
c.adaptive_threshold = 0.035
c.adaptive_min_samples = 8
c.max_bounces, c.diffuse_bounces, c.glossy_bounces = 6, 2, 2
c.transmission_bounces, c.volume_bounces, c.transparent_max_bounces = 4, 0, 8
c.sample_clamp_indirect = 3.0
try:
    sc.cycles_curves.shape = 'RIBBONS'
    sc.cycles_curves.subdivisions = 2
except Exception as e:
    print('curves', e)
try:
    c.use_light_tree = True
except Exception:
    pass
sc.render.resolution_percentage = 100
sc.render.use_persistent_data = True
sc.render.use_overwrite = False
sc.render.use_placeholder = True
sc.render.filepath = './out/frames/'
sc.render.image_settings.file_format = 'PNG'
sc.render.image_settings.color_depth = '16'

# volumetric mist only where light shafts read (wide/atmospheric shots); close-ups use closed-form haze
atm = bpy.data.objects['Atmos']
close = {'S2', 'S3', 'S8', 'S10'}
marks = sorted([(m.frame, m.name) for m in sc.timeline_markers])
def shot_of(f):
    cur = marks[0][1]
    for fr, n in marks:
        if f >= fr:
            cur = n
    return cur
for f in range(sc.frame_start, sc.frame_end + 1):
    atm.hide_render = shot_of(f) in close
    atm.keyframe_insert('hide_render', frame=f)
