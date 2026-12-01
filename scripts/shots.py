"""Second pass: per-frame simulation (scarf, shuriken, pat, target wobble), cameras with DOF, lighting/sunrise."""
import bpy, math
import numpy as np
from mathutils import Vector, Matrix, Quaternion
from lib import *
from anim import *
import world, fx
import film as F

SUNDIR = Vector((-0.17, 0.955, 0.25)).normalized()


def wmat(rig, bone):
    return rig.matrix_world @ rig.pose.bones[bone].matrix


# ===================================================================== target rig
def target_pivot():
    base = Vector((world.TARGET.x, world.TARGET.y + 0.12, world.ground_z(world.TARGET.x, world.TARGET.y) - 0.02))
    piv = bpy.data.objects.new('TargetPivot', None)
    coll('Props').objects.link(piv)
    piv.location = base
    bpy.context.view_layer.update()
    kids = [bpy.data.objects['Post'], bpy.data.objects['TargetDisc']]
    for o in bpy.data.objects:
        if o.name.startswith('Miss') and o.location.y < 6.7 and o.location.y > 6.2 and o.location.z > 0.1 and abs(o.location.x) < 0.4:
            kids.append(o)
    for o in kids:
        mw = o.matrix_world.copy()
        o.parent = piv
        o.matrix_parent_inverse = piv.matrix_world.inverted()
        o.matrix_world = mw
    return piv


def wobble(t):
    """Target post rocks back on the hit and settles (degrees about X)."""
    return 3.2 * spring(t, F.T_HIT, 2.2, 3.2) + 1.4 * (1 - math.exp(-30 * max(0, t - F.T_HIT))) * math.exp(-3 * max(0, t - F.T_HIT))


# ===================================================================== shuriken flight
def flight_s(t):
    """Progress along the flight path, cheated per shot (fast exit in S4, slow-motion in S5, arrival in S6)."""
    return pchip(t, [(F.T_RELEASE, 0.0), (9.6, 0.32), (9.99, 0.36), (10.0, 0.38), (10.999, 0.72), (11.0, 0.86), (F.T_HIT, 1.0)])


def spin_angle(t):
    if t < F.T_RELEASE:
        return 0.0
    if t < 10.0:
        return 34.0 * (t - F.T_RELEASE)
    if t < 11.0:
        return 34.0 * 0.75 + 7.0 * (t - 10.0)
    return 34.0 * 0.75 + 7.0 + 34.0 * (min(t, F.T_HIT) - 11.0)


# ===================================================================== scarf follow-through (verlet)
class Scarf:
    def __init__(self, rig, side):
        self.rig, self.side = rig, side
        self.names = [f'scarf{side}{k}' for k in range(6)]
        self.p = None
        self.pp = None

    def anchor(self):
        return wmat(self.rig, self.names[0]).translation.copy()

    def chain_rest(self):
        pts = [wmat(self.rig, n).translation for n in self.names]
        last = wmat(self.rig, self.names[-1]) @ Vector((0, self.rig.data.bones[self.names[-1]].length, 0))
        return [Vector(x) for x in pts] + [last]

    def step(self, dt, wind, colliders):
        if self.p is None:
            self.p = [np.array(x) for x in self.chain_rest()]
            self.pp = [x.copy() for x in self.p]
            self.L = [np.linalg.norm(self.p[k + 1] - self.p[k]) for k in range(6)]
        sub = 6
        h = dt / sub
        a0 = np.array(self.anchor())
        prev_anchor = self.p[0].copy()
        for s in range(sub):
            self.p[0] = prev_anchor + (a0 - prev_anchor) * (s + 1) / sub
            for k in range(1, 7):
                v = (self.p[k] - self.pp[k]) * 0.94
                self.pp[k] = self.p[k].copy()
                acc = np.array([0, 0, -9.81]) + wind * (0.6 + 0.4 * k / 6)
                self.p[k] = self.p[k] + v + acc * h * h
            for it in range(4):
                for k in range(6):
                    d = self.p[k + 1] - self.p[k]
                    ln = np.linalg.norm(d) + 1e-9
                    corr = d * (1 - self.L[k] / ln)
                    if k == 0:
                        self.p[k + 1] -= corr
                    else:
                        self.p[k] += corr * 0.5
                        self.p[k + 1] -= corr * 0.5
                for k in range(1, 7):
                    for c, r in colliders:
                        d = self.p[k] - c
                        ln = np.linalg.norm(d)
                        if ln < r:
                            self.p[k] = c + d / (ln + 1e-9) * r

    def apply(self, f):
        inv = self.rig.matrix_world.inverted()
        for k, n in enumerate(self.names):
            pb = self.rig.pose.bones[n]
            bpy.context.view_layer.update()
            cur = pb.matrix.copy()
            head_arm = cur.translation
            d = inv.to_3x3() @ Vector(self.p[k + 1] - self.p[k])
            yax = cur.to_3x3().col[1]
            q = yax.rotation_difference(d.normalized())
            R = q.to_matrix() @ cur.to_3x3()
            pb.matrix = Matrix.Translation(head_arm) @ R.to_4x4()
            bpy.context.view_layer.update()
            pb.keyframe_insert('rotation_euler', frame=f)


# ===================================================================== per-frame pass
def sim_pass(sc, kr, mr, E, hero, stand):
    piv = target_pivot()
    scarves = [Scarf(kr.ob, 'L'), Scarf(kr.ob, 'R')]
    hit_pos = Vector((world.TARGET_C.x + 0.01, world.TARGET_C.y - 0.125, world.TARGET_C.z + 0.01))
    rel = None
    pat_from = None
    for f in range(1, FRAMES + 1):
        t = (f - 1) / FPS
        sc.frame_set(f)
        # --- target wobble
        piv.rotation_euler = (-wobble(t) * F.D2R, 0, 0)
        piv.keyframe_insert('rotation_euler', frame=f)
        bpy.context.view_layer.update()
        # --- master pat (overrides crossed-arm key for the right hand from 18.7)
        if t >= 18.6:
            head = wmat(kr.ob, 'head')
            top = head @ Vector((0, kr.ob.data.bones['head'].length + 0.01, 0))
            mpos = mr.ob.matrix_world.translation
            toward = (mpos - top); toward.z = 0; toward.normalize()
            target = top + toward * 0.07 + Vector((0, 0, 0.045))
            pats = sum(0.022 * math.sin(math.pi * min(max((t - tp) / 0.26, 0), 1)) for tp in (18.88, 19.2))
            target.z += pats
            if pat_from is None:
                pat_from = E['MhandR'].location.copy()
            u = ease5(ramp(t, 18.6, 18.92, lambda x: x))
            E['MhandR'].location = pat_from.lerp(target, u) + Vector((0, 0, 0.06 * math.sin(math.pi * u)))
            E['MhandR'].keyframe_insert('location', frame=f)
            bpy.context.view_layer.update()
        # --- scarf
        sp = wmat(kr.ob, 'spine')
        chest = sp @ Vector((0, 0.05, 0))
        hips = wmat(kr.ob, 'hips').translation
        cols = [(np.array(chest), 0.155), (np.array(hips) + np.array([0, 0, 0.04]), 0.15),
                (np.array(wmat(kr.ob, 'head') @ Vector((0, 0.14, 0))), 0.2)]
        gust = 1.8 * ramp(t, 17.4, 17.8) * (1 - 0.5 * ramp(t, 19, 20.5))
        wind = np.array([0.6 + KN(t) * 0.5 - 3.0 * gust, -0.3 - 1.5 * gust, 0.2 * gust])
        for s in scarves:
            s.step(1 / FPS, wind, cols)
            s.apply(f)
        # --- hero shuriken
        hm = wmat(kr.ob, 'hand.R')
        if t < F.T_RELEASE:
            M = hm @ Matrix.Translation((0.0, 0.055, -0.012)) @ Matrix.Rotation(math.pi / 2, 4, 'X') @ Matrix.Rotation(0.4, 4, 'Z')
            hero.location = M.translation
            hero.rotation_quaternion = M.to_quaternion()
            rel = (M.translation.copy(), M.to_quaternion())
        else:
            p0 = rel[0]
            s = flight_s(t)
            mid = (p0 + hit_pos) / 2 + Vector((0, 0, 0.12))
            pos = (1 - s) ** 2 * p0 + 2 * (1 - s) * s * mid + s * s * hit_pos
            spin = Quaternion(Vector((0.08, -0.12, 1)).normalized(), -spin_angle(t))
            if t >= F.T_HIT:
                # embedded: one point in the straw; rides the wobble
                q = Quaternion(Vector((1, 0, 0)), 0.35) @ Quaternion(Vector((0, 0, 1)), 0.785 + 0.3)
                M = Matrix.Translation(piv.location) @ piv.rotation_euler.to_matrix().to_4x4() @ Matrix.Translation(hit_pos + Vector((0, -0.035, 0)) - piv.location) @ q.to_matrix().to_4x4()
                hero.location = M.translation
                hero.rotation_quaternion = M.to_quaternion()
            else:
                hero.location = pos
                hero.rotation_quaternion = spin
        hero.keyframe_insert('location', frame=f)
        hero.keyframe_insert('rotation_quaternion', frame=f)
    fx.straw_bits(hit_pos, F.T_HIT)
    for ob in bpy.data.objects:
        ad = ob.animation_data
        if ad and ad.action:
            F.set_linear(ad.action)


KN = Noise1(41, f0=0.3, f1=1.2)


# ===================================================================== cameras
def cam_plan(name, t, kr, mr, hero):
    """Returns (pos, target, lens, fstop, focus_point) for a shot at time t."""
    K = kr.ob.matrix_world.translation
    kh = wmat(kr.ob, 'head') @ Vector((0, 0.15, 0))   # head centre
    mh = wmat(mr.ob, 'head') @ Vector((0, 0.14, -0.02))
    mfwd = Vector((math.sin(F.M_YAW), -math.cos(F.M_YAW), 0))
    mleft = Vector((math.cos(F.M_YAW), math.sin(F.M_YAW), 0))
    hn = Noise1(hash(name) % 1000, f0=0.15, f1=0.6)
    drift = Vector((hn(t), hn(t + 3), hn(t + 7))) * 0.004
    u = lambda a, b: ramp(t, a, b, ease)
    if name == 'S1':
        a = u(0.0, 3.5)
        pos = Vector((0.85, -3.7, 0.95)).lerp(Vector((0.55, -2.55, 0.82)), a)
        return pos + drift, Vector((-0.25, 4.0, 0.78)), 30, 5.6, kh
    if name == 'S2':
        a = u(3.5, 5.5)
        hands = wmat(kr.ob, 'hand.R').translation.lerp(wmat(kr.ob, 'hand.L').translation, 0.5)
        pos = Vector((0.2, 1.75, 0.3)).lerp(Vector((0.16, 1.55, 0.3)), a) + Vector((0, 0, K.z))
        tgt = hands.lerp(kh, 0.5 + 0.1 * u(4.6, 5.1))
        focus = hands.lerp(kh, u(4.62, 4.98))
        return pos + drift * 0.6, tgt, 55, 2.0, focus
    if name == 'S3':
        a = u(5.5, 7.25)
        pos = mh + mfwd * 1.5 + mleft * 0.4 + Vector((0, 0, -0.03)) - mfwd * 0.15 * a
        return pos + drift, mh + Vector((0, 0, -0.1)), 40, 2.8, mh + mfwd * 0.15
    if name == 'S4':
        a = u(7.25, 10.0)
        pos = Vector((1.75, 1.5, 0.55)).lerp(Vector((1.6, 1.4, 0.52)), a) + Vector((0, 0, K.z))
        tgt = Vector((0.0, 0.45, 0.45 + K.z))
        return pos + drift, tgt, 30, 4.0, kh
    if name == 'S5':
        hp = hero.matrix_world.translation
        side = Vector((0.36, -0.22, 0.05))
        return hp + side + drift * 0.5, hp + Vector((0, 0.15, 0)), 50, 2.8, hp
    if name == 'S6':
        a = u(11.0, 12.75)
        pos = Vector((-0.85, 4.35, 0.98)).lerp(Vector((-0.8, 4.5, 0.97)), a)
        tgt = Vector((0.05, 6.3, 1.12))
        shake = 0.006 * max(0, spring(t, F.T_HIT, 6, 9))
        return pos + drift + Vector((shake, 0, shake)), tgt, 48, 3.5, Vector(world.TARGET_C)
    if name == 'S7':
        a = u(12.75, 15.0)
        root = wmat(kr.ob, 'root').translation
        follow = max(0.0, root.z - K.z) * 0.45
        pos = Vector((0.28, 2.05, 0.5 + K.z)).lerp(Vector((0.22, 1.9, 0.5 + K.z)), a)
        tgt = Vector((0.0, 0.3, 0.52 + K.z + follow))
        return pos + drift, tgt, 28, 3.5, kh
    if name == 'S8':
        a = u(15.0, 17.25)
        pos = mh + mfwd * 1.3 + mleft * 0.75 + Vector((0, 0, -0.01)) - (mfwd * 0.12) * a
        return pos + drift, mh + Vector((0, 0, -0.08)), 42, 2.2, mh + mfwd * 0.12
    if name == 'S10':
        a = u(18.75, 20.5)
        mid = kh.lerp(mh, 0.5) + Vector((0, 0, -0.08))
        perp = Vector((0.146, -0.989, 0))
        pos = mh - mfwd * 0.3 + perp * 1.25 + Vector((0, 0, 0.2)) + (kh - mh) * 0.1 * a
        tgt = kh.lerp(mh, 0.3) + Vector((0, 0, 0.0))
        return pos + drift, tgt, 40, 2.8, kh
    # S9
    a = u(17.25, 18.75)
    pos = Vector((2.9, -2.6, 1.45)).lerp(Vector((2.55, -2.05, 1.32)), a)
    tgt = Vector((-1.3, 2.4, 0.55)).lerp(Vector((-1.6, 2.6, 0.6)), a)
    return pos + drift, tgt, 30, 5.6, Vector((-2.0, 2.9, 0.7))


def cameras(sc, kr, mr, hero):
    C = coll('Cameras')
    for name, a, b in F.SHOTS:
        cd = bpy.data.cameras.new(name)
        cd.sensor_width = 36
        cd.dof.use_dof = True
        cam = bpy.data.objects.new(name, cd)
        C.objects.link(cam)
        fo = bpy.data.objects.new(name + '_focus', None)
        C.objects.link(fo)
        cd.dof.focus_object = fo
        f0, f1 = int(round(T(a))) - 1, int(round(T(b))) + 1
        for f in range(max(1, f0), min(FRAMES, f1) + 1):
            t = (f - 1) / FPS
            sc.frame_set(f)
            pos, tgt, lens, fstop, focus = cam_plan(name, t, kr, mr, hero)
            cam.location = pos
            cam.rotation_euler = (tgt - pos).to_track_quat('-Z', 'Y').to_euler()
            cam.keyframe_insert('location', frame=f)
            cam.keyframe_insert('rotation_euler', frame=f)
            cd.lens = lens
            cd.keyframe_insert('lens', frame=f)
            cd.dof.aperture_fstop = fstop
            cd.dof.keyframe_insert('aperture_fstop', frame=f)
            fo.location = focus
            fo.keyframe_insert('location', frame=f)
        mk = sc.timeline_markers.new(name, frame=int(round(T(a))))
        mk.camera = cam
        if name == 'S1':
            sc.camera = cam
    for ob in bpy.data.objects:
        if ob.animation_data and ob.animation_data.action:
            F.set_linear(ob.animation_data.action)
    for cd in bpy.data.cameras:
        if cd.animation_data and cd.animation_data.action:
            F.set_linear(cd.animation_data.action)


# ===================================================================== lighting + sunrise
def warm_curve(t):
    return ramp(t, F.T_SUN, F.T_SUN + 1.4, ease)


def lights(sc, W):
    sun = W['sun']
    sun.rotation_euler = (-SUNDIR).to_track_quat('-Z', 'Y').to_euler()
    sky = W['world'].node_tree.nodes['SUNDIR']
    sky.inputs[0].default_value, sky.inputs[1].default_value, sky.inputs[2].default_value = SUNDIR
    C = coll('Lights')

    def area(name, loc, aim, size, col, shape='DISK'):
        l = bpy.data.lights.new(name, 'AREA')
        l.shape = shape
        l.size = size
        l.color = col
        o = bpy.data.objects.new(name, l)
        C.objects.link(o)
        o.location = loc
        o.rotation_euler = (Vector(aim) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
        o.visible_camera = False
        o.visible_glossy = False
        o.visible_volume_scatter = False
        return o
    rim = area('DawnRim', (-1.0, 12.0, 3.0), (0, 2.5, 0.6), 7.0, hexc('#f2c6c0'))
    fill = area('SkyFill', (3.0, -3.5, 4.0), (0, 1.5, 0.5), 8.0, hexc('#9fb6e0'))
    face = area('FaceFill', (0.9, 1.6, 1.1), (0, 0.3, 0.6), 0.8, hexc('#cfdcff'))
    mface = area('MasterFill', (-1.2, 3.8, 1.5), (-2.7, 3.1, 1.0), 1.0, hexc('#d6e0ff'))
    bg = W['world'].node_tree.nodes['BG']
    nodes_warm = []
    for m in list(bpy.data.materials) + [W['world']]:
        if m.node_tree:
            nodes_warm += [nd for nd in m.node_tree.nodes if nd.name.startswith('WARM')]
    vol = bpy.data.materials['Atmos'].node_tree.nodes['VOL']
    for f in range(1, FRAMES + 1):
        t = (f - 1) / FPS
        w = warm_curve(t)
        shot = F.shot_at(t)
        sun.data.energy = 5.5 * w
        sun.data.keyframe_insert('energy', frame=f)
        for nd in nodes_warm:
            nd.outputs[0].default_value = w
            nd.outputs[0].keyframe_insert('default_value', frame=f)
        bg.inputs[1].default_value = 1.15 + 0.3 * w
        bg.inputs[1].keyframe_insert('default_value', frame=f)
        rim.data.energy = 900 * (1 - 0.8 * w)
        rim.data.keyframe_insert('energy', frame=f)
        fill.data.energy = 260 * (1 - 0.5 * w)
        fill.data.keyframe_insert('energy', frame=f)
        fill.data.color = hexc('#9fb6e0') if w < 0.5 else hexc('#c9d6f0')
        face.data.energy = {'S2': 6, 'S4': 5, 'S7': 5}.get(shot, 0) * (1 - 0.3 * w)
        face.data.keyframe_insert('energy', frame=f)
        mface.data.energy = {'S3': 10, 'S8': 6, 'S9': 0}.get(shot, 0)
        mface.data.keyframe_insert('energy', frame=f)
        vol.inputs['Density'].default_value = 0.035 - 0.012 * w
        vol.inputs['Density'].keyframe_insert('default_value', frame=f)
    for idb in list(bpy.data.lights) + list(bpy.data.materials) + list(bpy.data.worlds):
        ad = idb.animation_data if hasattr(idb, 'animation_data') else None
        nt = getattr(idb, 'node_tree', None)
        for a in (ad, nt.animation_data if nt else None):
            if a and a.action:
                F.set_linear(a.action)


def setup(sc, W, kr, mr, mpos, E, hero, stand):
    sim_pass(sc, kr, mr, E, hero, stand)
    fx.petals()
    cameras(sc, kr, mr, hero)
    lights(sc, W)
