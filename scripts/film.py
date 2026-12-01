"""Assemble the film: world + characters + IK + choreography + cameras + light keys. Saves blend/film.blend."""
import sys, math, time
sys.path.insert(0, './scripts')
import bpy
import numpy as np
from mathutils import Vector, Matrix, Euler, Quaternion
from lib import *
from anim import *
import world, kiko, master, fx

D2R = math.pi / 180
SHOTS = [  # name, start s, end s
    ('S1', 0.00, 3.50), ('S2', 3.50, 5.50), ('S3', 5.50, 7.25), ('S4', 7.25, 10.00), ('S5', 10.00, 11.00),
    ('S6', 11.00, 12.75), ('S7', 12.75, 15.00), ('S8', 15.00, 17.25), ('S9', 17.25, 18.75), ('S10', 18.75, 20.50)]
T_RELEASE, T_HIT, T_SUN = 9.25, 11.25, 11.90

K_POS = Vector((0.0, 0.3, 0.0))
K_YAW = math.pi
M_YAW = 1.717


def shot_at(t):
    for n, a, b in SHOTS:
        if a <= t < b:
            return n
    return SHOTS[-1][0]


# ===================================================================== placement helpers
def char_matrix(pos, yaw):
    return Matrix.Translation(pos) @ Matrix.Rotation(yaw, 4, 'Z')


def empty(name, size=0.03, coll_=None):
    e = bpy.data.objects.new(name, None)
    e.empty_display_size = size
    (coll_ or bpy.context.scene.collection).objects.link(e)
    return e


def add_ik(rig, bone, target, pole, chain=2, pole_angle=-90):
    c = rig.pose.bones[bone].constraints.new('IK')
    c.target = target
    c.pole_target = pole
    c.chain_count = chain
    c.pole_angle = pole_angle * D2R
    return c


def key_obj(ob, f, loc=None, rot=None):
    if loc is not None:
        ob.location = loc
        ob.keyframe_insert('location', frame=f)
    if rot is not None:
        ob.rotation_euler = rot
        ob.keyframe_insert('rotation_euler', frame=f)


def key_bone(rig, name, f, rot=None, loc=None, scale=None):
    pb = rig.pose.bones[name]
    if rot is not None:
        pb.rotation_euler = [r * D2R for r in rot]
        pb.keyframe_insert('rotation_euler', frame=f)
    if loc is not None:
        pb.location = loc
        pb.keyframe_insert('location', frame=f)
    if scale is not None:
        pb.scale = scale
        pb.keyframe_insert('scale', frame=f)


def up_loc(v):
    """model-local offset (x, y, z) -> pose location for a bone that points up (+Z): X=X, Y=up, Z=-Y."""
    return (v[0], v[2], -v[1])


# ===================================================================== Kiko choreography
KN = Noise1(3, f0=0.25, f1=0.6)       # breathing / sway
KT = Noise1(5, n=8, f0=6.0, f1=11.0)  # nervous tremble


def k_rest_hands():
    return np.array([-0.032, -0.155, 0.325]), np.array([0.034, -0.15, 0.315])


def kiko_pose(t):
    """Returns dict of channels in model-local space (Kiko faces -Y locally)."""
    P = {}
    # ---------------- root offset (crouch/jump) and torso
    P['root'] = pchip(t, [
        (0, (0, 0, 0)), (4.5, (0, 0, 0)), (4.6, (0, 0, 0.006)), (4.9, (0, 0, 0)),
        (6.0, (0, 0, 0)), (6.8, (0, 0.0, -0.012)),
        (8.2, (0, 0.0, -0.012)), (8.95, (0, 0.025, -0.05)), (9.1, (0, 0.028, -0.052)),
        (9.25, (0, -0.03, -0.012)), (9.5, (0, -0.04, -0.032)), (10.2, (0, -0.02, -0.018)),
        (11.25, (0, -0.02, -0.018)), (11.35, (0, -0.02, -0.03)), (11.8, (0, -0.02, -0.016)),
        (12.4, (0, 0, -0.004)), (13.7, (0, 0, -0.004)), (14.0, (0, 0, -0.075)),
        (14.08, (0, 0, -0.02)), (14.3, (0, 0, 0.27)), (14.36, (0, 0, 0.27)), (14.6, (0, 0, -0.06)),
        (14.72, (0, 0, -0.035)), (14.95, (0, 0, 0.0)),
        (15.4, (0, 0, -0.03)), (15.55, (0, 0, 0.09)), (15.75, (0, 0, -0.025)), (16.0, (0, 0, 0)),
        (17.4, (0, 0, 0))])
    P['spine'] = pchip(t, [
        (0, (2, 0, 0)), (3.6, (6, 0, 0)), (4.6, (3, 0, 0)), (5.2, (2, 0, 0)), (6.8, (4, 0, 0)),
        (8.2, (5, 0, 0)), (8.95, (-6, -22, 4)), (9.12, (-7, -24, 4)), (9.25, (14, 14, 0)), (9.5, (20, 24, -2)),
        (10.2, (8, -6, 0)), (12.3, (4, -4, 0)), (12.8, (3, 0, 0)), (13.0, (-2, 0, 0)), (13.7, (2, 0, 0)),
        (14.0, (16, 0, 0)), (14.25, (-12, 0, 0)), (14.6, (14, 0, 0)), (14.95, (0, 0, 0)), (15.5, (4, 0, 0)),
        (15.6, (-8, 0, 0)), (16.0, (2, 0, 0))])
    P['hips'] = pchip(t, [(0, (0, 0, 0)), (8.2, (0, 0, 0)), (8.95, (0, -10, 0)), (9.25, (0, 8, 0)), (9.5, (0, 12, 0)),
                          (10.2, (0, 5, 0)), (12.8, (0, 0, 0))])
    head = pchip(t, [
        (0, (-4, 0, 0)), (3.5, (-4, 0, 0)), (3.8, (13, 0, 2)), (4.6, (14, 0, 2)), (4.95, (-3, 0, 0)), (5.4, (-5, 0, 0)),
        (8.2, (-6, 0, 0)), (8.95, (-4, 20, -3)), (9.25, (-10, -10, 0)), (9.5, (-16, -18, 0)), (10.2, (-6, -6, 0)),
        (11.25, (-4, -3, 0)), (12.3, (-3, 2, 0)), (12.75, (-2, 0, 0)), (13.0, (-6, 0, 7)), (13.4, (-6, 0, 7)),
        (13.55, (-4, 0, -5)), (13.7, (-2, 0, 0)), (14.0, (8, 0, 0)), (14.3, (-14, 0, 0)), (14.6, (6, 0, 0)), (14.95, (-4, 0, 3)),
        (17.4, (-4, 0, 3))])
    P['neck'] = tuple(np.array(head) * 0.35)
    P['head'] = tuple(np.array(head) * 0.65)
    # ---------------- hands (IK targets) + poles
    rR, rL = k_rest_hands()
    tremble = 0.0025 * (1 - ramp(t, 4.55, 4.7)) * ramp(t, 3.4, 3.7)
    tr = np.array([KT(t), KT(t + 3.1), KT(t + 7.7)]) * tremble
    hR = pchip(t, [
        (0, rR), (4.5, rR), (4.6, rR + (0.006, -0.004, 0.006)), (5.0, rR + (0.004, -0.004, 0.004)),
        (6.0, rR + (0.004, -0.004, 0.004)), (6.8, (-0.07, -0.14, 0.34)),
        (8.2, (-0.07, -0.14, 0.34)), (8.95, (-0.29, 0.11, 0.47)), (9.12, (-0.3, 0.12, 0.47)),
        (9.2, (-0.24, -0.16, 0.47)), (9.25, (-0.1, -0.31, 0.45)), (9.5, (0.08, -0.22, 0.27)), (10.2, (-0.1, -0.17, 0.26)),
        (12.3, (-0.07, -0.14, 0.29)), (13.7, (-0.07, -0.14, 0.29)), (14.0, (-0.17, 0.06, 0.2)),
        (14.3, (-0.21, -0.06, 0.73)), (14.36, (-0.21, -0.06, 0.73)), (14.6, (-0.19, -0.1, 0.32)),
        (14.95, (-0.12, -0.12, 0.27)), (15.4, (-0.14, -0.1, 0.26)), (15.55, (-0.2, -0.06, 0.6)), (15.75, (-0.15, -0.1, 0.3)),
        (16.2, (-0.1, -0.12, 0.27)), (17.4, (-0.1, -0.12, 0.27))]) + tr
    hL = pchip(t, [
        (0, rL), (4.5, rL), (4.6, rL + (-0.006, -0.004, 0.006)), (5.0, rL + (-0.004, -0.004, 0.004)),
        (6.0, rL + (-0.004, -0.004, 0.004)), (6.8, (0.09, -0.12, 0.27)),
        (8.2, (0.09, -0.12, 0.27)), (8.95, (0.06, -0.3, 0.43)), (9.12, (0.06, -0.3, 0.43)),
        (9.25, (0.15, -0.04, 0.3)), (9.5, (0.17, 0.0, 0.27)), (10.2, (0.12, -0.1, 0.27)),
        (12.3, (0.07, -0.14, 0.29)), (13.7, (0.07, -0.14, 0.29)), (14.0, (0.17, 0.06, 0.2)),
        (14.3, (0.21, -0.06, 0.73)), (14.36, (0.21, -0.06, 0.73)), (14.6, (0.19, -0.1, 0.32)),
        (14.95, (0.12, -0.12, 0.27)), (15.4, (0.14, -0.1, 0.26)), (15.55, (0.2, -0.06, 0.6)), (15.75, (0.15, -0.1, 0.3)),
        (16.2, (0.1, -0.12, 0.27)), (17.4, (0.1, -0.12, 0.27))]) - tr * 0.7
    P['handR'], P['handL'] = hR, hL
    P['poleR'], P['poleL'] = np.array([-0.45, 0.25, 0.05]), np.array([0.45, 0.25, 0.05])
    # ---------------- feet (local, before the run); stance shift offscreen at 6.0-6.8
    fL = footfalls([(6.0, 6.35, (0.07, 0, 0.034), (0.1, -0.08, 0.034), 0.03)])(t)
    fR = footfalls([(6.4, 6.75, (-0.07, 0, 0.034), (-0.09, 0.05, 0.034), 0.03),
                    (12.3, 12.6, (-0.09, 0.05, 0.034), (-0.075, 0.0, 0.034), 0.02)])(t)
    fL = footfalls([(6.0, 6.35, (0.07, 0, 0.034), (0.1, -0.08, 0.034), 0.03),
                    (12.4, 12.7, (0.1, -0.08, 0.034), (0.075, 0.0, 0.034), 0.02)])(t)
    # jump: feet leave with the root and tuck
    jump = P['root'][2]
    lift = max(0.0, jump)
    tuck = 0.06 * math.sin(math.pi * min(max((t - 14.08) / 0.5, 0), 1)) if 14.08 < t < 14.58 else 0.0
    hop = 0.0
    if 15.45 < t < 15.75:
        tuck = 0.03 * math.sin(math.pi * (t - 15.45) / 0.3)
    P['footL'] = np.array(fL) + (0, 0, lift + tuck)
    P['footR'] = np.array(fR) + (0, 0, lift + tuck)
    # ---------------- face
    blinks = [1.9, 6.1, 10.6, 16.6]
    lidU = pchip(t, [(0, 0.12), (4.6, 0.12), (4.7, 0.3), (5.2, 0.28), (7.5, 0.25), (7.7, 0.48), (9.15, 0.5), (9.3, 0.3),
                     (11.2, 0.3), (11.3, -0.05), (12.9, 0.0), (13.0, 1.0), (13.08, 1.0), (13.16, -0.18), (13.45, -0.18),
                     (13.6, 0.42), (14.0, 0.6), (14.1, 0.1), (14.6, 0.15), (14.9, 0.45), (17.4, 0.45), (18.7, 0.05), (18.95, 0.05),
                     (19.05, 0.85), (20.5, 0.85)])
    for b in blinks:
        if b - 0.06 < t < b + 0.12:
            lidU = max(lidU, 1.0 - abs((t - b) / (0.06 if t < b else 0.12)))
    lidL = pchip(t, [(0, 0.0), (7.5, 0.0), (7.7, 0.25), (9.3, 0.1), (13.45, 0.0), (13.6, 0.75), (14.9, 0.7), (17.4, 0.55),
                     (18.7, 0.1), (19.05, 0.8), (20.5, 0.8)])
    browY = pchip(t, [(0, 0.0), (3.8, 0.002), (4.6, -0.002), (5.0, -0.004), (7.5, -0.004), (7.7, -0.007), (9.3, -0.005),
                      (11.2, -0.004), (11.3, 0.004), (12.9, 0.002), (13.05, 0.009), (13.5, 0.009), (13.6, 0.006), (17.4, 0.006),
                      (18.7, 0.008), (19.05, 0.006)])
    browTilt = pchip(t, [(0, 0), (3.8, 6), (4.6, -6), (5.0, -14), (7.7, -22), (9.3, -16), (11.2, -10), (11.3, 4), (13.0, 10),
                         (13.6, 14), (17.4, 12), (19.05, 16)])
    look = pchip(t, [(0, (4, 0)), (3.5, (4, 0)), (3.8, (-22, 0)), (4.6, (-22, 0)), (4.95, (3, 0)), (8.95, (0, -8)),
                     (9.25, (6, 4)), (9.5, (8, 8)), (10.2, (3, 4)), (12.8, (0, 0)), (13.0, (2, 0)), (17.4, (2, 0)),
                     (18.7, (18, 0))])
    P['lidU'], P['lidL'], P['browY'], P['browTilt'], P['look'] = lidU, lidL, browY, browTilt, look
    # ---------------- breathing overlay
    br = KN(t) * (1 - 0.7 * ramp(t, 8.2, 8.4) * (1 - ramp(t, 10.5, 12.5)))
    P['spine'] = tuple(np.array(P['spine']) + (1.2 * br, 0.8 * KN(t + 11), 0))
    P['head'] = tuple(np.array(P['head']) + (1.0 * KN(t + 5), 1.5 * KN(t + 2), 0.8 * KN(t + 9)))
    return P


# --------------------------------------------------------------------- Kiko run (S9)
def kiko_run_world(t, start, end):
    """Root world xy + yaw for the run to the master, and world footfalls."""
    t0, t1 = 17.55, 18.75
    u = ramp(t, t0, t1, ease)
    d = end - start
    pos = start + d * u
    heading = math.atan2(d.x, -d.y)   # yaw that maps local -Y forward onto d
    dh = (heading - K_YAW + math.pi) % (2 * math.pi) - math.pi
    yaw = K_YAW + dh * ramp(t, t0 - 0.15, t0 + 0.25)
    return pos, yaw, heading


def run_footfalls(start, end, side):
    """Planted footsteps along the run path; side +1 = L."""
    d = (end - start)
    L = d.length
    fwd = d.normalized()
    right = Vector((fwd.y, -fwd.x, 0))
    n = 6
    t0, t1 = 17.55, 18.75
    plan = []
    prev = None
    ts = np.linspace(t0, t1, n + 1)
    for k in range(n + 1):
        if (k % 2 == 0) != (side > 0):
            continue
        u = ease(k / n)
        p = start + d * min(u + 0.06, 1.0) - right * (0.075 * side)
        p = (p.x, p.y, 0.034)
        if prev is None:
            prev = p
            plan.append((ts[k] - 0.2, ts[k], prev, p, 0.0))
        else:
            plan.append((ts[k] - 0.26, ts[k] - 0.02, prev, p, 0.07))
            prev = p
    final = start + d - right * (0.075 * side)
    plan.append((t1, t1 + 0.18, prev, (final.x, final.y, 0.034), 0.03))
    return footfalls(plan)


# ===================================================================== Master choreography
MN = Noise1(8, f0=0.15, f1=0.35)


def master_pose(t):
    P = {}
    P['spine'] = pchip(t, [(0, (4, 0, 0)), (11.2, (4, 0, 0)), (11.3, (-2, 0, 0)), (12.0, (3, 0, 0)), (15.0, (2, 0, 0)),
                           (15.3, (-4, 6, 0)), (16.2, (-3, 6, 0)), (16.5, (1, 4, -2)), (18.2, (3, 0, 0)),
                           (18.8, (16, 2, -3)), (19.2, (20, 4, -4))])
    head = pchip(t, [(0, (6, 0, 0)), (6.2, (6, 0, 0)), (6.35, (4, 0, -6)), (7.0, (4, 0, -6)), (7.4, (6, 0, 0)),
                     (11.2, (6, 0, 0)), (11.3, (0, 0, 0)), (12.5, (4, 0, 0)), (15.0, (2, 0, 0)), (15.3, (-12, 30, -3)),
                     (15.55, (-14, 34, -4)), (16.1, (-13, 32, -4)), (16.35, (-10, 26, -9)), (17.3, (-10, 26, -8)),
                     (18.0, (8, 0, 2)), (18.8, (22, -16, -4)), (20.5, (24, -18, -6))])
    P['neck'] = tuple(np.array(head) * 0.4)
    P['head'] = tuple(np.array(head) * 0.6 + (1.2 * MN(t), 1.0 * MN(t + 4), 0))
    P['handR'] = np.array([0.075, -0.24, 0.315])
    P['handL'] = np.array([-0.075, -0.21, 0.29])
    P['poleR'], P['poleL'] = np.array([-0.6, 0.15, -0.1]), np.array([0.6, 0.15, -0.1])
    # face
    lidU = pchip(t, [(0, 0.55), (6.25, 0.55), (6.35, 0.2), (7.0, 0.2), (7.3, 0.55), (11.2, 0.55), (11.3, 0.0),
                     (12.2, 0.35), (15.0, 0.1), (15.3, 1.0), (16.2, 1.0), (16.4, 0.85), (18.0, 0.7), (18.9, 0.9), (20.5, 0.95)])
    lidL = pchip(t, [(0, 0.1), (16.1, 0.1), (16.4, 0.7), (20.5, 0.8)])
    browL = pchip(t, [(0, (0, 0)), (6.2, (0, 0)), (6.35, (0.018, -10)), (7.0, (0.018, -10)), (7.35, (0, 0)),
                      (11.2, (0, 0)), (11.3, (0.012, -6)), (12.2, (0.006, -3)), (15.0, (0.014, -8)), (15.3, (-0.004, 8)),
                      (16.1, (-0.004, 8)), (16.4, (0.006, -10)), (20.5, (0.006, -10))])
    browR = pchip(t, [(0, (0, 0)), (11.2, (0, 0)), (11.3, (0.012, -6)), (12.2, (0.006, -3)), (15.0, (0.014, -8)),
                      (15.3, (-0.004, 8)), (16.1, (-0.004, 8)), (16.4, (0.006, -10)), (20.5, (0.006, -10))])
    stache = pchip(t, [(0, 0), (15.3, 0), (15.38, -4), (15.6, 0), (16.1, 0), (16.35, 16), (16.5, 13), (20.5, 14)])
    puff = 1.0 + 0.05 * spring(t, 15.3, 3.0, 6.0) + 0.02 * spring(t, 6.3, 3.0, 6.0)
    P.update(lidU=lidU, lidL=lidL, browL=browL, browR=browR, stache=stache, puff=puff)
    P['look'] = pchip(t, [(0, (-4, 0)), (15.0, (-4, 0)), (18.0, (-12, 0))])
    return P


# ===================================================================== build
def build():
    sc = reset()
    setup_render(sc, samples=24)
    W = world.build(sc)
    gzK = world.ground_z(K_POS.x, K_POS.y)
    K_POS.z = gzK
    kr, KM = kiko.build('Kiko', loc=(K_POS.x, K_POS.y, gzK), yaw=K_YAW)
    mpos = Vector((world.ROCK.x, world.ROCK.y, world.ground_z(world.ROCK.x, world.ROCK.y) + 0.12 + 0.42 * 0.82 - 0.012))
    mr, MM = master.build('Master', loc=mpos, yaw=M_YAW)
    C = coll('Rig')
    # IK rigs
    E = {}
    for tag, rig, has_legs in (('K', kr, True), ('M', mr, False)):
        for s in ('L', 'R'):
            E[f'{tag}hand{s}'] = empty(f'{tag}_IK_hand.{s}', coll_=C)
            E[f'{tag}pole{s}'] = empty(f'{tag}_IK_elbow.{s}', coll_=C)
            add_ik(rig.ob, f'forearm.{s}', E[f'{tag}hand{s}'], E[f'{tag}pole{s}'])
            if has_legs:
                E[f'{tag}foot{s}'] = empty(f'{tag}_IK_foot.{s}', coll_=C)
                E[f'{tag}knee{s}'] = empty(f'{tag}_IK_knee.{s}', coll_=C)
                add_ik(rig.ob, f'shin.{s}', E[f'{tag}foot{s}'], E[f'{tag}knee{s}'])
                cr = rig.ob.pose.bones[f'foot.{s}'].constraints.new('COPY_ROTATION')
                cr.target = E[f'{tag}foot{s}']
    hero = fx.hero_shuriken(W['shuriken_src'])
    return sc, W, kr, mr, mpos, E, hero


def key_all(sc, W, kr, mr, mpos, E, hero):
    stand = mpos + Matrix.Rotation(M_YAW, 3, 'Z') @ Vector((0.0, -0.53, 0))
    stand.z = world.ground_z(stand.x, stand.y)
    kstart = K_POS.copy()
    fLrun = run_footfalls(kstart, stand, +1)
    fRrun = run_footfalls(kstart, stand, -1)
    footrest_rot = {}
    for s in ('L', 'R'):
        b = kr.ob.data.bones[f'foot.{s}']
        footrest_rot[s] = b.matrix_local.to_3x3()
    for f in range(1, FRAMES + 1):
        t = (f - 1) / FPS
        sc.frame_set(f)
        # ------------- Kiko
        P = kiko_pose(t)
        if t >= 17.4:
            pos, yaw, heading = kiko_run_world(t, kstart, stand)
            fd = (mpos - stand); fd.z = 0
            face_h = math.atan2(fd.x, -fd.y)
            dh2 = (face_h - yaw + math.pi) % (2 * math.pi) - math.pi
            yaw = yaw + dh2 * ramp(t, 18.45, 18.85)
            gz = world.ground_z(pos.x, pos.y)
            pos = Vector((pos.x, pos.y, gz))
            run = ramp(t, 17.55, 17.7) * (1 - ramp(t, 18.6, 18.85))
            # running pose: lean, arm swing, bob
            ph = (t - 17.55) / (1.2 / 3) * 2 * math.pi
            bob = run * (0.025 * abs(math.sin(ph)) - 0.02)
            P['root'] = tuple(np.array(P['root']) + (0, 0, bob))
            P['spine'] = tuple(np.array(P['spine']) + (14 * run, 6 * run * math.sin(ph), 0))
            sw = math.sin(ph) * run
            P['handR'] = P['handR'] * (1 - run) + run * np.array([-0.15, -0.06 - 0.13 * sw, 0.27 + 0.04 * abs(sw)])
            P['handL'] = P['handL'] * (1 - run) + run * np.array([0.15, -0.06 + 0.13 * sw, 0.27 + 0.04 * abs(sw)])
            stop = ramp(t, 18.6, 18.9)
            P['spine'] = tuple(np.array(P['spine']) + (-10 * stop * (1 - ramp(t, 19.0, 19.4)), 0, 0))
            P['head'] = tuple(np.array(P['head']) + (-26 * stop, 0, 4 * stop))
            # pats: squash under each pat
            for tp in (19.02, 19.34):
                P['root'] = tuple(np.array(P['root']) + (0, 0, -0.012 * max(0, spring(t, tp, 2.0, 7.0))))
        else:
            pos, yaw = Vector((K_POS.x, K_POS.y, K_POS.z)), K_YAW
        kr.ob.location = pos
        kr.ob.rotation_euler = (0, 0, yaw)
        kr.ob.keyframe_insert('location', frame=f)
        kr.ob.keyframe_insert('rotation_euler', frame=f)
        Mk = char_matrix(pos, yaw)
        rl = P['root']
        key_bone(kr.ob, 'root', f, loc=up_loc(rl))
        key_bone(kr.ob, 'hips', f, rot=P['hips'])
        key_bone(kr.ob, 'spine', f, rot=P['spine'])
        key_bone(kr.ob, 'neck', f, rot=P['neck'])
        key_bone(kr.ob, 'head', f, rot=P['head'])
        off = Vector(rl)
        for s in ('L', 'R'):
            key_obj(E[f'Khand{s}'], f, loc=Mk @ (Vector(P[f'hand{s}']) + off))
            key_obj(E[f'Kpole{s}'], f, loc=Mk @ (Vector(P[f'pole{s}']) + off))
            if t >= 17.4:
                fw = Vector((fLrun if s == 'L' else fRrun)(t))
                fw.z = world.ground_z(fw.x, fw.y) + 0.034
                rot = (Matrix.Rotation(yaw, 3, 'Z') @ footrest_rot[s]).to_euler()
            else:
                fw = Mk @ Vector(P[f'foot{s}'])
                fw.z += 0.0
                rot = (Matrix.Rotation(yaw, 3, 'Z') @ footrest_rot[s]).to_euler()
            key_obj(E[f'Kfoot{s}'], f, loc=fw, rot=rot)
            side = 1 if s == 'L' else -1
            key_obj(E[f'Kknee{s}'], f, loc=Mk @ Vector((0.08 * side, -0.4, 0.1 + rl[2])))
            # face
            key_bone(kr.ob, f'eye.{s}', f, rot=(P['look'][0], 0, P['look'][1]))
            key_bone(kr.ob, f'lidU.{s}', f, rot=(-58 * P['lidU'] + 0.4 * P['look'][0], 0, 0))
            key_bone(kr.ob, f'lidL.{s}', f, rot=(30 * P['lidL'] + 0.3 * P['look'][0], 0, 0))
            key_bone(kr.ob, f'brow.{s}', f, loc=(0, 0, P['browY']), rot=(0, P['browTilt'] * side, 0))
        # ------------- Master
        Q = master_pose(t)
        Mm = char_matrix(mpos, M_YAW)
        key_bone(mr.ob, 'spine', f, rot=Q['spine'])
        key_bone(mr.ob, 'neck', f, rot=Q['neck'])
        key_bone(mr.ob, 'head', f, rot=Q['head'])
        for s in ('L', 'R'):
            side = 1 if s == 'L' else -1
            key_obj(E[f'Mhand{s}'], f, loc=Mm @ Vector(Q[f'hand{s}']))
            key_obj(E[f'Mpole{s}'], f, loc=Mm @ Vector(Q[f'pole{s}']))
            key_bone(mr.ob, f'eye.{s}', f, rot=(Q['look'][0], 0, Q['look'][1]))
            key_bone(mr.ob, f'lidU.{s}', f, rot=(-75 * Q['lidU'], 0, 0))
            key_bone(mr.ob, f'lidL.{s}', f, rot=(25 * Q['lidL'], 0, 0))
            b = Q['brow' + s]
            key_bone(mr.ob, f'brow.{s}', f, loc=(0, 0, b[0]), rot=(0, b[1] * side, 0))
            key_bone(mr.ob, f'stache.{s}', f, rot=(Q['stache'] * 0.25, -Q['stache'] * side, 0), loc=(0, 0, Q['stache'] * 0.0004))
        key_bone(mr.ob, 'beard', f, scale=(Q['puff'], 1.0, Q['puff']))
    # linear interpolation on every per-frame key (curves are already smooth)
    for ob in bpy.data.objects:
        ad = ob.animation_data
        if ad and ad.action:
            set_linear(ad.action)
    return stand


def set_linear(action):
    try:
        fcs = action.fcurves
    except AttributeError:
        fcs = [fc for layer in action.layers for strip in layer.strips for cb in strip.channelbags for fc in cb.fcurves]
    for fc in fcs:
        for kp in fc.keyframe_points:
            kp.interpolation = 'LINEAR'


if __name__ == '__main__':
    t0 = time.time()
    sc, W, kr, mr, mpos, E, hero = build()
    stand = key_all(sc, W, kr, mr, mpos, E, hero)
    import shots
    shots.setup(sc, W, kr, mr, mpos, E, hero, stand)
    bpy.ops.wm.save_as_mainfile(filepath='./blend/film.blend')
    print('BUILD DONE', round(time.time() - t0, 1))
