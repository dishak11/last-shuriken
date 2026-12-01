"""Kiko: tiny ninja apprentice (original design). Model faces -Y, stands at origin, ~0.82 m tall."""
import bpy, math
import numpy as np
from mathutils import Vector, Matrix
from lib import *
from char import *

H = np.array([0.0, 0.0, 0.60])       # head centre
SLIT_Z, SLIT_HW, SLIT_TH = 0.652, 0.062, 0.98   # eye-band centre height, half height, half angle
EYE_TH, EYE_Z, EYE_R = 0.40, 0.650, 0.047


def hood_sdf(P):
    d = sd_ellipsoid(P, H, (0.205, 0.195, 0.19))
    d = smin(d, sd_ellipsoid(P, (0, -0.03, 0.53), (0.172, 0.155, 0.12)), 0.05)
    return d


def skin_sdf(P):
    return hood_sdf(P) + 0.0075


def band_uv(P):
    q = P - H
    th = np.arctan2(q[:, 0], -q[:, 1])
    return th / SLIT_TH, (P[:, 2] - SLIT_Z) / SLIT_HW, q


def in_slit(P):
    u, v, q = band_uv(P)
    return ((u ** 4 + v ** 4) < 1.0) & (-q[:, 1] > 0.02)


def to_slit_edge(P):
    u, v, q = band_uv(P)
    s = (u ** 4 + v ** 4) ** 0.25 + 1e-9
    th = u / s * SLIT_TH
    z = SLIT_Z + v / s * SLIT_HW
    rh = np.hypot(q[:, 0], q[:, 1])
    return np.c_[H[0] + rh * np.sin(th), H[1] - rh * np.cos(th), z]


def surf_point(sdf, th, z):
    """Point on an SDF surface at head-relative azimuth th and height z (bisection on radius)."""
    lo, hi = 0.0, 0.5
    d = np.array([np.sin(th), -np.cos(th), 0.0])
    for _ in range(50):
        mid = (lo + hi) / 2
        p = np.array([H[0], H[1], z]) + d * mid
        if sdf(p[None])[0] < 0:
            lo = mid
        else:
            hi = mid
    p = np.array([H[0], H[1], z]) + d * lo
    return p, sdf_grad(sdf, p[None])[0]


def torso_sdf(P):
    d = sd_ellipsoid(P, (0, 0, 0.30), (0.145, 0.125, 0.16))
    d = smin(d, sd_ellipsoid(P, (0, 0, 0.19), (0.138, 0.12, 0.095)), 0.06)
    d = smin(d, sd_ellipsoid(P, (0, -0.02, 0.265), (0.12, 0.11, 0.11)), 0.04)
    return d


def belt_sdf(P):
    return smax(torso_sdf(P) - 0.009, np.abs(P[:, 2] - 0.245) - 0.024, 0.008)


SH = 0.125
ARM_D = np.array([0.62, 0.0, -0.78]); ARM_D /= np.linalg.norm(ARM_D)
UA, FA = 0.115, 0.105


def arm_pts(side):
    d = ARM_D * np.array([side, 1, 1])
    S = np.array([side * SH, 0.0, 0.385])
    E = S + d * UA
    W = E + d * FA
    return S, E, W, d


def leg_pts(side):
    Hp = np.array([side * 0.066, 0.0, 0.15])
    K = np.array([side * 0.07, -0.006, 0.088])
    A = np.array([side * 0.07, 0.0, 0.034])
    T = np.array([side * 0.07, -0.085, 0.012])
    return Hp, K, A, T


def mitt_canonical(P):
    """Mitten pointing -Z (fingers), thumb toward -Y, palm facing +X (for the right hand: inward)."""
    d = sd_ellipsoid(P, (0, 0, -0.048), (0.026, 0.038, 0.05))
    d = smin(d, sd_ellipsoid(P, (0, 0.0, -0.012), (0.03, 0.034, 0.028)), 0.02)
    d = smin(d, sd_capsule(P, (0.004, -0.026, -0.022), (0.006, -0.046, -0.05), (0.0145, 0.012)), 0.012)
    return d


def build(coll_name='Kiko', loc=(0, 0, 0), yaw=0.0):
    C = coll(coll_name)
    M = dict(
        hood=fabric_mat('K_Hood', '#2c4d6e', '#16263a', weave=420, wear='#9fb6c9', wear_amt=0.18),
        gi=fabric_mat('K_Gi', '#2a4766', '#132235', weave=420, wear='#9fb6c9', wear_amt=0.15),
        belt=fabric_mat('K_Belt', '#6b3a22', '#2e180e', weave=500, sheen=0.3),
        wrap=fabric_mat('K_Wrap', '#e9dfcc', '#a79a84', weave=520, sheen=0.4, wear='#ffffff', wear_amt=0.0, rough=0.9),
        mitt=fabric_mat('K_Mitt', '#3a3f48', '#191b20', weave=500),
        scarf=fabric_mat('K_Scarf', '#d0352c', '#6e1210', weave=260, sheen=0.9, wear='#ff9a7a', wear_amt=0.1),
        skin=skin_mat('K_Skin', '#f0c09a', '#e07f6e', blush_amt=0.55),
        eye=eye_mat('K_Eye', '#6b3e1c', '#c79246'),
        brow=solid_mat('K_Brow', '#2b1b12', rough=0.7, sheen=0.5),
        lid=None,
    )
    M['lid'] = lid_mat(M)
    rig = Rig('KikoRig', C)
    rig.bone('root', (0, 0, 0), (0, 0, 0.08))
    rig.bone('hips', (0, 0, 0.15), (0, 0, 0.26), 'root')
    rig.bone('spine', (0, 0, 0.26), (0, 0, 0.40), 'hips')
    rig.bone('neck', (0, 0, 0.40), (0, 0, 0.46), 'spine')
    rig.bone('head', (0, 0, 0.46), (0, 0, 0.80), 'neck')
    for s, sd in (('L', 1), ('R', -1)):
        S, E, W, d = arm_pts(sd)
        rig.bone(f'upper_arm.{s}', S, E, 'spine')
        rig.bone(f'forearm.{s}', E, W, f'upper_arm.{s}')
        rig.bone(f'hand.{s}', W, W + d * 0.06, f'forearm.{s}')
        Hp, K, A, T = leg_pts(sd)
        rig.bone(f'thigh.{s}', Hp, K, 'hips')
        rig.bone(f'shin.{s}', K, A, f'thigh.{s}')
        rig.bone(f'foot.{s}', A, T, f'shin.{s}')
    # face bones
    eyes = {}
    for s, sd in (('L', 1), ('R', -1)):
        p, nrm = surf_point(skin_sdf, sd * EYE_TH, EYE_Z)
        nrm = (nrm + np.array([0, -0.6, 0])); nrm /= np.linalg.norm(nrm)
        c = p - nrm * EYE_R * 0.58
        eyes[s] = (c, nrm)
        fwd = np.array([0, -1.0, 0])
        rig.bone(f'eye.{s}', c, c + fwd * 0.04, 'head', deform=False)
        rig.bone(f'lidU.{s}', c, c + fwd * 0.04, 'head', deform=False)
        rig.bone(f'lidL.{s}', c, c + fwd * 0.04, 'head', deform=False)
        bp, bn = surf_point(skin_sdf, sd * 0.36, 0.694)
        rig.bone(f'brow.{s}', bp, bp + fwd * 0.03, 'head', deform=False)
    # scarf tails: two chains hanging down the back
    tails = {}
    for s, sd in (('L', 1), ('R', -1)):
        pts = [np.array([sd * 0.03, 0.15, 0.435])]
        for k in range(6):
            pts.append(pts[-1] + np.array([sd * 0.012, 0.012 - 0.004 * k, -0.055]))
        tails[s] = pts
        for k in range(6):
            rig.bone(f'scarf{s}{k}', pts[k], pts[k + 1], 'spine' if k == 0 else f'scarf{s}{k-1}')
    rig.build()

    # ---------------- head: skin + hood shell with smooth eye slit
    hd, P = part('K_HeadSkin', skin_sdf, H, C, n=36, radius=0.5, mats=[M['skin']])
    store_rest(hd)
    blush = np.zeros(len(P))
    for sd in (1, -1):
        bp, _ = surf_point(skin_sdf, sd * 0.62, 0.612)
        blush = np.maximum(blush, np.exp(-np.sum((P - bp) ** 2, 1) / (2 * 0.022 ** 2)))
    a = hd.data.attributes.new('blush', 'FLOAT', 'POINT'); a.data.foreach_set('value', blush.astype(np.float32))
    skin(hd, rig, rigid(P, 'head'))

    hood, P = part('K_Hood', hood_sdf, H, C, n=44, radius=0.5, mats=[M['hood']], subd=None)
    snap_opening(hood, hood_sdf, in_slit, to_slit_edge)
    store_rest(hood)
    so = hood.modifiers.new('Solid', 'SOLIDIFY'); so.thickness = 0.0065; so.offset = 1.0; so.use_even_offset = True
    so.use_rim = True
    add_subsurf(hood, 1, 2)
    skin(hood, rig, rigid(verts(hood), 'head'))

    # ---------------- eyes, lids, brows (separate objects on bones so their textures stay local)
    for s, sd in (('L', 1), ('R', -1)):
        c, nrm = eyes[s]
        U, F = quad_sphere(10)
        e = mesh_obj(f'K_Eye.{s}', U * EYE_R, F, C)
        e.data.materials.append(M['eye']); add_subsurf(e, 1, 2)
        e.location = Vector(c)
        parent_to_bone(e, rig, f'eye.{s}')
        # upper and lower lids: spherical shells just outside the eyeball
        up = sphere_patch(f'K_LidU.{s}', C, EYE_R * 1.03, 0.34, 1.5, -1.65, 1.65, 32, 12)
        lo = sphere_patch(f'K_LidL.{s}', C, EYE_R * 1.025, -1.5, -0.78, -1.5, 1.5, 32, 8)
        for lid in (up, lo):
            lid.data.materials.append(M['lid'])
            sl = lid.modifiers.new('Solid', 'SOLIDIFY'); sl.thickness = 0.0028; sl.offset = 1.0; sl.use_rim = True
            add_subsurf(lid, 2, 2)
            lid.location = Vector(c)
        parent_to_bone(up, rig, f'lidU.{s}')
        parent_to_bone(lo, rig, f'lidL.{s}')
        # brow: soft tapered bean following the forehead, slightly arched
        bp, bn = surf_point(skin_sdf, sd * 0.36, 0.694)
        pts = []
        for k in range(9):
            u = k / 8 - 0.5
            p, nn = surf_point(skin_sdf, sd * (0.36 + u * 0.36), 0.694 + 0.008 * (1 - (2 * u) ** 2) - 0.004 * u * sd * 0)
            pts.append(p + nn * 0.004)
        pts = np.array(pts)

        def brow_sdf(Q, pts=pts):
            d = np.full(len(Q), 9.0)
            for k in range(len(pts) - 1):
                u = k / (len(pts) - 2)
                r0 = 0.0062 * (1 - 0.55 * abs(u - 0.35) ** 1.2)
                d = smin(d, sd_capsule(Q, pts[k], pts[k + 1], r0), 0.004)
            return d
        br, _ = part(f'K_Brow.{s}', brow_sdf, pts[4], C, n=12, radius=0.1, mats=[M['brow']])
        store_rest(br)
        parent_to_bone(br, rig, f'brow.{s}')

    # ---------------- torso, belt
    to, P = part('K_Torso', torso_sdf, (0, 0, 0.26), C, n=32, radius=0.5, mats=[M['gi']])
    store_rest(to)
    w = np.clip((P[:, 2] - 0.21) / 0.12, 0, 1); w = w * w * (3 - 2 * w)
    skin(to, rig, {'hips': 1 - w, 'spine': w})
    be, P = part('K_Belt', belt_sdf, (0, 0, 0.245), C, n=32, radius=0.5, mats=[M['belt']])
    store_rest(be)
    skin(be, rig, {'hips': np.full(len(P), 0.6), 'spine': np.full(len(P), 0.4)})
    knot, P = part('K_Knot', lambda Q: smin(sd_ellipsoid(Q, (0.035, -0.133, 0.248), (0.026, 0.016, 0.02)),
                                             sd_capsule(Q, (0.04, -0.135, 0.24), (0.062, -0.13, 0.175), (0.011, 0.008)), 0.012),
                   (0.04, -0.133, 0.235), C, n=14, radius=0.2, mats=[M['belt']])
    store_rest(knot)
    skin(knot, rig, rigid(P, 'hips'))

    # ---------------- arms + mitts
    for s, sd in (('L', 1), ('R', -1)):
        S, E, W, d = arm_pts(sd)
        sdf = lambda Q, S=S, E=E, W=W: smin(sd_capsule(Q, S, E, (0.047, 0.042)), sd_capsule(Q, E, W, (0.042, 0.038)), 0.02)
        ar, P = part(f'K_Arm.{s}', sdf, (S + W) / 2, C, n=28, radius=0.4, mats=[M['gi'], M['wrap']])
        store_rest(ar)
        _, hh = seg_dist(P, E, W)
        # bandage wraps on the lower forearm: second material on those faces
        for poly in ar.data.polygons:
            c = np.array(poly.center[:])
            _, hc = seg_dist(c[None], E, W)
            dS = np.linalg.norm(c - S)
            if hc[0] > 0.45 and dS > 0.16:
                poly.material_index = 1
        wts = chain_weights(P, [(f'upper_arm.{s}', S, E), (f'forearm.{s}', E, W)])
        skin(ar, rig, wts)
        # mitt: canonical -> world
        R = np.array(Vector((0, 0, -1)).rotation_difference(Vector(d)).to_matrix())
        if sd > 0:
            mir = np.diag([-1, 1, 1])
        else:
            mir = np.eye(3)
        base = W - d * 0.012

        def msdf(Q, R=R, base=base, mir=mir):
            Ql = ((Q - base) @ R) @ mir
            return mitt_canonical(Ql)
        mt, P = part(f'K_Mitt.{s}', msdf, base + d * 0.045, C, n=18, radius=0.2, mats=[M['mitt']])
        store_rest(mt)
        skin(mt, rig, rigid(P, f'hand.{s}'))
        # cuff ring where mitt meets sleeve
        cuff = tube_ring(f'K_Cuff.{s}', C, W - d * 0.004, d, 0.041, 0.009)
        cuff.data.materials.append(M['wrap']); store_rest(cuff)
        skin(cuff, rig, rigid(verts(cuff), f'forearm.{s}'))

    # ---------------- legs + boots
    for s, sd in (('L', 1), ('R', -1)):
        Hp, K, A, T = leg_pts(sd)
        sdf = lambda Q, Hp=Hp, K=K, A=A: smin(sd_capsule(Q, Hp, K, (0.058, 0.05)), sd_capsule(Q, K, A, (0.05, 0.04)), 0.02)
        lg, P = part(f'K_Leg.{s}', sdf, (Hp + A) / 2, C, n=24, radius=0.3, mats=[M['gi'], M['wrap']])
        store_rest(lg)
        for poly in lg.data.polygons:
            if poly.center[2] < 0.075:
                poly.material_index = 1
        skin(lg, rig, chain_weights(P, [(f'thigh.{s}', Hp, K), (f'shin.{s}', K, A)]))
        fc = np.array([sd * 0.07, -0.028, 0.03])
        fsdf = lambda Q, fc=fc: smax(sd_ellipsoid(Q, fc, (0.044, 0.07, 0.034)), -(Q[:, 2] - 0.0), 0.012)
        ft, P = part(f'K_Boot.{s}', fsdf, fc + np.array([0, 0, 0.005]), C, n=20, radius=0.2, mats=[M['mitt']])
        store_rest(ft)
        skin(ft, rig, rigid(P, f'foot.{s}'))

    # ---------------- scarf: neck wrap + two tails
    wrap = scarf_wrap('K_ScarfWrap', C)
    wrap.data.materials.append(M['scarf']); store_rest(wrap)
    Pw = verts(wrap)
    skin(wrap, rig, {'spine': np.full(len(Pw), 0.55), 'neck': np.full(len(Pw), 0.45)})
    for s, sd in (('L', 1), ('R', -1)):
        pts = tails[s]
        path = []
        for k in range(6):
            for j in range(4):
                path.append(pts[k] + (pts[k + 1] - pts[k]) * j / 4)
        path.append(pts[-1])
        rb = ribbon(f'K_ScarfTail.{s}', C, path, lambda u: 0.058 - 0.012 * u, nw=4, normal=(0, 1, 0.15))
        rb.data.materials.append(M['scarf']); store_rest(rb)
        so = rb.modifiers.new('Solid', 'SOLIDIFY'); so.thickness = 0.006; so.offset = 0; so.use_rim = True
        add_subsurf(rb, 1, 2)
        P = verts(rb)
        segs = [(f'scarf{s}{k}', pts[k], pts[k + 1]) for k in range(6)]
        skin(rb, rig, chain_weights(P, segs, power=6))
    rig.ob.location = loc
    rig.ob.rotation_euler = (0, 0, yaw)
    return rig, M


def lid_mat(M):
    """Lid skin with a soft dark lash line along the free edge (object space: eye-centred, forward -Y)."""
    m, n = new_mat('K_Lid')
    tc = n.node('ShaderNodeTexCoord').outputs['Object']
    nv = n.vmath('NORMALIZE', tc)
    z = n.node('ShaderNodeSeparateXYZ', nv).outputs[2]
    el = n.math('ABSOLUTE', n.math('ARCSINE', z))
    lash_up = n.smooth(el, 0.40, 0.345)
    lash_lo = n.smooth(el, 0.70, 0.63)
    lash = n.math('MAXIMUM', lash_up, n.math('MULTIPLY', lash_lo, 0.0))
    skin_ = principled(n, **{'Base Color': hexc('#eab08c'), 'Roughness': 0.45, 'Subsurface Weight': 1.0,
                             'Subsurface Radius': (1.0, 0.42, 0.25), 'Subsurface Scale': 0.006})
    dark = principled(n, **{'Base Color': hexc('#2a1810'), 'Roughness': 0.5})
    n.out(n.node('ShaderNodeMixShader', lash, skin_, dark))
    return m


def tube_ring(name, C, center, axis, r, minor, nu=32, nv=10):
    axis = np.asarray(axis) / np.linalg.norm(axis)
    a = np.cross(axis, [0, 0, 1.0]) if abs(axis[2]) < 0.9 else np.cross(axis, [1.0, 0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(axis, a)
    V, F = [], []
    for i in range(nu):
        t = 2 * np.pi * i / nu
        rad = np.cos(t) * a + np.sin(t) * b
        for j in range(nv):
            p = 2 * np.pi * j / nv
            V.append(center + rad * (r + minor * np.cos(p)) + axis * minor * np.sin(p) * 1.4)
    for i in range(nu):
        for j in range(nv):
            i2, j2 = (i + 1) % nu, (j + 1) % nv
            F.append((i * nv + j, i2 * nv + j, i2 * nv + j2, i * nv + j2))
    ob = mesh_obj(name, V, F, C)
    add_subsurf(ob, 1, 2)
    return ob


def scarf_wrap(name, C, nu=64, nv=14):
    """Chunky knitted scarf loop around the neck with soft folds; thicker at the back where it's knotted."""
    V, F = [], []
    for i in range(nu):
        t = 2 * np.pi * i / nu
        back = 0.5 + 0.5 * np.sin(t)           # +Y is back
        R = 0.122 + 0.006 * np.sin(5 * t + 0.6)
        mz = 0.042 + 0.01 * back
        my = 0.04 + 0.008 * back
        cz = 0.432 + 0.012 * np.cos(t * 2) * 0.5 - 0.01 * (1 - back)
        for j in range(nv):
            p = 2 * np.pi * j / nv
            fold = 1 + 0.08 * np.sin(3 * p + 2 * t)
            rr = R + my * np.cos(p) * fold
            V.append((rr * np.cos(t), rr * np.sin(t), cz + mz * np.sin(p) * fold))
    for i in range(nu):
        for j in range(nv):
            i2, j2 = (i + 1) % nu, (j + 1) % nv
            F.append((i * nv + j, i * nv + j2, i2 * nv + j2, i2 * nv + j))
    ob = mesh_obj(name, V, F, C)
    # knot at the back
    add_subsurf(ob, 1, 2)
    return ob
