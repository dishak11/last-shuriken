"""Master Obo: round old sage (original design), seated cross-legged. Faces -Y, seat at origin."""
import bpy, math
import numpy as np
from mathutils import Vector, Matrix
from lib import *
from char import *
from kiko import tube_ring, lid_mat

H = np.array([0.0, -0.02, 0.585])
OP_Z, OP_HW, OP_TH, OP_PW = 0.575, 0.105, 0.86, 2.6   # face opening (oval superellipse)
EYE_TH, EYE_Z, EYE_R = 0.37, 0.622, 0.024


def hood_sdf(P):
    d = sd_ellipsoid(P, H, (0.178, 0.17, 0.175))
    d = smin(d, sd_ellipsoid(P, H + np.array([0, 0.03, 0.06]), (0.15, 0.14, 0.14)), 0.05)
    return d


def skin_sdf(P):
    d = hood_sdf(P) + 0.008
    d = smin(d, sd_ellipsoid(P, (0, -0.185, 0.588), (0.036, 0.03, 0.03)), 0.018)    # big round nose
    for s in (1, -1):
        d = smin(d, sd_ellipsoid(P, (s * 0.07, -0.145, 0.56), (0.05, 0.035, 0.035)), 0.03)  # cheeks
    return d


def band(P):
    q = P - H
    th = np.arctan2(q[:, 0], -q[:, 1])
    return th / OP_TH, (P[:, 2] - OP_Z) / OP_HW, q


def in_open(P):
    u, v, q = band(P)
    return ((np.abs(u) ** OP_PW + np.abs(v) ** OP_PW) < 1.0) & (-q[:, 1] > 0.02)


def to_edge(P):
    u, v, q = band(P)
    s = (np.abs(u) ** OP_PW + np.abs(v) ** OP_PW) ** (1 / OP_PW) + 1e-9
    th = u / s * OP_TH
    z = OP_Z + v / s * OP_HW
    rh = np.hypot(q[:, 0], q[:, 1])
    return np.c_[H[0] + rh * np.sin(th), H[1] - rh * np.cos(th), z]


def surf(sdf, th, z):
    d = np.array([np.sin(th), -np.cos(th), 0.0])
    lo, hi = 0.0, 0.5
    for _ in range(50):
        mid = (lo + hi) / 2
        if sdf((np.array([H[0], H[1], z]) + d * mid)[None])[0] < 0:
            lo = mid
        else:
            hi = mid
    p = np.array([H[0], H[1], z]) + d * lo
    return p, sdf_grad(sdf, p[None])[0]


def body_sdf(P):
    d = sd_ellipsoid(P, (0, 0.0, 0.25), (0.215, 0.19, 0.22))
    d = smin(d, sd_ellipsoid(P, (0, -0.06, 0.075), (0.33, 0.24, 0.095)), 0.08)       # crossed legs / lap
    d = smin(d, sd_ellipsoid(P, (0, 0.0, 0.43), (0.17, 0.16, 0.07)), 0.06)           # cowl
    for s in (1, -1):
        d = smin(d, sd_ellipsoid(P, (s * 0.2, -0.13, 0.06), (0.1, 0.09, 0.06)), 0.05)  # knees
    return d


SHZ = 0.37
ARM_D = np.array([0.55, 0.0, -0.83]); ARM_D /= np.linalg.norm(ARM_D)
UA, FA = 0.15, 0.14


def arm_pts(side):
    d = ARM_D * np.array([side, 1, 1])
    S = np.array([side * 0.175, 0.0, SHZ])
    E = S + d * UA
    W = E + d * FA
    return S, E, W, d


def build(coll_name='Master', loc=(0, 0, 0), yaw=0.0):
    C = coll(coll_name)
    M = dict(
        robe=fabric_mat('M_Robe', '#5d3f5c', '#22141f', weave=380, wear='#b9a9b3', wear_amt=0.2),
        hood=fabric_mat('M_Hood', '#614462', '#24152a', weave=380, wear='#b9a9b3', wear_amt=0.2),
        sash=fabric_mat('M_Sash', '#9a7b3e', '#4a3818', weave=500, sheen=0.4),
        skin=skin_mat('M_Skin', '#e0a684', '#cf6f5f', blush_amt=0.8),
        eye=eye_mat('M_Eye', '#3b2a1c', '#7a5a3a'),
        hair=hair_mat('M_Hair', melanin=0.04, rough=0.32, tint='#fff6ec'),
    )
    M['lid'] = lid_mat(M)
    rig = Rig('MasterRig', C)
    rig.bone('root', (0, 0, 0), (0, 0, 0.08))
    rig.bone('spine', (0, 0, 0.08), (0, 0, 0.40), 'root')
    rig.bone('neck', (0, 0, 0.40), (0, 0, 0.45), 'spine')
    rig.bone('head', (0, 0, 0.45), (0, 0, 0.76), 'neck')
    for s, sd in (('L', 1), ('R', -1)):
        S, E, W, d = arm_pts(sd)
        rig.bone(f'upper_arm.{s}', S, E, 'spine')
        rig.bone(f'forearm.{s}', E, W, f'upper_arm.{s}')
        rig.bone(f'hand.{s}', W, W + d * 0.06, f'forearm.{s}')
    eyes = {}
    fwd = np.array([0, -1.0, 0])
    for s, sd in (('L', 1), ('R', -1)):
        p, nrm = surf(skin_sdf, sd * EYE_TH, EYE_Z)
        c = p - nrm * EYE_R * 0.5
        eyes[s] = c
        rig.bone(f'eye.{s}', c, c + fwd * 0.03, 'head', deform=False)
        rig.bone(f'lidU.{s}', c, c + fwd * 0.03, 'head', deform=False)
        rig.bone(f'lidL.{s}', c, c + fwd * 0.03, 'head', deform=False)
        bp, _ = surf(skin_sdf, sd * 0.36, 0.652)
        rig.bone(f'brow.{s}', bp - np.array([sd * 0.05, 0, 0]), bp - np.array([sd * 0.05, 0, 0]) + fwd * 0.03, 'head', deform=False)
        sp, _ = surf(skin_sdf, sd * 0.06, 0.556)
        rig.bone(f'stache.{s}', sp, sp + fwd * 0.03, 'head', deform=False)
    jp, _ = surf(skin_sdf, 0.0, 0.50)
    rig.bone('beard', jp + np.array([0, 0.03, 0.04]), jp + np.array([0, 0.03, 0.04]) + fwd * 0.04, 'head', deform=False)
    rig.build()

    # ---------------- head
    hd, P = part('M_HeadSkin', skin_sdf, H, C, n=36, radius=0.5, mats=[M['skin']])
    store_rest(hd)
    bl = np.exp(-np.sum((P - np.array([0, -0.2, 0.59])) ** 2, 1) / (2 * 0.025 ** 2))
    for sd in (1, -1):
        bl = np.maximum(bl, 0.7 * np.exp(-np.sum((P - np.array([sd * 0.08, -0.15, 0.555])) ** 2, 1) / (2 * 0.03 ** 2)))
    a = hd.data.attributes.new('blush', 'FLOAT', 'POINT'); a.data.foreach_set('value', bl.astype(np.float32))
    skin(hd, rig, rigid(P, 'head'))
    hood, _ = part('M_Hood', hood_sdf, H, C, n=44, radius=0.5, mats=[M['hood']], subd=None)
    snap_opening(hood, hood_sdf, in_open, to_edge)
    store_rest(hood)
    so = hood.modifiers.new('Solid', 'SOLIDIFY'); so.thickness = 0.008; so.offset = 1.0; so.use_rim = True; so.use_even_offset = True
    add_subsurf(hood, 1, 2)
    skin(hood, rig, rigid(verts(hood), 'head'))

    for s, sd in (('L', 1), ('R', -1)):
        c = eyes[s]
        U, F = quad_sphere(8)
        e = mesh_obj(f'M_Eye.{s}', U * EYE_R, F, C)
        e.data.materials.append(M['eye']); add_subsurf(e, 1, 2)
        e.location = Vector(c)
        parent_to_bone(e, rig, f'eye.{s}')
        up = sphere_patch(f'M_LidU.{s}', C, EYE_R * 1.04, 0.05, 1.5, -1.6, 1.6, 28, 12)
        lo = sphere_patch(f'M_LidL.{s}', C, EYE_R * 1.035, -1.5, -0.35, -1.5, 1.5, 28, 8)
        for lid in (up, lo):
            lid.data.materials.append(M['lid'])
            sl = lid.modifiers.new('Solid', 'SOLIDIFY'); sl.thickness = 0.002; sl.offset = 1.0; sl.use_rim = True
            add_subsurf(lid, 2, 2)
            lid.location = Vector(c)
        parent_to_bone(up, rig, f'lidU.{s}')
        parent_to_bone(lo, rig, f'lidL.{s}')

    # ---------------- hair: brows, moustache, beard (strands)
    r = np.random.default_rng(77)
    for s, sd in (('L', 1), ('R', -1)):
        n_ = 1800
        th = sd * r.uniform(0.08, 0.78, n_)
        z = 0.64 + 0.03 * r.random(n_) - 0.02 * (np.abs(th) - 0.1)
        roots, dirs = [], []
        for t_, z_ in zip(th, z):
            p, nn = surf(skin_sdf, t_, z_)
            roots.append(p - nn * 0.002)
            out = np.array([np.sin(t_), 0, 0]) * 1.0
            dd = nn * 0.55 + out * 0.7 + np.array([0, 0, -0.15])
            dirs.append(dd / np.linalg.norm(dd))
        roots, dirs = np.array(roots), np.array(dirs)
        lens = 0.05 + 0.06 * (np.abs(th) / 0.78) + r.uniform(0, 0.02, n_)
        br = hair_curves(f'M_Brow.{s}', C, roots, dirs, lens, segs=7, radius=0.0012, droop=1.1, seed=sd + 5, clump=0.35)
        br.data.materials.append(M['hair'])
        parent_to_bone(br, rig, f'brow.{s}')
        # moustache: from under the nose, sweeping out and down
        n_ = 1500
        th = sd * r.uniform(0.0, 0.42, n_)
        z = 0.548 + 0.018 * r.random(n_)
        roots, dirs = [], []
        for t_, z_ in zip(th, z):
            p, nn = surf(skin_sdf, t_, z_)
            roots.append(p - nn * 0.002)
            dd = nn * 0.5 + np.array([sd * 0.9, 0, -0.25])
            dirs.append(dd / np.linalg.norm(dd))
        roots, dirs = np.array(roots), np.array(dirs)
        lens = 0.07 + 0.07 * (np.abs(th) / 0.42) + r.uniform(0, 0.015, n_)
        st = hair_curves(f'M_Stache.{s}', C, roots, dirs, lens, segs=7, radius=0.0012, droop=0.6, seed=sd + 9, clump=0.35)
        st.data.materials.append(M['hair'])
        parent_to_bone(st, rig, f'stache.{s}')
    n_ = 6500
    th = r.uniform(-0.8, 0.8, n_)
    z = 0.47 + 0.075 * r.random(n_) - 0.03 * (np.abs(th) / 0.8) ** 2 * 0
    roots, dirs = [], []
    for t_, z_ in zip(th, z):
        p, nn = surf(skin_sdf, t_, z_)
        roots.append(p - nn * 0.002)
        dd = nn * 0.35 + np.array([0.15 * np.sin(t_), -0.15, -1.0])
        dirs.append(dd / np.linalg.norm(dd))
    roots, dirs = np.array(roots), np.array(dirs)
    lens = (0.2 - 0.09 * (np.abs(th) / 0.8) ** 1.5) + r.uniform(0, 0.03, n_)
    bd = hair_curves('M_Beard', C, roots, dirs, lens, segs=8, radius=0.0013, droop=0.15, seed=13,
                     curl=lambda u: np.array([0, -0.35 * np.sin(np.pi * u) , 0]), clump=0.4)
    bd.data.materials.append(M['hair'])
    parent_to_bone(bd, rig, 'beard')

    # ---------------- body (robe, seated) + sash
    bo, P = part('M_Body', body_sdf, (0, -0.02, 0.2), C, n=40, radius=0.8, mats=[M['robe']])
    store_rest(bo)
    w = np.clip((P[:, 2] - 0.12) / 0.3, 0, 1)
    skin(bo, rig, {'root': 1 - w, 'spine': w})
    sash, P = part('M_Sash', lambda Q: smax(body_sdf(Q) - 0.01, np.abs(Q[:, 2] - 0.2) - 0.03, 0.01), (0, 0, 0.2), C, n=32,
                   radius=0.6, mats=[M['sash']])
    store_rest(sash)
    w = np.clip((P[:, 2] - 0.12) / 0.3, 0, 1)
    skin(sash, rig, {'root': 1 - w, 'spine': w})

    # ---------------- arms (wide sleeves) + hands
    for s, sd in (('L', 1), ('R', -1)):
        S, E, W, d = arm_pts(sd)
        sdf = lambda Q, S=S, E=E, W=W: smin(sd_capsule(Q, S, E, (0.068, 0.07)), sd_capsule(Q, E, W, (0.07, 0.082)), 0.03)
        ar, P = part(f'M_Arm.{s}', sdf, (S + W) / 2, C, n=30, radius=0.5, mats=[M['robe']], subd=None)
        # open the sleeve end so the hand comes out of it
        def inside(Q, E=E, W=W, d=d):
            return ((Q - W) @ d) > 0.035
        def edge(Q, E=E, W=W, d=d):
            t = (Q - W) @ d
            return Q - (t - 0.035)[:, None] * d[None]
        cut_sdf = sdf
        snap_opening(ar, cut_sdf, inside, edge, relax=6)
        store_rest(ar)
        so = ar.modifiers.new('Solid', 'SOLIDIFY'); so.thickness = 0.008; so.offset = -1.0; so.use_rim = True
        add_subsurf(ar, 1, 2)
        P = verts(ar)
        skin(ar, rig, chain_weights(P, [(f'upper_arm.{s}', S, E), (f'forearm.{s}', E, W)]))
        # hand: old soft hand, fingers together, thumb
        R = np.array(Vector((0, 0, -1)).rotation_difference(Vector(d)).to_matrix())
        mir = np.diag([-1, 1, 1]) if sd > 0 else np.eye(3)
        base = W + d * 0.0

        def hsdf(Q, R=R, base=base, mir=mir):
            Ql = ((Q - base) @ R) @ mir
            dd = sd_ellipsoid(Ql, (0, 0, -0.045), (0.022, 0.04, 0.05))
            dd = smin(dd, sd_capsule(Ql, (0, 0, 0.02), (0, 0, -0.02), 0.028), 0.02)
            dd = smin(dd, sd_capsule(Ql, (0.004, -0.03, -0.02), (0.008, -0.05, -0.05), (0.013, 0.011)), 0.01)
            return dd
        hn, P = part(f'M_Hand.{s}', hsdf, base + d * 0.04, C, n=18, radius=0.2, mats=[M['skin']])
        store_rest(hn)
        a = hn.data.attributes.new('blush', 'FLOAT', 'POINT'); a.data.foreach_set('value', np.full(len(P), 0.25, np.float32))
        skin(hn, rig, rigid(P, f'hand.{s}'))
    rig.ob.location = loc
    rig.ob.rotation_euler = (0, 0, yaw)
    return rig, M
