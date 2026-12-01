"""Shared Blender helpers: scene reset, render setup, node helpers, quad-sphere SDF meshing."""
import bpy, bmesh, math
import numpy as np
from mathutils import Vector, Matrix, Euler

FPS = 24
FRAMES = 492


def T(sec):
    """seconds -> Blender frame number (frame 1 = t 0)."""
    return 1 + sec * FPS


# ---------------------------------------------------------------- scene
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.fps = FPS
    sc.frame_start, sc.frame_end = 1, FRAMES
    return sc


def setup_render(sc, samples=64, res=(1920, 1080), pct=100):
    sc.render.engine = 'CYCLES'
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'METAL'
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == 'METAL'
    try:
        prefs.use_metalrt = True
    except Exception:
        pass
    c = sc.cycles
    c.device = 'GPU'
    c.samples = samples
    c.use_adaptive_sampling = True
    c.adaptive_threshold = 0.02
    c.use_denoising = True
    try:
        c.denoiser = 'OPENIMAGEDENOISE'
        c.denoising_use_gpu = True
        c.denoising_prefilter = 'ACCURATE'
        c.denoising_quality = 'HIGH'
    except Exception:
        pass
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces = 8, 3, 3
    c.transmission_bounces, c.volume_bounces, c.transparent_max_bounces = 6, 1, 16
    c.sample_clamp_indirect = 4.0
    c.sample_clamp_direct = 0.0
    c.blur_glossy = 1.0
    c.caustics_reflective = c.caustics_refractive = False
    c.volume_step_rate = 4.0
    c.volume_preview_step_rate = 4.0
    c.use_auto_tile = False
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = pct
    sc.render.film_transparent = False
    sc.render.use_motion_blur = True
    sc.render.motion_blur_shutter = 0.5
    sc.render.use_persistent_data = True
    vs = sc.view_settings
    vs.view_transform = 'AgX'
    try:
        vs.look = 'AgX - Medium High Contrast'
    except Exception:
        pass
    sc.render.image_settings.file_format = 'PNG'
    sc.render.image_settings.color_depth = '16'
    sc.render.image_settings.compression = 15


# ---------------------------------------------------------------- nodes
class NB:
    """Tiny node-tree builder. n = NB(mat); x = n.node('ShaderNodeX', loc, **inputs)."""

    def __init__(self, tree):
        self.t = tree
        self.nodes, self.links = tree.nodes, tree.links
        self.x = 0

    def node(self, kind, *ins, **kw):
        nd = self.nodes.new(kind)
        nd.location = (self.x, len(self.nodes) * -40)
        self.x += 20
        props = kw.pop('props', {})
        for k, v in props.items():
            setattr(nd, k, v)
        for k, v in kw.items():
            self.set(nd.inputs[k], v)
        for i, v in enumerate(ins):
            if v is not None:
                self.set(nd.inputs[i], v)
        return nd

    def set(self, sock, v):
        if hasattr(v, 'is_output') or isinstance(v, bpy.types.NodeSocket):
            self.links.new(v, sock)
        elif isinstance(v, bpy.types.Node):
            self.links.new(v.outputs[0], sock)
        else:
            try:
                sock.default_value = v
            except (TypeError, ValueError):
                if hasattr(v, '__len__') and len(v) == 3:
                    sock.default_value = tuple(v) + (1.0,)
                elif hasattr(v, '__len__') and len(v) == 4:
                    sock.default_value = tuple(v[:3])
                elif not hasattr(v, '__len__'):
                    sock.default_value = (v,) * len(sock.default_value)
                else:
                    raise

    # math helpers
    def math(self, op, a, b=0.0, c=0.0, clamp=False):
        return self.node('ShaderNodeMath', a, b, c, props={'operation': op, 'use_clamp': clamp}).outputs[0]

    def vmath(self, op, a, b=(0, 0, 0)):
        nd = self.node('ShaderNodeVectorMath', a, b, props={'operation': op})
        return nd.outputs[1] if op in ('DOT_PRODUCT', 'LENGTH', 'DISTANCE') else nd.outputs[0]

    def smooth(self, x, a, b):
        nd = self.node('ShaderNodeMapRange', props={'interpolation_type': 'SMOOTHSTEP'})
        self.set(nd.inputs['Value'], x)
        nd.inputs['From Min'].default_value = a
        nd.inputs['From Max'].default_value = b
        return nd.outputs['Result']

    def mix(self, fac, a, b, blend='MIX'):
        nd = self.node('ShaderNodeMix', props={'data_type': 'RGBA', 'blend_type': blend})
        self.set(nd.inputs[0], fac)
        self.set(nd.inputs[6], a)
        self.set(nd.inputs[7], b)
        return nd.outputs[2]

    def ramp(self, fac, stops):
        nd = self.node('ShaderNodeValToRGB')
        self.set(nd.inputs[0], fac)
        cr = nd.color_ramp
        while len(cr.elements) > 1:
            cr.elements.remove(cr.elements[-1])
        for i, (p, col) in enumerate(stops):
            e = cr.elements[0] if i == 0 else cr.elements.new(p)
            e.position = p
            e.color = tuple(col) + (1.0,) if len(col) == 3 else col
        return nd.outputs[0]

    def noise(self, vec=None, scale=5.0, detail=4.0, rough=0.5, dim='3D', w=None):
        nd = self.node('ShaderNodeTexNoise', props={'noise_dimensions': dim})
        if vec is not None:
            self.set(nd.inputs['Vector'], vec)
        nd.inputs['Scale'].default_value = scale
        nd.inputs['Detail'].default_value = detail
        nd.inputs['Roughness'].default_value = rough
        if w is not None and 'W' in nd.inputs:
            nd.inputs['W'].default_value = w
        return nd

    def out(self, shader, volume=None, disp=None):
        o = self.node('ShaderNodeOutputMaterial')
        self.set(o.inputs['Surface'], shader)
        if volume is not None:
            self.set(o.inputs['Volume'], volume)
        if disp is not None:
            self.set(o.inputs['Displacement'], disp)
        return o


def new_mat(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.node_tree.nodes.clear()
    return m, NB(m.node_tree)


def principled(n, **kw):
    return n.node('ShaderNodeBsdfPrincipled', **kw)


def hexc(h, a=None):
    h = h.lstrip('#')
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    c = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return tuple(c) if a is None else tuple(c) + (a,)


# ---------------------------------------------------------------- meshes
def mesh_obj(name, verts, faces, coll=None, smooth=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces])
    me.update()
    if smooth:
        me.shade_smooth()
    ob = bpy.data.objects.new(name, me)
    (coll or bpy.context.scene.collection).objects.link(ob)
    return ob


def quad_sphere(n):
    """Cube-sphere: 6 faces of n x n quads, shared edges welded. Returns (unit verts Nx3, faces)."""
    verts, index = [], {}
    faces = []

    def vid(p):
        key = tuple(np.round(p, 6))
        if key not in index:
            index[key] = len(verts)
            verts.append(p)
        return index[key]

    g = np.linspace(-1, 1, n + 1)
    axes = [(0, 1, 2, 1), (0, 1, 2, -1), (1, 2, 0, 1), (1, 2, 0, -1), (2, 0, 1, 1), (2, 0, 1, -1)]
    for a, b, c, s in axes:
        ids = np.zeros((n + 1, n + 1), int)
        for i, u in enumerate(g):
            for j, v in enumerate(g):
                p = np.zeros(3)
                p[a], p[b], p[c] = u, v, s
                ids[i, j] = vid(p)
        for i in range(n):
            for j in range(n):
                q = [ids[i, j], ids[i + 1, j], ids[i + 1, j + 1], ids[i, j + 1]]
                faces.append(q if s > 0 else q[::-1])
    V = np.array(verts, float)
    # equal-angle warp for even quads
    W = np.tan(V * math.pi / 4)
    W /= np.linalg.norm(W, axis=1, keepdims=True)
    return W, faces


def neighbours(nv, faces):
    nb = [set() for _ in range(nv)]
    for f in faces:
        for k in range(len(f)):
            a, b = f[k], f[(k + 1) % len(f)]
            nb[a].add(b)
            nb[b].add(a)
    return [np.array(sorted(s)) for s in nb]


def sdf_grad(sdf, P, h=1e-3):
    g = np.zeros_like(P)
    for k in range(3):
        d = np.zeros(3)
        d[k] = h
        g[:, k] = (sdf(P + d) - sdf(P - d)) / (2 * h)
    n = np.linalg.norm(g, axis=1, keepdims=True) + 1e-12
    return g / n


def sdf_mesh(sdf, center, n=48, radius=2.0, relax=30, iters=40):
    """Shrink a quad sphere onto an SDF (star-shaped around center), then relax tangentially
    while re-projecting: gives an even all-quad mesh with no poles or seams."""
    U, faces = quad_sphere(n)
    c = np.array(center, float)
    # radial search for surface
    lo = np.zeros(len(U))
    hi = np.full(len(U), radius)
    for _ in range(iters):
        mid = (lo + hi) / 2
        d = sdf(c + U * mid[:, None])
        inside = d < 0
        lo = np.where(inside, mid, lo)
        hi = np.where(inside, hi, mid)
    P = c + U * ((lo + hi) / 2)[:, None]
    nb = neighbours(len(P), faces)
    for _ in range(relax):
        avg = np.array([P[x].mean(0) for x in nb])
        nrm = sdf_grad(sdf, P)
        dlt = avg - P
        dlt -= (dlt * nrm).sum(1, keepdims=True) * nrm
        P = P + 0.6 * dlt
        for _ in range(3):  # project back
            P = P - sdf(P)[:, None] * sdf_grad(sdf, P)
    return P, faces


# SDF primitives (numpy, vectorised over Nx3)
def sd_ellipsoid(P, c, r):
    q = (P - np.array(c)) / np.array(r)
    k0 = np.linalg.norm(q, axis=1)
    k1 = np.linalg.norm(q / np.array(r), axis=1)
    return k0 * (k0 - 1.0) / (k1 + 1e-9)


def sd_capsule(P, a, b, r):
    a, b = np.array(a, float), np.array(b, float)
    pa, ba = P - a, b - a
    h = np.clip((pa @ ba) / (ba @ ba), 0, 1)
    rr = r if np.isscalar(r) else (r[0] + (r[1] - r[0]) * h)
    return np.linalg.norm(pa - h[:, None] * ba, axis=1) - rr


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def add_subsurf(ob, lv=1, rlv=2):
    m = ob.modifiers.new('Subd', 'SUBSURF')
    m.levels, m.render_levels = lv, rlv
    return m


def link(ob, coll):
    for c in ob.users_collection:
        c.objects.unlink(ob)
    coll.objects.link(ob)


def coll(name):
    c = bpy.data.collections.get(name) or bpy.data.collections.new(name)
    if c.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(c)
    return c
