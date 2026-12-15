"""End-to-end RigExecSpringIk from Python.

Authors a four-joint zig-zag leg, three controls, and a spring IK solver
entirely through the rigexec package, animates the effector, and asserts
through the native Rig wrapper that the rest pose is reproduced, that the
foot reaches the effector with the bone lengths kept, that the two inner
joints share the bend as inputs:bias says, and that inputs:maxReach holds
the leg short of straight.

Usage:
    python test_rigexec_spring_ik.py [schema_resources_dir]
"""

import math
import pathlib
import sys

# The environment bootstrap (USD site-packages, build-tree python directory,
# DLL directories) is shared with the main binding test.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from test_rigexec_python import _setup_environment  # noqa: E402


def _translate(x, y, z):
    """Row-vector identity rotation with translation in the last row."""
    return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1]


def _sub(a, b):
    return [p - q for p, q in zip(a, b)]


def _dot(a, b):
    return sum(p * q for p, q in zip(a, b))


def _norm(v):
    return math.sqrt(_dot(v, v))


def _close(a, b, eps=1e-4):
    return abs(a - b) < eps


def _bend(a, b, c):
    """The angle at b between the bones a->b and b->c."""
    u, v = _sub(b, a), _sub(c, b)
    return math.acos(_dot(u, v) / (_norm(u) * _norm(v)))


def main():
    plugin_dir = sys.argv[1] if len(sys.argv) > 1 else None
    _setup_environment()

    from pxr import Usd
    import rigexec

    rigexec.load_schema_plugin(plugin_dir)
    assert "RigExecSpringIk" in rigexec.schema.names()

    stage = Usd.Stage.CreateInMemory()
    builder = rigexec.Builder.create(stage, "/Rig")

    # A zig-zag leg in the XY plane.
    world = [(0, 6, 0), (1.2, 4, 0), (-0.2, 2, 0), (0.6, 0.4, 0)]
    joints = [builder.add_joint("J%d" % i, _translate(*point))
              for i, point in enumerate(world)]
    root = builder.add_control("Root", _translate(*world[0]))
    foot = builder.add_control("Foot", _translate(*world[3]))
    pole = builder.add_control("Pole", _translate(4, 4, 0))

    leg = builder.add_spring_ik("Leg", root, foot, pole, joints=joints)
    assert leg.valid and leg.path == "/Rig/Solvers/Leg", leg.path
    leg.set_bias(0.25)

    prim = stage.GetPrimAtPath(leg.path)
    assert prim.GetTypeName() == "RigExecSpringIk", prim.GetTypeName()
    assert [str(p) for p in prim.GetRelationship("rigExec:joints").GetTargets()] \
        == [j.path for j in joints]
    assert [str(p) for p in
            prim.GetRelationship("rigExec:effectorControl").GetTargets()] \
        == [foot.path]
    assert _close(prim.GetAttribute("inputs:bias").Get(), 0.25)
    assert _close(prim.GetAttribute("inputs:maxReach").Get(), 1.0)

    # Animate: rest at frame 0; at frame 100 the foot lifts 2 (the leg
    # folds); at frame 200 it drops 3, past the leg's length.
    ty = stage.GetPrimAtPath(foot.path).GetAttribute("avars:ty")
    assert ty.IsValid()
    for t, v in [(0, 0.0), (100, 2.0), (200, -3.0)]:
        ty.Set(v, Usd.TimeCode(t))

    rig = rigexec.Rig(stage, "/Rig")
    rig.compile()

    lengths = [_norm(_sub(world[i + 1], world[i])) for i in range(3)]
    rest_bends = [_bend(world[j - 1], world[j], world[j + 1]) for j in (1, 2)]

    def origins(pose):
        frames = [pose.joint_frame(j.path) for j in joints]
        assert all(f.valid and not f.degenerate for f in frames)
        points = [list(f.origin) for f in frames]
        for i in range(3):
            assert _close(_norm(_sub(points[i + 1], points[i])), lengths[i]), i
        return points

    # Frame 0: the rest pose, orientation included.
    pose0 = rig.evaluate(0)
    assert len(pose0.solver_frames(leg.path)) == 4
    for point, j in zip(world, joints):
        f = pose0.joint_frame(j.path)
        assert all(_close(a, b) for a, b in zip(f.origin, point)), f.origin
        assert all(_close(a, b) for a, b in
                   zip(_sub(f.x_axis, f.origin), (1, 0, 0))), f.x_axis

    # Frame 100: the foot is on the effector, and both inner joints have
    # moved the same fraction of the way to folded, each by its weight.
    points = origins(rig.evaluate(100))
    assert all(_close(a, b) for a, b in zip(points[3], (0.6, 2.4, 0))), points
    weights = (1.25, 1.75)
    f = [(_bend(points[j - 1], points[j], points[j + 1]) - rest_bends[j - 1])
         / (weights[j - 1] * (math.pi - rest_bends[j - 1])) for j in (1, 2)]
    assert 0.0 < f[0] < 1.0 and _close(f[0], f[1], 1e-3), f

    # Frame 200: out of reach, the leg is straight towards the effector.
    chain = sum(lengths)
    aim = _sub((0.6, -2.6, 0), world[0])
    aim = [a / _norm(aim) for a in aim]
    points = origins(rig.evaluate(200))
    assert all(_close(p, w + chain * a, 1e-3)
               for p, w, a in zip(points[3], world[0], aim)), points

    # inputs:maxReach holds the foot that fraction of the length away.
    leg.set_max_reach(0.9)
    assert _close(prim.GetAttribute("inputs:maxReach").Get(), 0.9)
    points = origins(rig.evaluate(200))
    assert all(_close(p, w + 0.9 * chain * a, 1e-3)
               for p, w, a in zip(points[3], world[0], aim)), points

    # A five-joint leg: the second inner joint has no weight and keeps its
    # rest bend, and a twist of 90 degrees takes the leg out of its plane.
    long_stage = Usd.Stage.CreateInMemory()
    builder = rigexec.Builder.create(long_stage, "/Rig")
    world = [(0, 8, 0), (1.2, 6, 0), (-0.2, 4, 0), (0.9, 2.2, 0), (0.2, 0.5, 0)]
    joints = [builder.add_joint("J%d" % i, _translate(*point))
              for i, point in enumerate(world)]
    root = builder.add_control("Root", _translate(*world[0]))
    foot = builder.add_control("Foot", _translate(*world[4]))
    pole = builder.add_control("Pole", _translate(5, 5, 0))
    leg = builder.add_spring_ik("Leg", root, foot, pole, joints=joints)
    leg.set_bend_weights([1.0, 0.0, 2.0])
    prim = long_stage.GetPrimAtPath(leg.path)
    assert list(prim.GetAttribute("inputs:bendWeights").Get()) == [1, 0, 2]
    ty = long_stage.GetPrimAtPath(foot.path).GetAttribute("avars:ty")
    twist = prim.GetAttribute("inputs:twist")
    for t, lift, turn in [(0, 0.0, 0.0), (100, 1.5, 0.0), (200, 1.5, 90.0)]:
        ty.Set(lift, Usd.TimeCode(t))
        twist.Set(turn, Usd.TimeCode(t))
    rig = rigexec.Rig(long_stage, "/Rig")
    rig.compile()

    def chain(time):
        pose = rig.evaluate(time)
        assert len(pose.solver_frames(leg.path)) == 5
        frames = [pose.joint_frame(j.path) for j in joints]
        assert all(f.valid and not f.degenerate for f in frames)
        return [list(f.origin) for f in frames]

    points = chain(0)
    assert all(_close(a, b) for p, w in zip(points, world)
               for a, b in zip(p, w)), points
    points = chain(100)
    assert all(_close(a, b) for a, b in zip(points[4], (0.2, 2.0, 0))), points
    assert _close(_bend(points[1], points[2], points[3]),
                  _bend(world[1], world[2], world[3]), 1e-3)
    assert not _close(_bend(points[0], points[1], points[2]),
                      _bend(world[0], world[1], world[2]), 1e-2)
    assert all(_close(p[2], 0.0) for p in points), points
    turned = chain(200)
    assert all(_close(a, b) for a, b in zip(turned[4], points[4])), turned
    assert abs(turned[2][2]) > 0.1, turned

    print("OK: spring IK end to end from Python")


if __name__ == "__main__":
    main()
