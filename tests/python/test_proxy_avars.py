#
# Proxy avars: rigexec.proxy_source, is_proxy_avar and authoritative_avar.
#
# A proxy avar is an avar with one connection to an avar of a control; the
# rule is the walk the evaluator makes when it binds a connected input
# (libs/rigExec/internal/bakedProgramImpl.h, RigExecBakedClassifyInput), so
# the last group checks the two agree: the proxy's control follows a value
# authored on the source, and ignores one authored on the proxy.
#
import sys

import rigexec_test_env
rigexec_test_env.SetupPluginTest()

from pxr import Plug, Sdf, Usd  # noqa: E402

import rigexec  # noqa: E402

_STAGE = '''#usda 1.0
def Xform "Asset"
{
    def RigExecRoot "Rig"
    {
        def Scope "Controls"
        {
            def RigExecControl "Main"
            {
                custom double avars:ikfk = 0
                double avars:rz = 0
            }
            def RigExecControl "Arm"
            {
                custom double avars:ikfk.connect = </Asset/Rig/Controls/Main.avars:ikfk>
                double avars:rz.connect = </Asset/Rig/Controls/Main.avars:rz>
                matrix4d rest:space = ( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 5, 0, 1) )
            }
            def RigExecControl "Tip"
            {
                matrix4d rest:space = ( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (2, 5, 0, 1) )
            }
            def RigExecControl "Relay"
            {
                double avars:rz.connect = </Asset/Rig/Controls/Arm.avars:rz>
            }
            def RigExecControl "Driven"
            {
                double avars:tx.connect = </Asset/Rig/Math.outputs:result>
                double avars:ty.connect = </Asset/Rig/Joints/Seg1.avars:ty>
                double avars:tz.connect = [
                    </Asset/Rig/Controls/Main.avars:rz>,
                    </Asset/Rig/Controls/Main.avars:ikfk>,
                ]
                double avars:rx.connect = </Asset/Rig/Controls/Driven.avars:ry>
                double avars:ry.connect = </Asset/Rig/Controls/Driven.avars:rx>
                double avars:sx.connect = </Asset/Rig/Controls/Gone.avars:sx>
                custom double rig:gain.connect = </Asset/Rig/Controls/Main.avars:rz>
            }
        }
        def Scope "Math"
        {
            custom double outputs:result = 2
        }
        def Scope "Solvers"
        {
            def RigExecFkChain "ArmFK"
            {
                rel rigExec:controls = [
                    </Asset/Rig/Controls/Arm>,
                    </Asset/Rig/Controls/Tip>,
                ]
                rel rigExec:joints = [
                    </Asset/Rig/Joints/Seg1>,
                    </Asset/Rig/Joints/Seg1/Seg2>,
                ]
            }
        }
        def Scope "Joints"
        {
            def RigExecJoint "Seg1"
            {
                matrix4d rest:space = ( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 5, 0, 1) )

                def RigExecJoint "Seg2"
                {
                    matrix4d rest:space = ( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (2, 0, 0, 1) )
                }
            }
        }
    }
}
'''
_CONTROLS = "/Asset/Rig/Controls/"
_SEG2 = "/Asset/Rig/Joints/Seg1/Seg2"


def _Check(condition, message):
    if not condition:
        raise AssertionError(message)


def _RegisterSchema():
    if len(sys.argv) > 1:
        Plug.Registry().RegisterPlugins(sys.argv[1])
    _Check(Usd.SchemaRegistry().IsConcrete("RigExecControl"),
           "RigExecControl schema is not registered")


def _Stage():
    layer = Sdf.Layer.CreateAnonymous("proxy.usda")
    layer.ImportFromString(_STAGE)
    return Usd.Stage.Open(layer)


def TestResolution():
    stage = _Stage()
    main = stage.GetPrimAtPath(_CONTROLS + "Main")
    arm = stage.GetPrimAtPath(_CONTROLS + "Arm")
    relay = stage.GetPrimAtPath(_CONTROLS + "Relay")
    driven = stage.GetPrimAtPath(_CONTROLS + "Driven")
    source = main.GetAttribute("avars:rz")
    proxy = arm.GetAttribute("avars:rz")

    _Check(rigexec.proxy_source(proxy) == source
           and rigexec.proxy_source(arm, "avars:rz") == source,
           "one connection to a control's avar, by attribute or by name")
    _Check(rigexec.is_proxy_avar(proxy)
           and rigexec.authoritative_avar(arm, "avars:rz") == source,
           "the proxy answers with its source")
    _Check(rigexec.proxy_source(arm, "avars:ikfk")
           == main.GetAttribute("avars:ikfk"), "a custom avar is one too")
    _Check(rigexec.proxy_source(relay, "avars:rz") == source,
           "a proxy of a proxy reaches the authoritative avar")

    _Check(rigexec.proxy_source(source) is None
           and not rigexec.is_proxy_avar(source)
           and rigexec.authoritative_avar(source) == source,
           "an unconnected avar is its own authority")
    for name, why in (("avars:tx", "an operator output"),
                      ("avars:ty", "a joint's avar"),
                      ("avars:tz", "two connections"),
                      ("avars:rx", "a loop"),
                      ("avars:sx", "a source that does not exist"),
                      ("rig:gain", "an attribute that is not an avar")):
        attr = driven.GetAttribute(name)
        _Check(rigexec.proxy_source(attr) is None
               and rigexec.authoritative_avar(driven, name) == attr,
               "%s is not a proxy" % why)
    joint = stage.GetPrimAtPath(_SEG2).GetAttribute("avars:rz")
    joint.AddConnection(source.GetPath())
    _Check(rigexec.proxy_source(joint) is None,
           "a joint's avar a control drives is not a proxy")
    joint.ClearConnections()
    _Check(rigexec.proxy_source(driven, "avars:none") is None
           and rigexec.proxy_source(Usd.Attribute()) is None,
           "nor is an attribute that is not there")


def TestEvaluatorReadsTheSource():
    stage = _Stage()
    source = stage.GetAttributeAtPath(_CONTROLS + "Main.avars:rz")
    proxy = stage.GetAttributeAtPath(_CONTROLS + "Arm.avars:rz")

    def Origin():
        rig = rigexec.Rig(stage, "/Asset/Rig")
        rig.compile()
        return tuple(rig.evaluate(-1).joint_frame(_SEG2, True).origin)

    def Near(a, b):
        return all(abs(x - y) < 1e-6 for x, y in zip(a, b))

    _Check(Near(Origin(), (2.0, 5.0, 0.0)), "rest: %s" % (Origin(),))
    source.Set(90.0)
    _Check(Near(Origin(), (0.0, 7.0, 0.0)),
           "the proxy's control follows the source: %s" % (Origin(),))
    proxy.Set(45.0)
    _Check(Near(Origin(), (0.0, 7.0, 0.0)),
           "and a value on the proxy itself is not read: %s" % (Origin(),))


def main():
    _RegisterSchema()
    groups = [
        ("resolution", TestResolution),
        ("the evaluator reads the source", TestEvaluatorReadsTheSource),
    ]
    for name, fn in groups:
        fn()
        print("  ok: %s" % name)
    print("RIGEXEC_PROXY_AVARS_OK (%d groups)" % len(groups))
    return 0


if __name__ == "__main__":
    sys.exit(main())
