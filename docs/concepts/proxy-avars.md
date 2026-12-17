---
title: Proxy avars
summary: One animated value shown on several controls, authored as a single connection, and what a host does when an animator edits it.
order: 40
---

A proxy avar is a control's avar with one connection to another
control's avar. It shows a value that lives elsewhere: an IK/FK dial
kept on the limb's root and offered again on the hand and the elbow, or
a rotation two controls share. USD has no alias attribute, so the rig
keeps ONE authoritative avar and connects the others to it.

## Authoring

One connection, from the proxy to the authoritative avar:

```usda
def RigExecControl "Main"
{
    double avars:rz = 0
}

def RigExecControl "Arm"
{
    double avars:rz.connect = </Asset/Rig/Controls/Main.avars:rz>
}
```

The connection alone defines the proxy. No metadata is needed and none is
read. The two avars usually share a name and need not. A
proxy can be a schema avar (`avars:rz`) or a custom one (`avars:ikfk`),
and a proxy may be connected to another proxy: the authoritative avar is
the one at the end of the chain.

Animation is authored on the authoritative avar and nowhere else. The
evaluator reads a connected input from the far end of its connection
chain, so a value or a key on the proxy itself is not read. Give the
authoritative avar a default, as every schema avar has: the evaluator
falls back along the chain to the nearest attribute that holds a value
only when the end of the chain holds none.

[proxy_avars.usda](../examples/proxy_avars.usda) is a two-joint FK chain
whose first control carries `avars:rz` and `avars:ikfk` as proxies of
another control's.

## What a host does

A host that lets an animator act on a proxy acts on its source:

- an edit, a key and a reset author the authoritative avar,
- the value, the key markers and the curve shown for the proxy are the
  authoritative avar's,
- undo restores the authoritative avar,
- nothing is authored on the connected attribute.

The rule lives in the `rigexec` Python package, so every host resolves a
proxy the same way:

```python
import rigexec

source = rigexec.proxy_source(prim, "avars:rz")   # None when not a proxy
rigexec.is_proxy_avar(attribute)
target = rigexec.authoritative_avar(attribute)    # the source, or itself
```

Each takes a `Usd.Attribute`, or a prim and an avar name. They follow the
connection while each attribute on the way has exactly one, the walk the
evaluator makes, and stop on a loop.

In usdview the Avar Editor lists a proxy on the control that carries it,
underlines its name and names the source control in the panel note; the
field, the key badge, Reset, the timeline's key marks, the graph editor,
the marking menu's Key and Zero, the picker's switches and the gizmo
handles all work on the source. A control with two channels that share one
source gets no gizmo: one drag would write that source twice. For the same
reason, of several selected controls that share a source only the first one
selected moves with the gizmo.

## What is not a proxy

A connection to anything other than an avar of a
[control](../nodes/control.md) is the rig's own wiring, and the avar is
driven, not shared:

- a connection to an operator's output, such as a math node or a solver,
- a connection to a joint's avar, or from a joint's avar to a control's,
- an avar with several connections,
- an attribute outside the `avars:` namespace.

`rigexec.proxy_source` answers `None` for each, and a host keeps whatever
it does for a driven channel: usdview declines to put a gizmo on the
control and says which avar is connected.
