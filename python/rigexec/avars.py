"""Proxy avars: one animated value shown on more than one control.

A proxy avar is a control's avar with a single connection to another
control's avar.
The evaluator reads a connected input from the far end of its connection
chain, so the connected attribute holds no animation of its own: the avar
at the end of the chain is the authoritative one, and a host that lets an
animator edit, key or reset the proxy authors on that attribute instead.

The connection alone makes a proxy; no metadata is read. Any other
connection (to an operator's output or a joint's avar, or from a joint's
avar to a control's) is the rig's own wiring and is not a proxy.

This module is pure Python over pxr.Usd and authors nothing.
"""

AVAR_NAMESPACE = "avars:"

CONTROL_TYPE = "RigExecControl"


def _attribute(prim_or_attribute, name):
    if name is None:
        return prim_or_attribute
    return prim_or_attribute.GetAttribute(name)


def _is_control_avar(attribute):
    return bool(attribute
                and attribute.GetName().startswith(AVAR_NAMESPACE)
                and attribute.GetPrim().GetTypeName() == CONTROL_TYPE)


def proxy_source(prim_or_attribute, name=None):
    """The authoritative avar a proxy avar stands for, or None.

    Takes a Usd.Attribute, or a Usd.Prim and an avar name. Follows the
    attribute's connection while each attribute on the way has exactly one,
    the walk the evaluator makes when it binds a connected input, and
    returns the attribute the chain ends on. None when the attribute is
    not a control's avar, is not connected, has several connections, or when the
    chain loops or reaches anything other than an avar of a control.
    """
    attribute = _attribute(prim_or_attribute, name)
    if not _is_control_avar(attribute):
        return None
    stage = attribute.GetStage()
    source = attribute
    visited = set()
    while source.HasAuthoredConnections():
        connections = source.GetConnections()
        if len(connections) != 1 or source.GetPath() in visited:
            return None
        visited.add(source.GetPath())
        source = stage.GetAttributeAtPath(connections[0])
        if not _is_control_avar(source):
            return None
    return source if visited else None


def is_proxy_avar(prim_or_attribute, name=None):
    """Whether the avar is a proxy of another control's avar."""
    return proxy_source(prim_or_attribute, name) is not None


def authoritative_avar(prim_or_attribute, name=None):
    """Where an edit of the avar belongs: a proxy's source, else itself."""
    return (proxy_source(prim_or_attribute, name)
            or _attribute(prim_or_attribute, name))
