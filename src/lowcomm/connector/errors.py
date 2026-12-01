"""Domain errors. Each has a stable ``code`` so it can cross the network and be
rebuilt on the other side as the same exception type."""

from typing import ClassVar


class ConnectorError(Exception):
    code: ClassVar[str] = "connector_error"


class UnknownNode(ConnectorError):
    """The node id isn't registered, or the node timed out. Register again."""

    code = "unknown_node"


class UnknownLease(ConnectorError):
    code = "unknown_lease"


class StaleLease(ConnectorError):
    """The lease expired or was released; its task may already be elsewhere."""

    code = "stale_lease"


class UnknownTask(ConnectorError):
    code = "unknown_task"


class TaskNotDone(ConnectorError):
    code = "task_not_done"


class BadRequest(ConnectorError):
    code = "bad_request"


class Unauthorized(ConnectorError):
    code = "unauthorized"


class PayloadTooLarge(ConnectorError):
    code = "payload_too_large"


class Forbidden(ConnectorError):
    """The key is valid but its role may not call this method."""

    code = "forbidden"


class UnknownRoom(ConnectorError):
    code = "unknown_room"


ERRORS: dict[str, type[ConnectorError]] = {
    cls.code: cls
    for cls in (
        ConnectorError,
        UnknownNode,
        UnknownLease,
        StaleLease,
        UnknownTask,
        TaskNotDone,
        BadRequest,
        Unauthorized,
        PayloadTooLarge,
        Forbidden,
        UnknownRoom,
    )
}
