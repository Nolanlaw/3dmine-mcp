"""Workspace, plan execution and client internals."""

from .client import MineClient
from .workspace import Workspace

# Both the public client and nested native phases use this same factory.
MineClient.workspace_type = Workspace
