"""Thin Model Context Protocol (MCP) server for RoboTaskBench (`rtb mcp`)."""

from .server import TOOLS, dispatch_jsonrpc, serve_stdio

__all__ = ["TOOLS", "dispatch_jsonrpc", "serve_stdio"]
