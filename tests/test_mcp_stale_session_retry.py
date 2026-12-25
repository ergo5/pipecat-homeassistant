import asyncio
import importlib.util
import pathlib
import sys
import types
import unittest


def _load_mcp_bridge():
    """Load mcp_bridge.py with minimal stubs so this test runs without Pipecat deps."""
    root = pathlib.Path(__file__).resolve().parents[1]
    mod_path = root / "addons" / "pipecat_assist" / "app" / "mcp_bridge.py"

    # Minimal stubs for third-party imports used at module import time.
    loguru = types.ModuleType("loguru")
    loguru.logger = types.SimpleNamespace(
        debug=lambda *a, **kw: None,
        info=lambda *a, **kw: None,
        warning=lambda *a, **kw: None,
        error=lambda *a, **kw: None,
    )
    sys.modules.setdefault("loguru", loguru)

    httpx = types.ModuleType("httpx")
    sys.modules.setdefault("httpx", httpx)

    mcp = types.ModuleType("mcp")
    mcp_client = types.ModuleType("mcp.client")
    mcp_sg = types.ModuleType("mcp.client.session_group")
    mcp_sg.StreamableHttpParameters = object
    mcp_shared = types.ModuleType("mcp.shared")
    mcp_exc = types.ModuleType("mcp.shared.exceptions")
    mcp_exc.MCPError = Exception
    sys.modules.setdefault("mcp", mcp)
    sys.modules.setdefault("mcp.client", mcp_client)
    sys.modules.setdefault("mcp.client.session_group", mcp_sg)
    sys.modules.setdefault("mcp.shared", mcp_shared)
    sys.modules.setdefault("mcp.shared.exceptions", mcp_exc)

    pipecat = types.ModuleType("pipecat")
    pipecat_adapters = types.ModuleType("pipecat.adapters")
    pipecat_llm_pkg = types.ModuleType("pipecat.adapters.llm")
    pipecat_schemas = types.ModuleType("pipecat.adapters.llm.schemas")
    pipecat_fn = types.ModuleType("pipecat.adapters.llm.schemas.function_schema")
    pipecat_fn.FunctionSchema = object
    pipecat_ts = types.ModuleType("pipecat.adapters.llm.schemas.tools_schema")
    pipecat_ts.ToolsSchema = object
    pipecat_services = types.ModuleType("pipecat.services")
    pipecat_llm = types.ModuleType("pipecat.services.llm_service")
    pipecat_llm.LLMService = object
    pipecat_mcp = types.ModuleType("pipecat.services.mcp_service")
    pipecat_mcp.MCPClient = object
    for name, mod in [
        ("pipecat", pipecat),
        ("pipecat.adapters", pipecat_adapters),
        ("pipecat.adapters.llm", pipecat_llm_pkg),
        ("pipecat.adapters.llm.schemas", pipecat_schemas),
        ("pipecat.adapters.llm.schemas.function_schema", pipecat_fn),
        ("pipecat.adapters.llm.schemas.tools_schema", pipecat_ts),
        ("pipecat.services", pipecat_services),
        ("pipecat.services.llm_service", pipecat_llm),
        ("pipecat.services.mcp_service", pipecat_mcp),
    ]:
        sys.modules.setdefault(name, mod)

    spec = importlib.util.spec_from_file_location("mcp_bridge_test_mod", mod_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


class _FakeClient:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


class TestMCPStaleSessionRetry(unittest.TestCase):
    def setUp(self):
        self.mod = _load_mcp_bridge()

    def test_retries_once_on_session_terminated(self):
        bridge = self.mod.HomeAssistantMCPBridge(url="http://example/mcp", name="test-mcp")
        events = []

        first_client = _FakeClient([RuntimeError("Error calling mcp tool get_home_status: Session terminated")])
        second_client = _FakeClient(['{"ok": true}'])
        bridge.client = first_client

        async def fake_close():
            events.append("close")
            bridge.client = None

        async def fake_start():
            events.append("start")
            bridge.client = second_client

        bridge.close = fake_close
        bridge.start = fake_start

        result = asyncio.run(bridge.call_tool("get_home_status", {}))
        self.assertEqual(result, '{"ok": true}')
        self.assertEqual(events, ["close", "start"])
        self.assertEqual(len(first_client.calls), 1)
        self.assertEqual(len(second_client.calls), 1)

    def test_does_not_retry_on_regular_tool_error(self):
        bridge = self.mod.HomeAssistantMCPBridge(url="http://example/mcp", name="test-mcp")
        events = []
        bridge.client = _FakeClient([RuntimeError("Encja nie ma etykiety ai_mcp")])

        async def fake_close():
            events.append("close")

        async def fake_start():
            events.append("start")

        bridge.close = fake_close
        bridge.start = fake_start

        with self.assertRaisesRegex(RuntimeError, "ai_mcp"):
            asyncio.run(bridge.call_tool("set_light", {"light_id": "x"}))
        self.assertEqual(events, [])

    def test_propagates_second_stale_session_error(self):
        bridge = self.mod.HomeAssistantMCPBridge(url="http://example/mcp", name="test-mcp")
        events = []
        first_client = _FakeClient([RuntimeError("Session terminated")])
        second_client = _FakeClient([RuntimeError("Session terminated")])
        bridge.client = first_client

        async def fake_close():
            events.append("close")
            bridge.client = None

        async def fake_start():
            events.append("start")
            bridge.client = second_client

        bridge.close = fake_close
        bridge.start = fake_start

        with self.assertRaisesRegex(RuntimeError, "Session terminated"):
            asyncio.run(bridge.call_tool("get_home_status", {}))
        self.assertEqual(events, ["close", "start"])


if __name__ == "__main__":
    unittest.main()
