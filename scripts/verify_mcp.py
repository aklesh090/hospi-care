"""P3 acceptance script: connects via real MCP stdio_client and calls all 13 tools."""

import asyncio
from datetime import date, timedelta
import json
import os
from pathlib import Path
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from scripts.seed import next_valid_day


def _parse_result(res) -> dict:
    if getattr(res, "structured_content", None):
        return res.structured_content
    text = res.content[0].text
    return json.loads(text)


async def run_verification() -> dict[str, dict]:
    root = Path(__file__).resolve().parent.parent
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server.server"],
        cwd=str(root),
        env={**os.environ},
    )

    results: dict[str, dict] = {}
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools_resp = await session.list_tools()
            tool_names = [t.name for t in tools_resp.tools]
            assert len(tool_names) == 13, f"Expected 13 tools, got {tool_names}"

            results["search_kb"] = _parse_result(
                await session.call_tool("search_kb", {"query": "OPD timings"})
            )
            results["list_departments"] = _parse_result(
                await session.call_tool("list_departments", {})
            )
            results["find_doctors"] = _parse_result(
                await session.call_tool("find_doctors", {"name": "Mehta"})
            )
            mehta_id = results["find_doctors"]["data"]["doctors"][0]["id"]

            target_date = next_valid_day(date.today() + timedelta(days=1), (0, 1, 2, 3, 4, 5)).isoformat()
            results["get_doctor_schedule"] = _parse_result(
                await session.call_tool("get_doctor_schedule", {"doctor_id": mehta_id})
            )
            results["check_availability"] = _parse_result(
                await session.call_tool(
                    "check_availability",
                    {"doctor_id": mehta_id, "date": target_date, "preferred_time": "10:15"},
                )
            )
            results["verify_patient"] = _parse_result(
                await session.call_tool(
                    "verify_patient", {"phone": "9876543210", "dob": "1992-05-14"}
                )
            )
            results["register_patient_dup"] = _parse_result(
                await session.call_tool(
                    "register_patient",
                    {"name": "Aarav Sharma", "phone": "9876543210", "dob": "1992-05-14"},
                )
            )
            # Re-verify primary seeded patient after dup check
            results["verify_patient"] = _parse_result(
                await session.call_tool(
                    "verify_patient", {"phone": "9876543210", "dob": "1992-05-14"}
                )
            )
            results["book_appointment"] = _parse_result(
                await session.call_tool(
                    "book_appointment",
                    {"doctor_id": mehta_id, "slot_start": f"{target_date}T11:45"},
                )
            )
            appt_id = results["book_appointment"]["data"]["appointment_id"]

            results["list_my_appointments"] = _parse_result(
                await session.call_tool("list_my_appointments", {})
            )
            results["reschedule_appointment"] = _parse_result(
                await session.call_tool(
                    "reschedule_appointment",
                    {"appointment_id": appt_id, "new_slot_start": f"{target_date}T12:00"},
                )
            )
            new_appt_id = results["reschedule_appointment"]["data"]["appointment_id"]

            results["cancel_appointment"] = _parse_result(
                await session.call_tool("cancel_appointment", {"appointment_id": new_appt_id})
            )
            results["request_human_handoff"] = _parse_result(
                await session.call_tool(
                    "request_human_handoff",
                    {"summary": "Verification test handoff."},
                )
            )
            results["create_callback_request"] = _parse_result(
                await session.call_tool(
                    "create_callback_request",
                    {"summary": "Verification test callback."},
                )
            )

    return results


if __name__ == "__main__":
    out = asyncio.run(run_verification())
    for k, v in out.items():
        print(f"{k}: status={v.get('status')} code={v.get('code')}")
