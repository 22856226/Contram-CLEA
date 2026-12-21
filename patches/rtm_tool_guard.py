#!/usr/local/bin/python3
"""Pre-tool Function Card guidance for GAIA2 CLI commands.

The wrapper is deliberately narrow: when enabled by runtime_policy.json, it
shows the matching Function Card once before the first call to that function.
It never edits arguments, blocks an action permanently, or invents task-level
rules. A retry transparently executes the original GAIA2 command.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any


REAL_COMMAND_ROOT = Path(
    os.environ.get("RTM_REAL_GAIA2_BIN", "/opt/rtm-real-gaia2")
)
MEMORY_ROOT = Path(os.environ.get("RTM_MEMORY_DIR", "/opt/gaia2_memory"))
SEEN_STATE = Path(
    os.environ.get("RTM_PRE_TOOL_STATE_FILE", "/tmp/contramem-pretool.json")
)

COMMAND_TO_FUNCTION: dict[tuple[str, str], str] = {
    ("calendar", "add-event"): "Calendar.add_calendar_event",
    ("calendar", "add-calendar-event"): "Calendar.add_calendar_event",
    ("calendar", "delete-event"): "Calendar.delete_calendar_event",
    ("calendar", "search-events"): "Calendar.search_events",
    ("calendar", "get-events"): "Calendar.get_calendar_events_from_to",
    ("calendar", "get-events-by-tag"): "Calendar.get_calendar_events_by_tag",
    ("contacts", "add-new-contact"): "Contacts.add_new_contact",
    ("contacts", "edit-contact"): "Contacts.edit_contact",
    ("contacts", "delete-contact"): "Contacts.delete_contact",
    ("contacts", "search-contacts"): "Contacts.search_contacts",
    ("contacts", "get-contacts"): "Contacts.get_contacts",
    ("emails", "send-email"): "EmailClientV2.send_email",
    ("emails", "reply-to-email"): "EmailClientV2.reply_to_email",
    ("emails", "move-email"): "EmailClientV2.move_email",
    ("emails", "delete-email"): "EmailClientV2.delete_email",
    ("emails", "list-emails"): "EmailClientV2.list_emails",
    ("emails", "search-emails"): "EmailClientV2.search_emails",
    ("messages", "create-group-conversation"): "MessagingAppV2.create_group_conversation",
    ("messages", "send-message-to-group-conversation"): "MessagingAppV2.send_message_to_group_conversation",
    ("messages", "send-message"): "MessagingAppV2.send_message",
    ("messages", "remove-participant-from-conversation"): "MessagingAppV2.remove_participant_from_conversation",
    ("messages", "get-user-id"): "MessagingAppV2.get_user_id",
    ("messages", "lookup-user-id"): "MessagingAppV2.lookup_user_id",
    ("messages", "get-user-name-from-id"): "MessagingAppV2.get_user_name_from_id",
    ("messages", "list-conversations-by-participant"): "MessagingAppV2.list_conversations_by_participant",
    ("messages", "list-recent-conversations"): "MessagingAppV2.list_recent_conversations",
    ("messages", "read-conversation"): "MessagingAppV2.read_conversation",
    ("messages", "search"): "MessagingAppV2.search",
    ("messages", "regex-search"): "MessagingAppV2.regex_search",
    ("chats", "create-group-conversation"): "MessagingAppV2.create_group_conversation",
    ("chats", "send-message-to-group-conversation"): "MessagingAppV2.send_message_to_group_conversation",
    ("chats", "send-message"): "MessagingAppV2.send_message",
    ("chats", "remove-participant-from-conversation"): "MessagingAppV2.remove_participant_from_conversation",
    ("chats", "get-user-id"): "MessagingAppV2.get_user_id",
    ("chats", "lookup-user-id"): "MessagingAppV2.lookup_user_id",
    ("chats", "get-user-name-from-id"): "MessagingAppV2.get_user_name_from_id",
    ("chats", "list-conversations-by-participant"): "MessagingAppV2.list_conversations_by_participant",
    ("chats", "list-recent-conversations"): "MessagingAppV2.list_recent_conversations",
    ("chats", "read-conversation"): "MessagingAppV2.read_conversation",
    ("chats", "search"): "MessagingAppV2.search",
    ("chats", "regex-search"): "MessagingAppV2.regex_search",
    ("city", "get-crime-rate"): "CityApp.get_crime_rate",
    ("city", "get-api-call-count"): "CityApp.get_api_call_count",
    ("city", "get-api-call-limit"): "CityApp.get_api_call_limit",
    ("rent-a-flat", "search"): "RentAFlat.search",
    ("rent-a-flat", "search-apartments"): "RentAFlat.search_apartments",
    ("rent-a-flat", "get"): "RentAFlat.get",
    ("rent-a-flat", "list-all-apartments"): "RentAFlat.list_all_apartments",
    ("rent-a-flat", "list-saved-apartments"): "RentAFlat.list_saved_apartments",
    ("rent-a-flat", "save"): "RentAFlat.save_apartment",
    ("rent-a-flat", "save-apartment"): "RentAFlat.save_apartment",
    ("rent-a-flat", "remove-saved-apartment"): "RentAFlat.remove_saved_apartment",
    ("shopping", "list-cart"): "Shopping.list_cart",
    ("shopping", "search-products"): "Shopping.search_product",
    ("shopping", "get-product-details"): "Shopping.get_product_details",
    ("shopping", "get-all-discount-codes"): "Shopping.get_all_discount_codes",
    ("shopping", "add-to-cart"): "Shopping.add_to_cart",
    ("shopping", "remove-from-cart"): "Shopping.remove_from_cart",
    ("shopping", "checkout"): "Shopping.checkout",
    ("shopping", "cancel-order"): "Shopping.cancel_order",
    ("shopping", "add-discount-code"): "Shopping.add_discount_code",
    ("cabs", "list-rides"): "CabApp.list_rides",
    ("cabs", "order-ride"): "CabApp.order_ride",
    ("cabs", "order-cab"): "CabApp.order_ride",
    ("cabs", "user-cancel-ride"): "CabApp.user_cancel_ride",
}


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def pre_tool_enabled() -> bool:
    if os.environ.get("RTM_TOOL_GUARD_ENABLED", "1") == "0":
        return False
    policy = read_json(MEMORY_ROOT / "runtime_policy.json")
    return bool(policy.get("pre_tool_memory_enabled"))


def load_function_cards() -> dict[str, dict[str, Any]]:
    path = MEMORY_ROOT / "function_memory_bank.jsonl"
    cards: dict[str, dict[str, Any]] = {}
    try:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                card = json.loads(line)
                if not isinstance(card, dict):
                    continue
                tool = str(card.get("tool") or "")
                if tool:
                    cards[tool] = card
    except (OSError, json.JSONDecodeError):
        return {}
    return cards


def load_seen() -> set[str]:
    value = read_json(SEEN_STATE)
    return {
        str(tool)
        for tool in value.get("shown_functions") or []
        if str(tool)
    }


def save_seen(seen: set[str]) -> None:
    SEEN_STATE.parent.mkdir(parents=True, exist_ok=True)
    temporary = SEEN_STATE.with_suffix(".tmp")
    temporary.write_text(
        json.dumps({"shown_functions": sorted(seen)}) + "\n",
        encoding="utf-8",
    )
    temporary.replace(SEEN_STATE)


def render_guidance(function_name: str, card: dict[str, Any]) -> str:
    arguments = [
        {
            "name": argument.get("name"),
            "meaning": argument.get("meaning"),
            "value_form": argument.get("value_form"),
        }
        for argument in card.get("arguments") or []
        if isinstance(argument, dict)
    ][:8]
    payload = {
        "contramem_pre_tool": "FUNCTION_CARD",
        "tool": function_name,
        "what_it_does": card.get("what_it_does"),
        "arguments": arguments,
        "returns": card.get("returns"),
        "usage_rules": list(card.get("usage_rules") or [])[:4],
        "common_mistakes": list(card.get("common_mistakes") or [])[:3],
        "side_effects": list(card.get("side_effects") or [])[:3],
        "instruction": (
            "Treat this as soft guidance. Re-check the live task state, then "
            "retry the command if the intended call remains appropriate."
        ),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def execute_real(tool: str, args: list[str]) -> None:
    command = REAL_COMMAND_ROOT / tool
    if not command.exists():
        raise SystemExit(f"Original GAIA2 command is unavailable: {command}")
    os.execv(str(command), [tool, *args])


def main() -> None:
    tool = Path(sys.argv[0]).name
    args = sys.argv[1:]
    if (
        not pre_tool_enabled()
        or not args
        or args[0] in {"--help", "-h", "help"}
    ):
        execute_real(tool, args)

    function_name = COMMAND_TO_FUNCTION.get((tool, args[0]))
    if not function_name:
        execute_real(tool, args)

    card = load_function_cards().get(function_name)
    if not card:
        execute_real(tool, args)

    seen = load_seen()
    if function_name in seen:
        execute_real(tool, args)

    seen.add(function_name)
    save_seen(seen)
    print(render_guidance(function_name, card))
    raise SystemExit(2)


if __name__ == "__main__":
    main()
