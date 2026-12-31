"""Validate the three independent parts of a UI action before dispatch."""


def _selector(selector):
    if type(selector) is not dict or not selector or not selector.keys() <= {
        "hwnd", "root", "source", "path", "windowClass", "name", "role"
    }:
        return False
    for key, value in selector.items():
        if key in {"hwnd", "root"}:
            if type(value) is not int or not 0 < value <= 2**53 - 1:
                return False
        elif type(value) is not str or len(value) > 256 or "\0" in value:
            return False
    return selector.get("source", "UIA") in {"UIA", "MSAA"}


def _modal(action, verb):
    expected = action.get("expected", "target")
    if expected not in ("target", "closed", "modal"):
        return False
    if ("next_modal" in action) != (expected == "modal"):
        return False
    for key in ("modal", "next_modal"):
        if key in action and (type(action[key]) is not str or not 0 < len(action[key]) <= 256 or "\0" in action[key]):
            return False
    return expected == "target" or verb in {"invoke", "click", "key"}


def _verb(action):
    verb = action.get("verb")
    if type(verb) is not str or verb not in {
        "invoke", "click", "set_value", "set_text", "select", "toggle", "expand", "collapse",
        "set_combo", "set_tab", "set_date", "key"
    }:
        return False
    if verb in {"set_value", "set_text", "set_date"}:
        text = action.get("text")
        if type(text) is not str or len(text) > 1024 or any(char in text for char in "\0\r\n:/\\"):
            return False
        if verb == "set_date":
            from datetime import date

            try:
                if date.fromisoformat(text).isoformat() != text:
                    return False
            except ValueError:
                return False
    elif "text" in action:
        return False
    if verb in {"set_combo", "set_tab"}:
        index = action.get("index")
        if type(index) is not int or not 0 <= index <= 65535:
            return False
    elif "index" in action:
        return False
    if verb == "key":
        if action.get("key") not in ("Enter", "Escape", "Tab", "Space", "Left", "Up", "Right", "Down"):
            return False
    elif "key" in action:
        return False
    return True


def valid_ui_action(action):
    if type(action) is not dict or not action.keys() <= {
        "selector", "verb", "text", "index", "key", "modal", "expected", "next_modal"
    }:
        return False
    return _selector(action.get("selector")) and _verb(action) and _modal(action, action["verb"])
