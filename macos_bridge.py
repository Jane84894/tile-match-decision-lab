"""Standalone macOS CoreGraphics/AppKit bridge using only Python stdlib + ctypes.

Subcommands:
  inspect                                              Print JSON with permissions, frontmostApp, and onscreen windows.
  click <x> <y>                                        Post native mouseMoved + leftMouseDown + leftMouseUp at logical (x, y).
  activate [--pid <pid>] [--title <title>] [--window-id <id>]  Activate owning app and raise target window via AXUIElement.
"""

from __future__ import annotations

import ctypes
import json
import math
import platform
import sys
import time


kCGWindowListOptionOnScreenOnly = 1 << 0
kCGWindowListExcludeDesktopElements = 1 << 4
kCGNullWindowID = 0

kCFStringEncodingUTF8 = 0x08000100
kCFNumberSInt64Type = 4
kCFNumberFloat64Type = 6

kCGHIDEventTap = 0
kCGEventLeftMouseDown = 1
kCGEventLeftMouseUp = 2
kCGEventMouseMoved = 5
kCGMouseButtonLeft = 0
kCGMouseEventClickState = 1

NSApplicationActivateAllWindows = 1 << 0
NSApplicationActivateIgnoringOtherApps = 1 << 1
kAXErrorSuccess = 0


class CGPoint(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


def _load_frameworks():
    cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
    cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    asvc = ctypes.CDLL(
        "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
    )
    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    # Loading AppKit ensures NSWorkspace class is registered with the ObjC runtime.
    ctypes.CDLL("/System/Library/Frameworks/AppKit.framework/AppKit")

    cg.CGPreflightScreenCaptureAccess.argtypes = []
    cg.CGPreflightScreenCaptureAccess.restype = ctypes.c_bool

    asvc.AXIsProcessTrusted.argtypes = []
    asvc.AXIsProcessTrusted.restype = ctypes.c_bool
    asvc.AXUIElementCreateApplication.argtypes = [ctypes.c_int32]
    asvc.AXUIElementCreateApplication.restype = ctypes.c_void_p
    asvc.AXUIElementCopyAttributeValue.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    asvc.AXUIElementCopyAttributeValue.restype = ctypes.c_int32
    asvc.AXUIElementSetAttributeValue.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    asvc.AXUIElementSetAttributeValue.restype = ctypes.c_int32
    asvc.AXUIElementPerformAction.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    asvc.AXUIElementPerformAction.restype = ctypes.c_int32

    cg.CGWindowListCopyWindowInfo.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    cg.CGWindowListCopyWindowInfo.restype = ctypes.c_void_p

    cg.CGEventCreateMouseEvent.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        CGPoint,
        ctypes.c_uint32,
    ]
    cg.CGEventCreateMouseEvent.restype = ctypes.c_void_p
    cg.CGEventPost.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
    cg.CGEventPost.restype = None
    cg.CGEventSetIntegerValueField.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int64,
    ]
    cg.CGEventSetIntegerValueField.restype = None

    cf.CFGetTypeID.argtypes = [ctypes.c_void_p]
    cf.CFGetTypeID.restype = ctypes.c_ulong
    cf.CFStringGetTypeID.argtypes = []
    cf.CFStringGetTypeID.restype = ctypes.c_ulong
    cf.CFNumberGetTypeID.argtypes = []
    cf.CFNumberGetTypeID.restype = ctypes.c_ulong
    cf.CFBooleanGetTypeID.argtypes = []
    cf.CFBooleanGetTypeID.restype = ctypes.c_ulong
    cf.CFDictionaryGetTypeID.argtypes = []
    cf.CFDictionaryGetTypeID.restype = ctypes.c_ulong
    cf.CFArrayGetTypeID.argtypes = []
    cf.CFArrayGetTypeID.restype = ctypes.c_ulong

    cf.CFStringCreateWithCString.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_uint32,
    ]
    cf.CFStringCreateWithCString.restype = ctypes.c_void_p
    cf.CFStringGetLength.argtypes = [ctypes.c_void_p]
    cf.CFStringGetLength.restype = ctypes.c_long
    cf.CFStringGetMaximumSizeForEncoding.argtypes = [ctypes.c_long, ctypes.c_uint32]
    cf.CFStringGetMaximumSizeForEncoding.restype = ctypes.c_long
    cf.CFStringGetCString.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_long,
        ctypes.c_uint32,
    ]
    cf.CFStringGetCString.restype = ctypes.c_bool

    cf.CFBooleanGetValue.argtypes = [ctypes.c_void_p]
    cf.CFBooleanGetValue.restype = ctypes.c_bool

    cf.CFNumberIsFloatType.argtypes = [ctypes.c_void_p]
    cf.CFNumberIsFloatType.restype = ctypes.c_bool
    cf.CFNumberGetValue.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_void_p]
    cf.CFNumberGetValue.restype = ctypes.c_bool

    cf.CFDictionaryGetCount.argtypes = [ctypes.c_void_p]
    cf.CFDictionaryGetCount.restype = ctypes.c_long
    cf.CFDictionaryGetKeysAndValues.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    cf.CFDictionaryGetKeysAndValues.restype = None

    cf.CFArrayGetCount.argtypes = [ctypes.c_void_p]
    cf.CFArrayGetCount.restype = ctypes.c_long
    cf.CFArrayGetValueAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_long]
    cf.CFArrayGetValueAtIndex.restype = ctypes.c_void_p
    cf.CFRelease.argtypes = [ctypes.c_void_p]
    cf.CFRelease.restype = None

    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.objc_autoreleasePoolPush.argtypes = []
    objc.objc_autoreleasePoolPush.restype = ctypes.c_void_p
    objc.objc_autoreleasePoolPop.argtypes = [ctypes.c_void_p]
    objc.objc_autoreleasePoolPop.restype = None

    return cg, cf, asvc, objc


def _make_cf_decoder(cf):
    t_str = cf.CFStringGetTypeID()
    t_num = cf.CFNumberGetTypeID()
    t_bool = cf.CFBooleanGetTypeID()
    t_dict = cf.CFDictionaryGetTypeID()
    t_arr = cf.CFArrayGetTypeID()

    def decode(ref):
        if not ref:
            return None
        tid = cf.CFGetTypeID(ref)
        if tid == t_str:
            length = cf.CFStringGetLength(ref)
            max_size = cf.CFStringGetMaximumSizeForEncoding(length, kCFStringEncodingUTF8) + 1
            buf = ctypes.create_string_buffer(max_size)
            if cf.CFStringGetCString(ref, buf, max_size, kCFStringEncodingUTF8):
                return buf.value.decode("utf-8", errors="replace")
            return ""
        if tid == t_bool:
            return bool(cf.CFBooleanGetValue(ref))
        if tid == t_num:
            if cf.CFNumberIsFloatType(ref):
                val = ctypes.c_double()
                if cf.CFNumberGetValue(ref, kCFNumberFloat64Type, ctypes.byref(val)):
                    return float(val.value)
                return 0.0
            val = ctypes.c_int64()
            if cf.CFNumberGetValue(ref, kCFNumberSInt64Type, ctypes.byref(val)):
                return int(val.value)
            return 0
        if tid == t_dict:
            count = cf.CFDictionaryGetCount(ref)
            if count <= 0:
                return {}
            keys = (ctypes.c_void_p * count)()
            vals = (ctypes.c_void_p * count)()
            cf.CFDictionaryGetKeysAndValues(ref, keys, vals)
            return {decode(keys[i]): decode(vals[i]) for i in range(count)}
        if tid == t_arr:
            count = cf.CFArrayGetCount(ref)
            return [decode(cf.CFArrayGetValueAtIndex(ref, i)) for i in range(count)]
        return None

    return decode


def _frontmost_app(objc):
    pool = objc.objc_autoreleasePoolPush()
    try:
        msg_id = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )
        msg_int = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )
        msg_cstr = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )

        ws_cls = objc.objc_getClass(b"NSWorkspace")
        if not ws_cls:
            return None
        ws = msg_id(ws_cls, objc.sel_registerName(b"sharedWorkspace"))
        if not ws:
            return None
        app = msg_id(ws, objc.sel_registerName(b"frontmostApplication"))
        if not app:
            return None

        pid = int(msg_int(app, objc.sel_registerName(b"processIdentifier")))
        name_ns = msg_id(app, objc.sel_registerName(b"localizedName"))
        name_raw = (
            msg_cstr(name_ns, objc.sel_registerName(b"UTF8String")) if name_ns else None
        )
        bundle_ns = msg_id(app, objc.sel_registerName(b"bundleIdentifier"))
        bundle_raw = (
            msg_cstr(bundle_ns, objc.sel_registerName(b"UTF8String")) if bundle_ns else None
        )
        return {
            "pid": pid,
            "name": name_raw.decode("utf-8", errors="replace") if name_raw else None,
            "bundleId": (
                bundle_raw.decode("utf-8", errors="replace") if bundle_raw else None
            ),
        }
    finally:
        objc.objc_autoreleasePoolPop(pool)


def _normalize_window(raw: dict, z_index: int) -> dict:
    raw_bounds = raw.get("kCGWindowBounds") or {}
    bounds = {
        "x": float(raw_bounds.get("X", 0.0)),
        "y": float(raw_bounds.get("Y", 0.0)),
        "width": float(raw_bounds.get("Width", 0.0)),
        "height": float(raw_bounds.get("Height", 0.0)),
    }
    return {
        "windowId": int(raw.get("kCGWindowNumber", 0)),
        "ownerName": str(raw.get("kCGWindowOwnerName") or ""),
        "ownerPid": int(raw.get("kCGWindowOwnerPID", 0)),
        "title": str(raw.get("kCGWindowName") or ""),
        "layer": int(raw.get("kCGWindowLayer", 0)),
        "alpha": float(raw.get("kCGWindowAlpha", 1.0)),
        "isOnscreen": bool(raw.get("kCGWindowIsOnscreen", True)),
        "zIndex": z_index,
        "bounds": bounds,
    }


def cmd_inspect() -> dict:
    cg, cf, asvc, objc = _load_frameworks()
    screen_recording = bool(cg.CGPreflightScreenCaptureAccess())
    accessibility = bool(asvc.AXIsProcessTrusted())
    frontmost = _frontmost_app(objc)

    decode = _make_cf_decoder(cf)
    arr = cg.CGWindowListCopyWindowInfo(
        kCGWindowListOptionOnScreenOnly | kCGWindowListExcludeDesktopElements,
        kCGNullWindowID,
    )
    try:
        raw_windows = decode(arr) if arr else []
    finally:
        if arr:
            cf.CFRelease(arr)

    windows = [
        _normalize_window(w, idx)
        for idx, w in enumerate(raw_windows or [])
        if isinstance(w, dict)
    ]

    return {
        "platform": "darwin",
        "permissions": {
            "screenRecording": screen_recording,
            "accessibility": accessibility,
        },
        "frontmostApp": frontmost,
        "windows": windows,
    }


def _post_mouse_event(cg, cf, event_type: int, point: CGPoint, click_state: int | None = None):
    event = cg.CGEventCreateMouseEvent(None, event_type, point, kCGMouseButtonLeft)
    if not event:
        raise RuntimeError(f"无法创建 macOS 鼠标事件 (type={event_type})")
    try:
        if click_state is not None:
            cg.CGEventSetIntegerValueField(event, kCGMouseEventClickState, click_state)
        cg.CGEventPost(kCGHIDEventTap, event)
    finally:
        cf.CFRelease(event)


def cmd_click(x_raw: str, y_raw: str) -> dict:
    x = float(x_raw)
    y = float(y_raw)
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("点击坐标必须为有效有限数值")

    cg, cf, asvc, _ = _load_frameworks()
    if not bool(asvc.AXIsProcessTrusted()):
        raise PermissionError("缺少 macOS 辅助功能权限，无法执行原生点击")

    point = CGPoint(x, y)
    _post_mouse_event(cg, cf, kCGEventMouseMoved, point)
    time.sleep(0.025)
    _post_mouse_event(cg, cf, kCGEventLeftMouseDown, point, click_state=1)
    time.sleep(0.04)
    _post_mouse_event(cg, cf, kCGEventLeftMouseUp, point, click_state=1)
    return {"ok": True, "x": x, "y": y}


def _cf_string(cf, text: str):
    return cf.CFStringCreateWithCString(None, text.encode("utf-8"), kCFStringEncodingUTF8)


def _activate_running_app(objc, pid: int) -> bool:
    pool = objc.objc_autoreleasePoolPush()
    try:
        msg_pid = ctypes.CFUNCTYPE(
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32
        )(("objc_msgSend", objc))
        msg_bool = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )
        msg_activate = ctypes.CFUNCTYPE(
            ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong
        )(("objc_msgSend", objc))

        cls = objc.objc_getClass(b"NSRunningApplication")
        if not cls:
            return False
        app = msg_pid(cls, objc.sel_registerName(b"runningApplicationWithProcessIdentifier:"), int(pid))
        if not app:
            return False
        msg_bool(app, objc.sel_registerName(b"unhide"))
        options = NSApplicationActivateAllWindows | NSApplicationActivateIgnoringOtherApps
        return bool(msg_activate(app, objc.sel_registerName(b"activateWithOptions:"), options))
    finally:
        objc.objc_autoreleasePoolPop(pool)


def _raise_ax_window(cf, asvc, pid: int, title_query: str | None) -> tuple[bool, str | None]:
    if not bool(asvc.AXIsProcessTrusted()):
        return False, "缺少 macOS 辅助功能权限，无法置顶目标子窗口"

    decode = _make_cf_decoder(cf)
    app_el = asvc.AXUIElementCreateApplication(int(pid))
    if not app_el:
        return False, "无法创建目标应用的 AXUIElement"

    attr_windows = _cf_string(cf, "AXWindows")
    attr_title = _cf_string(cf, "AXTitle")
    attr_minimized = _cf_string(cf, "AXMinimized")
    attr_main = _cf_string(cf, "AXMain")
    attr_focused = _cf_string(cf, "AXFocused")
    action_raise = _cf_string(cf, "AXRaise")
    k_cf_true = ctypes.c_void_p.in_dll(cf, "kCFBooleanTrue").value
    k_cf_false = ctypes.c_void_p.in_dll(cf, "kCFBooleanFalse").value

    wins_ref = ctypes.c_void_p()
    try:
        err = asvc.AXUIElementCopyAttributeValue(app_el, attr_windows, ctypes.byref(wins_ref))
        if err != kAXErrorSuccess or not wins_ref.value:
            return False, f"读取应用窗口列表失败 (AXError={err})"

        count = cf.CFArrayGetCount(wins_ref)
        exact_match = None
        partial_match = None
        first_window = None
        for idx in range(count):
            win_el = cf.CFArrayGetValueAtIndex(wins_ref, idx)
            if not win_el:
                continue
            if first_window is None:
                first_window = win_el
            if title_query:
                title_ref = ctypes.c_void_p()
                terr = asvc.AXUIElementCopyAttributeValue(win_el, attr_title, ctypes.byref(title_ref))
                win_title = ""
                if terr == kAXErrorSuccess and title_ref.value:
                    try:
                        decoded = decode(title_ref.value)
                        win_title = decoded if isinstance(decoded, str) else ""
                    finally:
                        cf.CFRelease(title_ref)
                if win_title == title_query:
                    exact_match = win_el
                    break
                if title_query in win_title and partial_match is None:
                    partial_match = win_el

        target_win = exact_match or partial_match or (first_window if not title_query else None)
        if not target_win:
            return False, f"未在辅助功能窗口列表中找到标题包含「{title_query}」的窗口"

        min_ref = ctypes.c_void_p()
        if asvc.AXUIElementCopyAttributeValue(target_win, attr_minimized, ctypes.byref(min_ref)) == kAXErrorSuccess and min_ref.value:
            try:
                if decode(min_ref.value) is True:
                    asvc.AXUIElementSetAttributeValue(target_win, attr_minimized, k_cf_false)
            finally:
                cf.CFRelease(min_ref)

        asvc.AXUIElementSetAttributeValue(target_win, attr_main, k_cf_true)
        asvc.AXUIElementSetAttributeValue(target_win, attr_focused, k_cf_true)
        raise_err = asvc.AXUIElementPerformAction(target_win, action_raise)
        if raise_err != kAXErrorSuccess:
            return False, f"置顶目标窗口失败 (AXError={raise_err})"
        return True, None
    finally:
        if wins_ref.value:
            cf.CFRelease(wins_ref)
        for ref in (attr_windows, attr_title, attr_minimized, attr_main, attr_focused, action_raise, app_el):
            if ref:
                cf.CFRelease(ref)


def _parse_activate_args(args: list[str]) -> tuple[int | None, str | None, int | None]:
    pid = None
    title = None
    window_id = None
    i = 0
    while i < len(args):
        flag = args[i]
        if flag in ("--pid", "--title", "--window-id"):
            if i + 1 >= len(args):
                raise ValueError(f"参数 {flag} 缺少取值")
            value = args[i + 1]
            if flag == "--pid":
                pid = int(value)
            elif flag == "--title":
                title = value
            elif flag == "--window-id":
                window_id = int(value)
            i += 2
        else:
            raise ValueError(f"不支持的 activate 参数: {flag}")
    return pid, title, window_id


def cmd_activate(args: list[str]) -> dict:
    pid, title, window_id = _parse_activate_args(args)
    cg, cf, asvc, objc = _load_frameworks()

    if pid is None:
        decode = _make_cf_decoder(cf)
        arr = cg.CGWindowListCopyWindowInfo(
            kCGWindowListOptionOnScreenOnly | kCGWindowListExcludeDesktopElements,
            kCGNullWindowID,
        )
        try:
            raw_windows = decode(arr) if arr else []
        finally:
            if arr:
                cf.CFRelease(arr)
        for idx, raw in enumerate(raw_windows or []):
            if not isinstance(raw, dict):
                continue
            win = _normalize_window(raw, idx)
            if window_id is not None and win["windowId"] == window_id:
                pid = win["ownerPid"]
                if not title and win["title"]:
                    title = win["title"]
                break
            if title and win["layer"] == 0 and title in win["title"]:
                pid = win["ownerPid"]
                break

    if pid is None or pid <= 0:
        return {
            "ok": False,
            "activated": False,
            "raised": False,
            "error": "未找到目标应用进程 PID，无法切回前台",
        }

    activated = _activate_running_app(objc, pid)
    raised, raise_error = _raise_ax_window(cf, asvc, pid, title)
    ok = bool(activated or raised)
    error = None
    if not activated and not raised:
        error = raise_error or "激活目标应用与置顶窗口均未成功"
    elif not raised and raise_error:
        error = raise_error
    return {
        "ok": ok,
        "activated": activated,
        "raised": raised,
        "error": error,
    }


def main(argv: list[str]) -> int:
    if platform.system() != "Darwin":
        print(json.dumps({"error": "macos_bridge.py 仅支持 macOS"}, ensure_ascii=False))
        return 1

    if len(argv) < 2:
        print(json.dumps({"error": "用法: macos_bridge.py <inspect|click|activate>"}, ensure_ascii=False))
        return 1

    command = argv[1]
    try:
        if command == "inspect":
            result = cmd_inspect()
        elif command == "click":
            if len(argv) != 4:
                raise ValueError("用法: macos_bridge.py click <x> <y>")
            result = cmd_click(argv[2], argv[3])
        elif command == "activate":
            result = cmd_activate(argv[2:])
        else:
            raise ValueError(f"不支持的子命令: {command}")
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
