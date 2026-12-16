"""Native Linux desktop shell (GTK3 + WebKit2) and top-bar system tray icon.

Zero external web browser dependency: renders the animated HTML UI directly
inside an independent native GTK/WebKit2 window with WM_CLASS "Aether" and
keeps a persistent Ubuntu top-bar tray icon (AyatanaAppIndicator3 /
AppIndicator3 / ctypes libayatana-appindicator3 / Gtk.StatusIcon fallback).
"""
from __future__ import annotations

import ctypes
import sys
import threading
from pathlib import Path
from typing import Callable

from . import config, memory, os_tools

# Bridge Ubuntu system PyGObject (python3-gi) into isolated venvs if needed.
_SYS_DIST = "/usr/lib/python3/dist-packages"
if Path(_SYS_DIST, "gi").exists() and _SYS_DIST not in sys.path:
    sys.path.append(_SYS_DIST)

import gi  # noqa: E402

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
gi.require_version("GLib", "2.0")

# Prefer WebKit2 4.1 (Ubuntu 24.04/26.04), fall back to 4.0 on older distros.
for _wk_ver in ("4.1", "4.0"):
    try:
        gi.require_version("WebKit2", _wk_ver)
        break
    except ValueError:
        continue

from gi.repository import Gdk, GLib, Gtk, WebKit2  # noqa: E402

_HAS_GI_INDICATOR = False
_AppIndicator = None
for _ind_ns in ("AyatanaAppIndicator3", "AppIndicator3"):
    try:
        gi.require_version(_ind_ns, "0.1")
        _AppIndicator = getattr(__import__(f"gi.repository.{_ind_ns}", fromlist=[_ind_ns]), _ind_ns)
        _HAS_GI_INDICATOR = True
        break
    except (ValueError, ImportError):
        continue


def _gobject_ptr(widget: object) -> int:
    """Return the underlying C GObject* pointer from a PyGObject wrapper."""
    # PyGObject struct layout: PyObject_HEAD (2 pointers) followed by GObject* obj.
    offset = 2 * ctypes.sizeof(ctypes.c_void_p)
    ptr = ctypes.c_void_p.from_address(id(widget) + offset).value
    if not ptr:
        raise ValueError("Invalid GObject pointer")
    return int(ptr)


class _CtypesAppIndicator:
    """Direct ctypes binding to libayatana-appindicator3 when .typelib is absent."""

    STATUS_ACTIVE = 1
    CATEGORY_APPLICATION_STATUS = 0

    def __init__(self, app_id: str, icon_name: str, icon_dir: str) -> None:
        lib = None
        for so_name in ("libayatana-appindicator3.so.1", "libappindicator3.so.1"):
            try:
                lib = ctypes.CDLL(so_name)
                break
            except OSError:
                continue
        if lib is None:
            raise OSError("libayatana-appindicator3.so.1 not found")

        self._lib = lib
        lib.app_indicator_new_with_path.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p,
        ]
        lib.app_indicator_new_with_path.restype = ctypes.c_void_p
        lib.app_indicator_set_status.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.app_indicator_set_menu.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.app_indicator_set_title.argtypes = [ctypes.c_void_p, ctypes.c_char_p]

        self._ind = lib.app_indicator_new_with_path(
            app_id.encode("utf-8"),
            icon_name.encode("utf-8"),
            self.CATEGORY_APPLICATION_STATUS,
            icon_dir.encode("utf-8"),
        )
        if not self._ind:
            raise RuntimeError("app_indicator_new_with_path returned NULL")
        lib.app_indicator_set_title(self._ind, b"Aether")
        lib.app_indicator_set_status(self._ind, self.STATUS_ACTIVE)

    def set_menu(self, gtk_menu: Gtk.Menu) -> None:
        gtk_menu.show_all()
        self._lib.app_indicator_set_menu(self._ind, _gobject_ptr(gtk_menu))


class NativeDesktopShell:
    """Manages the GTK WebKit2 window, Ubuntu tray icon, and check-in timer."""

    def __init__(
        self,
        url: str,
        icon_path: Path,
        on_checkin_timer: Callable[[], str],
        on_timer_changed: Callable[[int], None],
        on_quit: Callable[[], None],
        start_hidden: bool = False,
    ) -> None:
        self.url = url
        self.icon_path = icon_path
        self.on_checkin_timer = on_checkin_timer
        self.on_timer_changed = on_timer_changed
        self.on_quit = on_quit
        self.start_hidden = start_hidden

        self._quitting = False
        self._timer_source_id: int | None = None
        self._menu: Gtk.Menu | None = None
        self._menu_refs: list[object] = []
        self._timer_check_items: dict[int, Gtk.CheckMenuItem] = {}
        self._indicator: object = None
        self._status_icon: Gtk.StatusIcon | None = None

        GLib.set_prgname("Aether")
        GLib.set_application_name("Aether")

        self.window = self._build_window()
        self.webview = self._build_webview()
        self.window.add(self.webview)

        self._build_tray()
        self.reschedule_checkin()

    def _build_window(self) -> Gtk.Window:
        win = Gtk.Window(title="Aether")
        win.set_default_size(1140, 760)
        win.set_position(Gtk.WindowPosition.CENTER)
        win.set_wmclass("Aether", "Aether")
        if self.icon_path.exists():
            try:
                win.set_icon_from_file(str(self.icon_path))
            except GLib.Error:
                pass

        # Dark #0b1120 window surface prevents white flash on load/show.
        rgba = Gdk.RGBA(0.043, 0.067, 0.125, 1.0)
        win.override_background_color(Gtk.StateFlags.NORMAL, rgba)
        win.connect("delete-event", self._on_delete_event)
        return win

    def _build_webview(self) -> WebKit2.WebView:
        settings = WebKit2.Settings()
        settings.set_enable_javascript(True)
        settings.set_enable_smooth_scrolling(True)
        settings.set_enable_developer_extras(False)

        wv = WebKit2.WebView.new_with_settings(settings)
        rgba = Gdk.RGBA(0.043, 0.067, 0.125, 1.0)
        wv.set_background_color(rgba)
        wv.connect("close", self._on_webview_close)
        wv.load_uri(self.url)
        return wv

    def _build_tray(self) -> None:
        menu = Gtk.Menu()
        refs: list[object] = []

        open_item = Gtk.MenuItem(label="Open Aether")
        open_item.connect("activate", lambda *_: self.show_window())
        menu.append(open_item)
        refs.append(open_item)

        timer_root = Gtk.MenuItem(label="Check-in Timer")
        timer_sub = Gtk.Menu()
        timer_root.set_submenu(timer_sub)
        menu.append(timer_root)
        refs.extend([timer_root, timer_sub])

        cur_mins = int(config.get_agent_config().get("checkin_minutes", 30) or 0)
        group_head: Gtk.RadioMenuItem | None = None
        for mins, label in ((15, "15m"), (30, "30m"), (60, "60m"), (0, "Off")):
            item = Gtk.RadioMenuItem.new_with_label_from_widget(group_head, label)
            if group_head is None:
                group_head = item
            if cur_mins == mins:
                item.set_active(True)
            item.connect("toggled", self._make_timer_cb(mins))
            timer_sub.append(item)
            self._timer_check_items[mins] = item
            refs.append(item)

        sep = Gtk.SeparatorMenuItem()
        menu.append(sep)
        refs.append(sep)

        quit_item = Gtk.MenuItem(label="Quit Completely")
        quit_item.connect("activate", lambda *_: self.quit_completely())
        menu.append(quit_item)
        refs.append(quit_item)

        menu.show_all()
        self._menu = menu
        self._menu_refs = refs

        icon_dir = str(self.icon_path.parent)
        icon_name = self.icon_path.stem

        if _HAS_GI_INDICATOR and _AppIndicator is not None:
            ind = _AppIndicator.Indicator.new_with_path(
                "aethercli",
                icon_name,
                _AppIndicator.IndicatorCategory.APPLICATION_STATUS,
                icon_dir,
            )
            ind.set_status(_AppIndicator.IndicatorStatus.ACTIVE)
            ind.set_title("Aether")
            ind.set_menu(menu)
            self._indicator = ind
            return

        try:
            ind = _CtypesAppIndicator("aethercli", icon_name, icon_dir)
            ind.set_menu(menu)
            self._indicator = ind
            return
        except (OSError, RuntimeError, ValueError):
            pass

        # Last-resort GTK StatusIcon fallback for non-AppIndicator environments.
        status_icon = Gtk.StatusIcon()
        if self.icon_path.exists():
            status_icon.set_from_file(str(self.icon_path))
        status_icon.set_tooltip_text("Aether — Local AI Companion")
        status_icon.connect("activate", lambda *_: self.show_window())
        status_icon.connect(
            "popup-menu",
            lambda icon, btn, t: menu.popup(None, None, None, None, btn, t),
        )
        status_icon.set_visible(True)
        self._status_icon = status_icon

    def _make_timer_cb(self, mins: int) -> Callable[[Gtk.CheckMenuItem], None]:
        def _cb(item: Gtk.CheckMenuItem) -> None:
            if item.get_active():
                config.set_checkin_minutes(mins)
                self.on_timer_changed(mins)
                self.reschedule_checkin()
        return _cb

    def sync_timer_menu(self, mins: int) -> None:
        """Update tray timer radio selection when changed from the HTML UI."""
        def _apply() -> bool:
            target = self._timer_check_items.get(int(mins))
            if target is not None and not target.get_active():
                target.set_active(True)
            return False
        GLib.idle_add(_apply)

    def reschedule_checkin(self) -> None:
        """Schedule GLib background check-in timer inside the GTK event loop."""
        def _schedule() -> bool:
            if self._timer_source_id is not None:
                GLib.source_remove(self._timer_source_id)
                self._timer_source_id = None
            mins = int(config.get_agent_config().get("checkin_minutes", config.DEFAULT_CHECKIN_MINUTES) or 0)
            if mins > 0:
                self._timer_source_id = GLib.timeout_add_seconds(mins * 60, self._fire_checkin)
            return False
        GLib.idle_add(_schedule)

    def _fire_checkin(self) -> bool:
        """Send desktop notification, trigger check-in message, and pop open window."""
        msg = self.on_checkin_timer()
        threading.Thread(
            target=os_tools.send_desktop_notification,
            args=("Aether Check-in", msg),
            daemon=True,
        ).start()
        self.show_window()
        return True  # keep repeating at configured interval

    def _on_delete_event(self, _widget: Gtk.Widget, _event: Gdk.Event) -> bool:
        if self._quitting:
            return False
        self.hide_window()
        return True  # hide to tray instead of destroying window/app

    def _on_webview_close(self, _wv: WebKit2.WebView) -> None:
        self.hide_window()

    def show_window(self) -> None:
        def _show() -> bool:
            self.window.show_all()
            self.window.present()
            return False
        GLib.idle_add(_show)

    def hide_window(self) -> None:
        def _hide() -> bool:
            self.window.hide()
            return False
        GLib.idle_add(_hide)

    def quit_completely(self) -> None:
        def _quit() -> bool:
            if self._quitting:
                return False
            self._quitting = True
            if self._timer_source_id is not None:
                GLib.source_remove(self._timer_source_id)
                self._timer_source_id = None
            memory.log_activity("session-end", "tray quit")
            self.on_quit()
            self.window.destroy()
            Gtk.main_quit()
            return False
        GLib.idle_add(_quit)

    def run(self) -> None:
        if not self.start_hidden:
            self.window.show_all()
            self.window.present()
        Gtk.main()
