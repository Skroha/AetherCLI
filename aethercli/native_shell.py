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


MINI_WIDTH = 360
MINI_HEIGHT = 175
FULL_WIDTH = 1050
FULL_HEIGHT = 720


def compute_mini_geometry(
    workarea_x: int,
    workarea_y: int,
    workarea_w: int,
    workarea_h: int,
    width: int = MINI_WIDTH,
    height: int = MINI_HEIGHT,
    margin: int = 20,
) -> tuple[int, int, int, int]:
    """Return (x, y, width, height) anchored to the bottom-right corner."""
    x = max(workarea_x + margin, workarea_x + workarea_w - width - margin)
    y = max(workarea_y + margin, workarea_y + workarea_h - height - margin)
    return (x, y, width, height)


class NativeDesktopShell:
    """Manages the GTK WebKit2 window, Ubuntu tray icon, and check-in timer."""

    def __init__(
        self,
        url: str,
        icon_path: Path,
        on_checkin_timer: Callable[[], str],
        on_timer_changed: Callable[[int], None],
        on_quit: Callable[[], None],
        on_accountability_timer: Callable[[], str | None] | None = None,
        start_hidden: bool = False,
    ) -> None:
        self.url = url
        self.icon_path = icon_path
        self.on_checkin_timer = on_checkin_timer
        self.on_accountability_timer = on_accountability_timer
        self.on_timer_changed = on_timer_changed
        self.on_quit = on_quit
        self.start_hidden = start_hidden

        self._quitting = False
        self._mini_mode = False
        self._window_visible = not start_hidden
        self._timer_source_id: int | None = None
        self._accountability_source_id: int | None = None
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
        # Automatic deadline accountability check every 25 minutes
        if self.on_accountability_timer is not None:
            self._accountability_source_id = GLib.timeout_add_seconds(25 * 60, self._fire_accountability)

    def _build_window(self) -> Gtk.Window:
        win = Gtk.Window(title="Aether")
        win.set_default_size(FULL_WIDTH, FULL_HEIGHT)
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

    def _apply_menu_css(self, menu: Gtk.Menu) -> None:
        """Style tray menu labels explicitly so they stay crisp white on dark GNOME themes."""
        css = b"""
        menu, .menu {
            background-color: #1e293b;
            color: #f8fafc;
            border: 1px solid #334155;
        }
        menu menuitem, .menu menuitem {
            background-color: transparent;
            color: #f8fafc;
        }
        menu menuitem label, .menu menuitem label {
            color: #f8fafc;
        }
        menu menuitem:hover, .menu menuitem:hover {
            background-color: #334155;
            color: #ffffff;
        }
        """
        provider = Gtk.CssProvider()
        provider.load_from_data(css)
        ctx = menu.get_style_context()
        ctx.add_provider(provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
        self._menu_refs.append(provider)

    @staticmethod
    def _new_menu_item(text: str) -> Gtk.MenuItem:
        item = Gtk.MenuItem.new_with_label(text)
        child = item.get_child()
        if isinstance(child, Gtk.Label):
            child.set_xalign(0.0)
            child.show()
        item.show()
        return item

    def _build_tray(self) -> None:
        menu = Gtk.Menu()
        refs: list[object] = []
        self._menu_refs = refs
        self._apply_menu_css(menu)

        open_item = self._new_menu_item("Open Aether")
        open_item.connect("activate", lambda *_: self.show_window())
        menu.append(open_item)
        refs.append(open_item)

        checkin_item = self._new_menu_item("Trigger Check-in")
        checkin_item.connect("activate", lambda *_: self._fire_checkin())
        menu.append(checkin_item)
        refs.append(checkin_item)

        timer_root = self._new_menu_item("Check-in Timer")
        timer_sub = Gtk.Menu()
        self._apply_menu_css(timer_sub)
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
            child = item.get_child()
            if isinstance(child, Gtk.Label):
                child.show()
            item.show()
            item.connect("toggled", self._make_timer_cb(mins))
            timer_sub.append(item)
            self._timer_check_items[mins] = item
            refs.append(item)
        timer_sub.show_all()

        sep = Gtk.SeparatorMenuItem()
        sep.show()
        menu.append(sep)
        refs.append(sep)

        quit_item = self._new_menu_item("Quit Aether")
        quit_item.connect("activate", lambda *_: self.quit_completely())
        menu.append(quit_item)
        refs.append(quit_item)

        menu.show_all()
        self._menu = menu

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
            if self._accountability_source_id is not None:
                GLib.source_remove(self._accountability_source_id)
                self._accountability_source_id = None
            mins = int(config.get_agent_config().get("checkin_minutes", config.DEFAULT_CHECKIN_MINUTES) or 0)
            if mins > 0:
                self._timer_source_id = GLib.timeout_add_seconds(mins * 60, self._fire_checkin)
            return False
        GLib.idle_add(_schedule)

    def _get_mini_position(self) -> tuple[int, int, int, int]:
        display = Gdk.Display.get_default()
        if display is not None:
            monitor = display.get_primary_monitor() or display.get_monitor(0)
            if monitor is not None:
                wa = monitor.get_workarea()
                return compute_mini_geometry(wa.x, wa.y, wa.width, wa.height)
        screen = Gdk.Screen.get_default()
        w = screen.get_width() if screen is not None else 1920
        h = screen.get_height() if screen is not None else 1080
        return compute_mini_geometry(0, 0, w, h)

    def _fire_accountability(self) -> bool:
        """Run 72h deadline accountability check in a worker thread without blocking GTK."""
        if self.on_accountability_timer is None:
            return True

        def _worker() -> None:
            msg = self.on_accountability_timer()
            if msg:
                os_tools.send_desktop_notification("Aether Focus Nudge", msg)
                if not self._window_visible:
                    self.show_mini_popup()

        threading.Thread(target=_worker, daemon=True).start()
        return True

    def _fire_checkin(self) -> bool:
        """Send desktop notification, trigger check-in/motivation nudge, and open mini popup if hidden."""
        def _worker() -> None:
            nudge = self.on_accountability_timer() if self.on_accountability_timer is not None else None
            msg = nudge or self.on_checkin_timer()
            os_tools.send_desktop_notification("Aether Check-in", msg)
            if not self._window_visible:
                self.show_mini_popup()

        threading.Thread(target=_worker, daemon=True).start()
        return True  # keep repeating at configured interval

    def _on_delete_event(self, _widget: Gtk.Widget, _event: Gdk.Event) -> bool:
        if self._quitting:
            return False
        self.hide_window()
        return True  # hide to tray instead of destroying window/app

    def _on_webview_close(self, _wv: WebKit2.WebView) -> None:
        self.hide_window()

    def is_mini_mode(self) -> bool:
        return bool(self._mini_mode)

    def show_mini_popup(self) -> None:
        """Open compact 360x175 floating reminder card at bottom-right corner."""
        def _show_mini() -> bool:
            x, y, w, h = self._get_mini_position()
            self._mini_mode = True
            self._window_visible = True
            self.window.set_decorated(False)
            self.window.set_keep_above(True)
            self.window.resize(w, h)
            self.window.move(x, y)
            self.window.show_all()
            self.window.present()
            return False
        GLib.idle_add(_show_mini)

    def show_window(self) -> None:
        """Open/expand to the full-size 1050x720 Aether workspace."""
        def _show() -> bool:
            self._mini_mode = False
            self._window_visible = True
            self.window.set_decorated(True)
            self.window.set_keep_above(False)
            self.window.resize(FULL_WIDTH, FULL_HEIGHT)
            self.window.set_position(Gtk.WindowPosition.CENTER)
            self.window.show_all()
            self.window.present()
            return False
        GLib.idle_add(_show)

    def hide_window(self) -> None:
        def _hide() -> bool:
            self._mini_mode = False
            self._window_visible = False
            self.window.set_keep_above(False)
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
            if self._accountability_source_id is not None:
                GLib.source_remove(self._accountability_source_id)
                self._accountability_source_id = None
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
