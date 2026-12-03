"""Windows 11 Explorer right-click context menu registration (HKCU, no admin required)."""

from __future__ import annotations

import sys
from pathlib import Path

_DEFAULT_WINDOWS_PROFILE = "max"

_MENU_ACTIONS: tuple[tuple[str, str, str], ...] = (
    ("01_overwrite", "Overwrite original PDF", "--overwrite"),
    ("02_suffix", "Save as -surgiPDF", "--suffix=-surgiPDF"),
)

_SHELL_TARGETS = (
    (r"Software\Classes\SystemFileAssociations\.pdf\shell\SurgiPDF", "%1"),
    (r"Software\Classes\Directory\shell\SurgiPDF", "%1"),
    (r"Software\Classes\Directory\Background\shell\SurgiPDF", "%V"),
)


def resolve_executable_path() -> Path:
    """Return path to surgipdf.exe (frozen PyInstaller binary or active venv script)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve()
    exe_sibling = Path(sys.executable).resolve().with_name("surgipdf.exe")
    if exe_sibling.is_file():
        return exe_sibling
    return Path(sys.executable).resolve()


def _build_command(exe_path: Path, arg_token: str, extra_args: str) -> str:
    # Trailing space inside "%1 " / "%V " prevents trailing backslash (e.g. C:\) from escaping quote
    if exe_path.name.lower() == "surgipdf.exe":
        return (
            f'"{exe_path}" --batch "{arg_token} " '
            f"--profile {_DEFAULT_WINDOWS_PROFILE} {extra_args} --pause"
        )
    return (
        f'"{exe_path}" -m surgipdf.cli --batch "{arg_token} " '
        f"--profile {_DEFAULT_WINDOWS_PROFILE} {extra_args} --pause"
    )


def install_context_menu(exe_path: Path | None = None) -> list[str]:
    """Register `SurgiPDF` (max profile: overwrite or -surgiPDF copy) in HKCU."""
    if sys.platform != "win32":
        raise RuntimeError("Windows context menu registration is only supported on Windows.")
    import winreg

    target_exe = (exe_path or resolve_executable_path()).resolve()
    registered_keys: list[str] = []

    for base_subkey, arg_token in _SHELL_TARGETS:
        # Remove stale subcommands (e.g., legacy max/balanced keys) before reinstalling
        _delete_tree(winreg, winreg.HKEY_CURRENT_USER, base_subkey)

        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, base_subkey, 0, winreg.KEY_WRITE) as key:
            winreg.SetValueEx(key, "MUIVerb", 0, winreg.REG_SZ, "SurgiPDF")
            winreg.SetValueEx(key, "SubCommands", 0, winreg.REG_SZ, "")
            if target_exe.name.lower() == "surgipdf.exe":
                winreg.SetValueEx(key, "Icon", 0, winreg.REG_SZ, f"{target_exe},0")

        for item_key, label, extra_args in _MENU_ACTIONS:
            sub_path = rf"{base_subkey}\shell\{item_key}"
            with winreg.CreateKeyEx(
                winreg.HKEY_CURRENT_USER, sub_path, 0, winreg.KEY_WRITE
            ) as sub_key:
                winreg.SetValueEx(sub_key, "MUIVerb", 0, winreg.REG_SZ, label)
                if target_exe.name.lower() == "surgipdf.exe":
                    winreg.SetValueEx(sub_key, "Icon", 0, winreg.REG_SZ, f"{target_exe},0")

            cmd_path = rf"{sub_path}\command"
            with winreg.CreateKeyEx(
                winreg.HKEY_CURRENT_USER, cmd_path, 0, winreg.KEY_WRITE
            ) as cmd_key:
                winreg.SetValueEx(
                    cmd_key,
                    "",
                    0,
                    winreg.REG_SZ,
                    _build_command(target_exe, arg_token, extra_args),
                )

        registered_keys.append(rf"HKCU\{base_subkey}")

    return registered_keys


def _delete_tree(winreg_mod: object, root: int, subkey: str) -> bool:
    try:
        with winreg_mod.OpenKey(root, subkey, 0, winreg_mod.KEY_READ | winreg_mod.KEY_WRITE) as k:  # type: ignore[attr-defined]
            while True:
                try:
                    child = winreg_mod.EnumKey(k, 0)  # type: ignore[attr-defined]
                except OSError:
                    break
                _delete_tree(winreg_mod, root, rf"{subkey}\{child}")
        winreg_mod.DeleteKey(root, subkey)  # type: ignore[attr-defined]
        return True
    except FileNotFoundError:
        return False


def uninstall_context_menu() -> list[str]:
    """Remove all SurgiPDF Explorer context menu keys from HKCU."""
    if sys.platform != "win32":
        raise RuntimeError("Windows context menu registration is only supported on Windows.")
    import winreg

    removed: list[str] = []
    for base_subkey, _ in _SHELL_TARGETS:
        if _delete_tree(winreg, winreg.HKEY_CURRENT_USER, base_subkey):
            removed.append(rf"HKCU\{base_subkey}")
    return removed
