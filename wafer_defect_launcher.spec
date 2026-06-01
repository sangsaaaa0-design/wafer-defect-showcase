# -*- mode: python ; coding: utf-8 -*-

from pathlib import Path


ROOT = Path.cwd()

a = Analysis(
    [str(ROOT / "launch_showcase_runner.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=[
        (str(ROOT / "run_showcase.bat"), "."),
        (str(ROOT / "repair_showcase_env.bat"), "."),
        (str(ROOT / "requirements_showcase.txt"), "."),
    ],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="WaferDefectExplorerLauncher",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="WaferDefectExplorerLauncher",
)
