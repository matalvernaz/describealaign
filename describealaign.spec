# -*- mode: python ; coding: utf-8 -*-
import os
import sys

a = Analysis(
    ['describealaign.py'],
    pathex=[],
    binaries=[],
    # Ship the `version` file inside the frozen binary so the runtime
    # __version__ fallback can read it when importlib.metadata isn't
    # available (the standalone-binary case).
    datas=[('version', '.')],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)
if sys.platform.startswith('linux'):
    # GTK loads libraries of the user's system, such as libnotify. Those need the system's GLib and
    # what comes with it, and fail with the older copies from the build machine.
    from_system = ('libglib-2.0', 'libgobject-2.0', 'libgio-2.0', 'libgmodule-2.0', 'libgthread-2.0', 'libmount', 'libblkid',
                   'libselinux', 'libpcre2-8', 'libsystemd', 'libgcrypt', 'libgpg-error', 'libcap', 'liblz4')
    a.binaries = [one for one in a.binaries if os.path.basename(one[0]).split('.so')[0] not in from_system]
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='describealaign',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['describealaign.png'],
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='describealaign',
)
app = BUNDLE(
    coll,
    name='describealaign.app',
    icon='describealaign.png',
    bundle_identifier=None,
    version=os.getenv('APP_VERSION'),
)
